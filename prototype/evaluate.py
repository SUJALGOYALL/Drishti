"""Score timestamped replay announcements against a local annotation manifest."""

import argparse
from collections import Counter
import json
import math
from pathlib import Path
import re


SECTORS = {"left", "center", "right"}
PHRASE = re.compile(r"(.+), (left|center|right) of view\.")
EVENT_OUTCOMES = ("on_time", "late", "wrong_sector", "late_wrong_sector", "missed")
UNMATCHED_OUTCOMES = ("duplicate", "false_announcement")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def get_text(row, key):
    value = row.get(key)
    require(isinstance(value, str) and bool(value.strip()), f"{key} must be nonempty text")
    return value.strip()


def get_time(row, key):
    value = row.get(key)
    require(type(value) in (float, int) and math.isfinite(value) and value >= 0,
            f"{key} must be a finite nonnegative number")
    return value


def get_sector(row, location):
    sector = row["sector"]
    require(sector is None or isinstance(sector, str) and sector in SECTORS,
            f"{location}: invalid sector {sector!r}")
    return sector


def read_announcements(path, duration):
    announcements = []
    previous = -1
    with path.open(encoding="utf-8") as stream:
        for line_number, line in enumerate(stream, 1):
            row = json.loads(line)
            seconds = get_time(row, "seconds")
            require(previous <= seconds <= round(duration, 3), f"Invalid timestamp on line {line_number}")
            previous = seconds
            if row["message"] is None:
                continue
            if row.get("announcement") is not None:
                label = get_text(row["announcement"], "label")
                sector = get_sector(row["announcement"], f"Line {line_number}")
            else:
                phrase = PHRASE.fullmatch(get_text(row, "message"))
                require(phrase is not None, f"Unrecognized announcement on line {line_number}")
                label, sector = phrase.groups()
            announcements.append(dict(seconds=seconds, label=label.casefold(), sector=sector,
                                      message=row["message"]))
    return announcements


def score(events, announcements):
    remaining = dict(enumerate(announcements))
    matches = {}
    ordered_events = sorted(enumerate(events), key=lambda item: (item[1]["end"], item[1]["start"]))
    for outcome in EVENT_OUTCOMES[:-1]:
        expected_sector = outcome in ("on_time", "late")
        late = outcome in ("late", "late_wrong_sector")
        for event_index, event in ordered_events:
            if event_index in matches:
                continue
            for announcement_index, announcement in remaining.items():
                seconds = announcement["seconds"]
                if (
                    event["start"] <= seconds <= event["end"]
                    and event["label"] == announcement["label"]
                    and (event["sector"] == announcement["sector"]) == expected_sector
                    and (seconds > event["deadline"]) == late
                ):
                    matches[event_index] = (outcome, remaining.pop(announcement_index))
                    break

    expected = [
        dict(**event, outcome=matches.get(index, ("missed", None))[0],
             announcement=matches.get(index, ("missed", None))[1])
        for index, event in enumerate(events)
    ]
    unmatched = []
    for announcement in remaining.values():
        duplicate = any(
            event["announcement"] is not None
            and event["label"] == announcement["label"]
            and event["sector"] == announcement["sector"]
            and event["start"] <= announcement["seconds"] <= event["end"]
            for event in expected
        )
        outcome = "duplicate" if duplicate else "false_announcement"
        unmatched.append(dict(**announcement, outcome=outcome))
    return expected, unmatched


def counts(events, unmatched):
    tally = Counter(row["outcome"] for row in [*events, *unmatched])
    return dict(
        expected_events=len(events),
        announcements=len(unmatched) + len(events) - tally["missed"],
        **{key: tally[key] for key in (*EVENT_OUTCOMES, *UNMATCHED_OUTCOMES)},
    )


def summarize(events, unmatched):
    labels = sorted({row["label"] for row in [*events, *unmatched]})
    return dict(
        totals=counts(events, unmatched),
        by_class={
            label: counts([row for row in events if row["label"] == label],
                          [row for row in unmatched if row["label"] == label])
            for label in labels
        },
    )


def evaluate(manifest_path):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8-sig"))
    clips = []
    clip_ids = set()
    route_splits = {}
    for clip in manifest["clips"]:
        clip_id = get_text(clip, "id")
        require(clip_id not in clip_ids, f"Duplicate clip ID: {clip_id}")
        clip_ids.add(clip_id)
        route = get_text(clip, "route")
        split = get_text(clip, "split")
        require(split in ("demo", "tuning", "evaluation"), f"{clip_id}: unknown split {split}")
        require(route_splits.setdefault(route, split) == split, f"Route {route} spans multiple splits")
        run = manifest_path.parent / get_text(clip, "run")
        summary = json.loads((run / "summary.json").read_text(encoding="utf-8"))
        direction_reference = summary.get("direction_reference", "camera")
        if "direction_reference" in clip:
            require(clip["direction_reference"] == direction_reference,
                    f"{clip_id}: expected direction reference {clip['direction_reference']!r}, got {direction_reference!r}")
        require(type(summary["frames"]) is int and summary["frames"] > 0, f"{clip_id}: invalid frame count")
        fps = get_time(summary, "fps")
        require(fps > 0, f"{clip_id}: FPS must be positive")
        duration = summary["frames"] / fps
        require(not summary["source"].startswith("demo:") or split == "demo",
                f"{clip_id}: demo runs must use the demo split")
        expected = []
        event_ids = set()
        for row in clip["events"]:
            event_id = get_text(row, "id")
            require(event_id not in event_ids, f"{clip_id}: duplicate event ID {event_id}")
            event_ids.add(event_id)
            sector = get_sector(row, f"{clip_id}/{event_id}")
            start, deadline, end = (get_time(row, key) for key in ("start", "deadline", "end"))
            require(start <= deadline <= end <= duration,
                    f"{clip_id}/{event_id}: require start <= deadline <= end <= clip duration")
            expected.append(dict(id=event_id, label=get_text(row, "label").casefold(), sector=sector,
                                 start=start, deadline=deadline, end=end))
        announcements = read_announcements(run / "events.jsonl", duration)
        require(len(announcements) == summary["messages"], f"{clip_id}: announcement count differs from summary")
        events, unmatched = score(expected, announcements)
        clips.append(dict(id=clip_id, route=route, split=split, source=summary["source"],
                          detector=summary["detector"], direction_reference=direction_reference,
                          events=events, unmatched=unmatched,
                          **summarize(events, unmatched)))
    require(bool(clips), "Manifest must contain at least one clip")
    splits = {}
    for split in sorted({clip["split"] for clip in clips}):
        selected = [clip for clip in clips if clip["split"] == split]
        splits[split] = summarize([event for clip in selected for event in clip["events"]],
                                  [item for clip in selected for item in clip["unmatched"]])
    return dict(clips=clips, splits=splits)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("--output", type=Path, help="Write the JSON report to a new file")
    args = parser.parse_args()
    try:
        report = json.dumps(evaluate(args.manifest), indent=2) + "\n"
        if args.output:
            with args.output.open("x", encoding="utf-8") as stream:
                stream.write(report)
            print(f"Saved evaluation to {args.output}")
        else:
            print(report, end="")
    except (ValueError, OSError, KeyError, AttributeError, TypeError) as error:
        parser.exit(1, f"Drishti evaluation: {error}\n")


if __name__ == "__main__":
    main()
