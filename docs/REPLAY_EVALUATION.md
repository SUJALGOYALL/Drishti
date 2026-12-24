# Evaluate a replay

1. Replay a local walking clip to create a new run. Note the run directory printed by the CLI.
2. Watch the original clip before reading the detector output. Label the relevant class and expected direction for each observation. Mark when it enters view, the last moment an announcement would be timely, and when the observation ceases to apply. Keep labels and recordings local.
3. Copy [the demo manifest](replay-demo.json) as a starting point. Put your local manifest in `runs/`, use `tuning` or `evaluation` as the split, and set `run` to the replay directory relative to that manifest. Give clips of the same route the same route ID, including when recorded on different days. Reserve entire routes for evaluation.
4. Run the evaluator from the repository root.

```powershell
.\.venv\Scripts\python -m prototype.evaluate runs\walking-labels.json --output runs\walking-evaluation.json
```

Use seconds from the start of the source clip. Each event has an `id`, `label` (detector vocabulary such as `person`), `sector` (`left`, `center`, `right`), `start`, `deadline` and `end`. All bounds are inclusive. Label one expected observation per recurring class and sector at a time. For example, label a group of people in the left sector as one event if a single announcement covers the group. Include clips with empty `events` lists to measure unwanted speech in scenes with no relevant objects.

For the [direction experiment](DIRECTION_REPLAY.md), set `"direction_reference": "forward"` on each confirmed forward-facing clip, where `"center"` means ahead of the torso. For a standing handheld pan, use `"direction_reference": "none"` and set expected event sectors to JSON `null`. Here `null` means the phrase should omit direction. The evaluator checks the clip's direction reference against the run metadata when the manifest gives one.

Each announcement can satisfy one event. The evaluator tries on-time matches with the correct sector first, then late matches with the correct sector, then wrong-sector matches in the same time window. Within a pass, events that end sooner take precedence. Events left unmatched count as misses. Extra announcements for the same class and sector within an already matched event window count as duplicates. All other unpaired announcements count as false relative to the supplied labels. Incomplete labels can inflate that count.

The JSON report includes event and announcement denominators, outcome counts by clip and class, and totals per split. A combined late and wrong-sector announcement has its own outcome. Event details retain the matched phrase and time. Timing is measured in the clip and describes when the prototype chose a phrase. Measuring when the listener hears it requires a separate audio capture.

## Run the example

The sample manifest references the original demo run in this workspace. For a fresh checkout, run `python -m prototype --demo` and adjust the manifest's run path to the new folder.

```powershell
.\.venv\Scripts\python -m prototype.evaluate docs\replay-demo.json
```

This example uses two hand-labeled observations on a pan across one photograph. The one-second deadline illustrates the report. Walking clips require their own relevance windows and separate evaluation.
