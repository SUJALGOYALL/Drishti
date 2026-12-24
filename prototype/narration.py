from dataclasses import dataclass


PRIORITY_LABELS = {"armchair", "bench", "chair", "coffee table", "couch", "dining table", "sofa"}
MIN_MESSAGE_GAP = 1.5
SAME_PRIORITY_GAP = 2.0
DIRECTION_REFERENCES = ("camera", "forward", "none")
FORWARD_PHRASES = {
    "left": "to your left",
    "center": "ahead of you",
    "right": "to your right",
}


def sector(box, width):
    center = (box[0] + box[2]) / (2 * width)
    if center < 1 / 3:
        return "left"
    if center > 2 / 3:
        return "right"
    return "center"


@dataclass(frozen=True)
class Announcement:
    track_id: int
    label: str
    sector: str | None
    message: str


class Narrator:
    """Describe a persistent track with the direction reference selected for the video."""

    def __init__(self, direction_reference="camera"):
        self.direction_reference = direction_reference
        self.previous = set()
        self.last_message = -float("inf")
        self.last_message_by_priority = {False: -float("inf"), True: -float("inf")}
        self.announced = set()

    def update(self, detections, width, seconds, active_ids):
        current = {d.track_id for d in detections}
        self.announced.intersection_update(active_ids)
        eligible = (current & self.previous) - self.announced
        self.previous = current
        if not eligible or seconds - self.last_message < MIN_MESSAGE_GAP:
            return None
        candidates = sorted(detections, key=lambda d: (
            d.label in PRIORITY_LABELS,
            sector(d.box, width) == "center",
            (d.box[2] - d.box[0]) * (d.box[3] - d.box[1])
        ), reverse=True)
        for detection in candidates:
            priority = detection.label in PRIORITY_LABELS
            if (detection.track_id in eligible
                    and seconds - self.last_message_by_priority[priority] >= SAME_PRIORITY_GAP):
                self.announced.add(detection.track_id)
                self.last_message_by_priority[priority] = self.last_message = seconds
                direction = sector(detection.box, width)
                label = detection.label
                if self.direction_reference == "none":
                    return Announcement(detection.track_id, label, None, f"{label.capitalize()}.")
                phrase = FORWARD_PHRASES[direction] if self.direction_reference == "forward" else f"{direction} of view"
                return Announcement(detection.track_id, label, direction, f"{label.capitalize()}, {phrase}.")
        return None


class ReplayNarrator:
    """Pick a short group of distinct objects visible in consecutive analyzed frames."""

    def __init__(self, *, count_instances=False):
        self.count_instances = count_instances
        self.previous = set()
        self.described_tracks = set()
        self.last_label = {}
        self.last_message = -float("inf")

    def select(self, detections, width, seconds, active_ids, *, ready=True):
        current = {item.track_id for item in detections}
        persistent = self.previous & current
        self.previous = current
        self.described_tracks.intersection_update(active_ids)
        if not ready or seconds - self.last_message < 2.5:
            return []
        candidates = sorted(detections, key=lambda item: (
            item.label not in self.last_label, item.label in PRIORITY_LABELS,
            sector(item.box, width) == "center", item.score,
        ), reverse=True)
        selected = []
        labels = set()
        for item in candidates:
            if item.track_id not in persistent or item.track_id in self.described_tracks:
                continue
            if not self.count_instances and (
                item.label in labels or seconds - self.last_label.get(item.label, -float("inf")) < 8
            ):
                continue
            if not self.count_instances and len(selected) == 2 and item.label in self.last_label:
                break
            selected.append(item)
            labels.add(item.label)
            if len(selected) == 3:
                break
        return selected

    def remember(self, detections, seconds):
        self.last_message = seconds
        for item in detections:
            self.described_tracks.add(item.track_id)
            self.last_label[item.label] = seconds
