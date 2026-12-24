from dataclasses import dataclass, field

import cv2


@dataclass(frozen=True)
class Detection:
    label: str
    box: tuple[int, int, int, int]
    score: float
    mask_polygon: tuple[tuple[int, int], ...] | None = field(default=None, kw_only=True, repr=False)


class PeopleDetector:
    name = "opencv-hog"

    def __init__(self):
        self.hog = cv2.HOGDescriptor()
        self.hog.setSVMDetector(cv2.HOGDescriptor_getDefaultPeopleDetector())

    def detect(self, frame):
        height, width = frame.shape[:2]
        scale = min(1, 720 / max(height, width))
        view = cv2.resize(frame, (max(1, round(width * scale)), max(1, round(height * scale))))
        if view.shape[0] < 128 or view.shape[1] < 64:
            return []
        boxes, weights = self.hog.detectMultiScale(view, winStride=(8, 8), padding=(8, 8))
        return [
            Detection("person", tuple(round(v / scale) for v in (x, y, x+w, y+h)), float(weight))
            for (x, y, w, h), weight in zip(boxes, weights)
        ]


class YoloDetector:
    name = "yolo"

    def __init__(self, weights, *, image_size=None, prompt_embeddings=None):
        checkpoint = str(weights.resolve())
        self.image_size = image_size
        name = weights.name.lower()
        self.segment = name.startswith("yoloe-") and name.endswith(("-seg.pt", "-seg-pf.pt"))
        self.prompted = self.segment and not name.endswith("-seg-pf.pt")
        if prompt_embeddings is not None and not self.prompted:
            raise ValueError("Prompt embeddings require a text-prompted YOLOE segmentation checkpoint.")
        if self.segment:
            from ultralytics import YOLOE, __version__
            from packaging.version import Version

            if Version(__version__) < Version("8.4.250"):
                raise ValueError("This YOLOE checkpoint requires Drishti's updated Ultralytics runtime. Install requirements.txt.")
            self.model = YOLOE(checkpoint, task="segment")
            self.name = "yoloe"
            if self.prompted:
                prompts = prompt_embeddings if prompt_embeddings is not None else weights.with_suffix(".npz")
                if not prompts.is_file():
                    raise ValueError(f"Missing the prepared YOLOE prompt profile: {prompts}")
                self.model.load_prompt_embeddings(prompts)
        else:
            from ultralytics import YOLO
            self.model = YOLO(checkpoint, task="detect")

    def detect(self, frame):
        options = {"max_det": 80 if len(self.model.names) > 100 else 40} if self.segment else {}
        if self.image_size is not None:
            options["imgsz"] = self.image_size
        confidence = 0.35 if self.prompted else 0.45
        result = self.model.predict(frame, verbose=False, conf=confidence, device="cpu", **options)[0]
        masks = result.masks.xy if self.segment and result.masks is not None else ()
        detections = []
        for index, (coords, label, score) in enumerate(zip(
            result.boxes.xyxy.tolist(), result.boxes.cls.tolist(), result.boxes.conf.tolist(),
        )):
            polygon = None
            if index < len(masks) and len(masks[index]) >= 3:
                polygon = tuple((round(float(x)), round(float(y))) for x, y in masks[index])
            detections.append(Detection(result.names[int(label)], tuple(round(v) for v in coords),
                                        float(score), mask_polygon=polygon))
        return detections
