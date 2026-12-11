"""Phase 3: vehicle detection with a pretrained COCO YOLO model.

This finds vehicles and where they are. It does NOT decide whether an accident happened.
The model is loaded once and reused for every frame. Torch/Ultralytics are imported
lazily so the rest of the app (upload, frame extraction) works without them.
"""

import threading
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np

# COCO class ids -> label. Everything else the model knows is ignored.
VEHICLE_CLASSES = {2: "car", 3: "motorcycle", 5: "bus", 7: "truck"}

# Phase 4 tracking also follows people and bicycles (same forward pass, no extra model).
# Phase 3 detection/annotation keeps using VEHICLE_CLASSES only.
TRACK_CLASSES = {**VEHICLE_CLASSES, 0: "person", 1: "bicycle"}

_COLORS_BGR = {  # distinct, readable on dark and light footage
    "car": (0, 200, 0),
    "motorcycle": (0, 165, 255),
    "bus": (255, 120, 0),
    "truck": (200, 0, 200),
}


class DetectionError(RuntimeError):
    """Model loading or inference failed. Message is safe to show the user."""


@dataclass(frozen=True)
class Detection:
    label: str  # car / motorcycle / bus / truck
    class_id: int
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int

    def as_dict(self) -> dict:
        return {
            "label": self.label,
            "class_id": self.class_id,
            "confidence": round(self.confidence, 4),
            "box": [self.x1, self.y1, self.x2, self.y2],
        }


def resolve_device(requested: str = "auto") -> str:
    """'auto' picks CUDA when usable, else CPU. An explicit CUDA request must be satisfiable."""
    requested = (requested or "auto").strip().lower()
    try:
        import torch
    except ImportError as exc:
        raise DetectionError("PyTorch is not installed.") from exc
    cuda_ok = torch.cuda.is_available()
    if requested == "auto":
        return "cuda:0" if cuda_ok else "cpu"
    if requested == "cpu":
        return "cpu"
    if requested.startswith("cuda"):
        if not cuda_ok:
            raise DetectionError(
                f"Device '{requested}' was requested but CUDA is not available on this machine."
            )
        return "cuda:0" if requested == "cuda" else requested
    raise DetectionError(f"Unknown device '{requested}'. Use auto, cpu or cuda.")


class VehicleDetector:
    """Wraps one loaded YOLO model. Create once, call detect() per frame."""

    def __init__(self, model_name: str, models_dir: Path, device: str = "auto",
                 confidence: float = 0.40, imgsz: int = 640) -> None:
        if not 0.0 < confidence < 1.0:
            raise DetectionError("Confidence threshold must be between 0 and 1.")
        self.model_name = model_name
        self.confidence = confidence
        self.imgsz = imgsz
        self.device = resolve_device(device)
        self._lock = threading.Lock()  # one inference at a time per model
        try:
            from ultralytics import YOLO

            models_dir.mkdir(parents=True, exist_ok=True)
            # Ultralytics downloads known weights to this path when it is missing.
            self._model = YOLO(str(models_dir / model_name))
        except Exception as exc:  # download, corrupt file, import problems
            raise DetectionError(
                f"Could not load YOLO model '{model_name}': {type(exc).__name__}: {exc}"
            ) from exc

    def detect(self, image_bgr: np.ndarray) -> list[Detection]:
        try:
            with self._lock:
                result = self._model.predict(
                    image_bgr,
                    conf=self.confidence,
                    classes=list(VEHICLE_CLASSES),
                    device=self.device,
                    imgsz=self.imgsz,
                    verbose=False,
                )[0]
        except Exception as exc:
            raise DetectionError(f"Inference failed: {type(exc).__name__}: {exc}") from exc

        h, w = image_bgr.shape[:2]
        found = []
        boxes = result.boxes
        for cls, conf, xyxy in zip(boxes.cls.tolist(), boxes.conf.tolist(), boxes.xyxy.tolist()):
            class_id = int(cls)
            if class_id not in VEHICLE_CLASSES:
                continue
            x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
            found.append(Detection(
                VEHICLE_CLASSES[class_id], class_id, float(conf),
                max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2),
            ))
        return found


@dataclass(frozen=True)
class TrackedBox:
    """A vehicle detection that carries a tracker-assigned id (stable across frames)."""
    track_id: int
    label: str
    confidence: float
    x1: int
    y1: int
    x2: int
    y2: int


def _track(self: "VehicleDetector", image_bgr: np.ndarray) -> list[TrackedBox]:
    """Detect AND track (ByteTrack). Call frames of ONE video in order on a dedicated
    detector instance: the tracker keeps state between calls. Use a fresh instance per video."""
    try:
        with self._lock:
            result = self._model.track(
                image_bgr, persist=True, tracker="bytetrack.yaml", conf=self.confidence,
                classes=list(TRACK_CLASSES), device=self.device, imgsz=self.imgsz, verbose=False,
            )[0]
    except Exception as exc:
        raise DetectionError(f"Tracking failed: {type(exc).__name__}: {exc}") from exc
    boxes = result.boxes
    if boxes is None or boxes.id is None:  # no confirmed tracks in this frame
        return []
    h, w = image_bgr.shape[:2]
    out = []
    for tid, cls, conf, xyxy in zip(boxes.id.tolist(), boxes.cls.tolist(),
                                    boxes.conf.tolist(), boxes.xyxy.tolist()):
        if int(cls) not in TRACK_CLASSES:
            continue
        x1, y1, x2, y2 = (int(round(v)) for v in xyxy)
        out.append(TrackedBox(int(tid), TRACK_CLASSES[int(cls)], float(conf),
                              max(0, x1), max(0, y1), min(w - 1, x2), min(h - 1, y2)))
    return out


VehicleDetector.track = _track  # type: ignore[attr-defined]

_cache: dict[tuple, VehicleDetector] = {}
_cache_lock = threading.Lock()


def get_detector(model_name: str, models_dir: Path, device: str, confidence: float,
                 imgsz: int) -> VehicleDetector:
    """Process-wide cache so the model is not reloaded for every request."""
    key = (model_name, str(models_dir), resolve_device(device), confidence, imgsz)
    with _cache_lock:
        if key not in _cache:
            _cache[key] = VehicleDetector(model_name, models_dir, device, confidence, imgsz)
        return _cache[key]


def annotate(image_bgr: np.ndarray, detections: list[Detection]) -> np.ndarray:
    """Return a copy with a box and 'CLASS 0.91' label per detection. Same resolution."""
    out = image_bgr.copy()
    h, w = out.shape[:2]
    scale = max(0.5, min(h, w) / 720)  # keep text readable on large frames
    thickness = max(1, int(round(2 * scale)))
    font_scale = 0.55 * scale
    for d in detections:
        color = _COLORS_BGR[d.label]
        cv2.rectangle(out, (d.x1, d.y1), (d.x2, d.y2), color, thickness)
        text = f"{d.label.upper()} {d.confidence:.2f}"
        (tw, th), base = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, thickness)
        top = d.y1 - th - base - 2
        if top < 0:  # label would leave the frame: put it inside the box instead
            top = d.y1
        cv2.rectangle(out, (d.x1, top), (min(w - 1, d.x1 + tw + 4), top + th + base + 2), color, -1)
        cv2.putText(out, text, (d.x1 + 2, top + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale,
                    (255, 255, 255), thickness, cv2.LINE_AA)
    return out
