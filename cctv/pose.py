"""Optional pose check (Phase 4): is a flagged person really lying down?

Runs a pretrained COCO pose model (YOLO11n-pose, ~6 MB, same Ultralytics stack) ONLY on the
cropped person box of events where a fall or a person-vehicle hit was suspected, never on the
whole video. The torso angle (shoulders -> hips vs vertical) refines the box-shape cue:
  lying   (>= 55 deg)  strengthens the fall evidence,
  upright (<= 25 deg)  weakens it (people crouch and bend; their box gets wide too),
  unclear / no keypoints: no change.
It is a refinement of one signal, not an independent family. At CCTV distance people are often
too small for reliable keypoints; then the verdict is "no keypoints" and nothing changes.
"""

import math
import statistics
import threading
from pathlib import Path

import cv2
import numpy as np

LYING_DEG = 55.0
UPRIGHT_DEG = 25.0
MIN_KEYPOINT_CONF = 0.4
MIN_CROP_PX = 40          # crops shorter than this give no usable keypoints


class PoseError(RuntimeError):
    pass


class PoseChecker:
    name = "yolo11n-pose"

    def __init__(self, model_name: str, models_dir: Path, device: str = "cpu") -> None:
        self.device = device
        self._lock = threading.Lock()
        try:
            from ultralytics import YOLO
            models_dir.mkdir(parents=True, exist_ok=True)
            self._model = YOLO(str(models_dir / model_name))
            self.name = model_name
        except Exception as exc:
            raise PoseError(f"Could not load pose model '{model_name}': {type(exc).__name__}: {exc}") from exc

    def torso_angle(self, crop_bgr: np.ndarray):
        """Degrees from vertical (0 upright, 90 horizontal) of the most confident person, or None."""
        if crop_bgr is None or crop_bgr.shape[0] < MIN_CROP_PX or crop_bgr.shape[1] < MIN_CROP_PX // 2:
            return None
        try:
            with self._lock:
                r = self._model.predict(crop_bgr, conf=0.25, device=self.device, verbose=False)[0]
        except Exception as exc:
            raise PoseError(f"Pose inference failed: {type(exc).__name__}: {exc}") from exc
        if r.keypoints is None or r.boxes is None or len(r.boxes) == 0:
            return None
        k = int(np.argmax(r.boxes.conf.cpu().numpy()))
        xy = r.keypoints.xy[k].cpu().numpy()
        cf = r.keypoints.conf[k].cpu().numpy() if r.keypoints.conf is not None else np.ones(17)
        need = [5, 6, 11, 12]               # shoulders and hips
        if any(cf[i] < MIN_KEYPOINT_CONF for i in need):
            return None
        sh = (xy[5] + xy[6]) / 2
        hp = (xy[11] + xy[12]) / 2
        dx, dy = abs(sh[0] - hp[0]), abs(sh[1] - hp[1])
        return math.degrees(math.atan2(dx, dy))


def verdict(angles: list) -> dict:
    vals = [a for a in angles if a is not None]
    if not vals:
        return {"verdict": "no_keypoints", "angle": None, "samples": 0}
    med = statistics.median(vals)
    v = "lying" if med >= LYING_DEG else ("upright" if med <= UPRIGHT_DEG else "unclear")
    return {"verdict": v, "angle": round(med, 1), "samples": len(vals)}


def check_person(video_path: Path, checker: PoseChecker, t: float, box: list,
                 offsets=(0.4, 0.8, 1.2), pad: float = 0.25) -> dict:
    """Read a few frames shortly after t, crop the (padded) person box, run pose on each."""
    cap = cv2.VideoCapture(str(video_path))
    try:
        fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
        angles = []
        for off in offsets:
            cap.set(cv2.CAP_PROP_POS_FRAMES, max(0, int(round((t + off) * fps))))
            ok, frame = cap.read()
            if not ok:
                continue
            h, w = frame.shape[:2]
            x1, y1, x2, y2 = box
            px, py = pad * (x2 - x1), pad * (y2 - y1)
            crop = frame[max(0, int(y1 - py)):min(h, int(y2 + py)), max(0, int(x1 - px)):min(w, int(x2 + px))]
            angles.append(checker.torso_angle(crop))
        return verdict(angles)
    finally:
        cap.release()
