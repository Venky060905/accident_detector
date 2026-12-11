"""Dense, sequential tracking pass over a whole video (Phase 4, stage 0).

Streams the file once with OpenCV, analyses `sample_fps` frames per second (default 5),
runs YOLO + ByteTrack on those frames, and keeps only small per-frame records: a track id,
class, confidence and box for each vehicle, plus the exact timestamp (frame index / fps).
Only one decoded frame is in memory at a time. Frames that are not sampled are skipped
with grab() (no colour conversion). The records are saved to disk so thresholds can be
re-tuned later without running the detector again.
"""

import json
import time
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from cctv.detector import DetectionError, VehicleDetector

TRACKS_FORMAT = 2  # 2: tracks also contain person and bicycle (older files are re-tracked)
# A frame is skipped (no inference) only when the scene was empty last time AND barely changed.
_MOTION_SIZE = (64, 36)
_MOTION_THRESHOLD = 1.5  # mean absolute grey-level difference, 0-255


def track_video(
    video_path: Path,
    detector: VehicleDetector,
    sample_fps: float = 5.0,
    progress: Callable[[float], None] | None = None,
) -> dict:
    """Return {"meta": {...}, "frames": [{"f": idx, "t": sec, "b": [[id,label,conf,x1,y1,x2,y2],..]}]}."""
    if sample_fps <= 0:
        raise ValueError("sample_fps must be greater than 0")
    started = time.perf_counter()
    cap = cv2.VideoCapture(str(video_path))
    try:  # released on every path
        if not cap.isOpened():
            raise DetectionError("The video file could not be opened.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if fps <= 0:
            raise DetectionError("The video reports no frame rate.")

        step = max(1.0, fps / sample_fps)  # source frames between analysed frames
        next_sample = 0.0
        frames: list[dict] = []
        inferred = skipped_empty = 0
        prev_small = None
        prev_empty = False
        index = 0
        while True:
            if not cap.grab():
                break
            if index >= next_sample:
                ok, frame = cap.retrieve()
                if not ok:
                    break
                small = cv2.cvtColor(cv2.resize(frame, _MOTION_SIZE), cv2.COLOR_BGR2GRAY)
                quiet = (prev_small is not None and prev_empty
                         and float(np.mean(cv2.absdiff(small, prev_small))) < _MOTION_THRESHOLD)
                if quiet:
                    boxes: list = []
                    skipped_empty += 1
                else:
                    tracked = detector.track(frame)  # type: ignore[attr-defined]
                    boxes = [[b.track_id, b.label, round(b.confidence, 3),
                              b.x1, b.y1, b.x2, b.y2] for b in tracked]
                    inferred += 1
                prev_small, prev_empty = small, not boxes
                frames.append({"f": index, "t": round(index / fps, 3), "b": boxes})
                del frame
                next_sample += step
                if progress and total > 0 and len(frames) % 10 == 0:
                    progress(min(1.0, index / total))
            index += 1
        ids = {b[0] for fr in frames for b in fr["b"]}
        return {
            "meta": {
                "format": TRACKS_FORMAT, "fps": round(fps, 3), "width": width, "height": height,
                "frame_count": index, "duration_seconds": round(index / fps, 3),
                "sample_fps": sample_fps, "confidence": detector.confidence,
                "model": detector.model_name, "device": detector.device,
                "frames_sampled": len(frames), "frames_inferred": inferred,
                "frames_skipped_empty": skipped_empty,
                "tracker_ids_seen": len(ids),  # tracker ids, NOT a verified unique-vehicle count
                "elapsed_seconds": round(time.perf_counter() - started, 2),
            },
            "frames": frames,
        }
    finally:
        cap.release()


def save_tracks(path: Path, tracks: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(tracks, separators=(",", ":")), encoding="utf-8")


def load_tracks(path: Path) -> dict | None:
    if not path.is_file():
        return None
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return data if data.get("meta", {}).get("format") == TRACKS_FORMAT else None
