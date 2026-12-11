"""Phase 3 pipeline: run vehicle detection over the frames extracted in Phase 2.

Reuses the saved Phase 2 frames (frames/<id>/) instead of decoding the video again,
writes annotated copies to annotated_frames/<id>/, and never modifies the originals.
One frame is held in memory at a time. Counts are DETECTIONS across analysed frames,
not unique vehicles: there is no tracking yet, so the same car in two frames counts twice.
"""

import json
import shutil
import time
from collections import Counter
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

import cv2
import numpy as np

from cctv import frames as frames_mod
from cctv.detector import VEHICLE_CLASSES, DetectionError, VehicleDetector, annotate

DETECTION_SUFFIX = ".detection.json"
COUNT_NOTE = (
    "Counts are detections summed over the analysed frames, not unique vehicles. "
    "The same vehicle seen in several frames is counted each time; unique counts need "
    "object tracking, which is not implemented yet."
)


def run_detection(
    record: dict,
    upload_dir: Path,
    frames_root: Path,
    annotated_root: Path,
    detector_factory: Callable[[], VehicleDetector],
    interval_seconds: float,
) -> dict:
    video_id = record["id"]
    started = time.perf_counter()
    summary: dict = {
        "video_id": video_id,
        "filename": record["original_name"],
        "status": "failed",
        "error": None,
        "frames_analyzed": 0,
        "total_detections": 0,
        "by_class": {name: 0 for name in VEHICLE_CLASSES.values()},
        "frames": [],
        "note": COUNT_NOTE,
    }
    annotated_dir = annotated_root / video_id
    try:
        # 1. Phase 2 frames: reuse if already extracted, otherwise extract them first.
        extraction = frames_mod.load_summary(upload_dir, video_id)
        reused = bool(extraction and extraction["status"] == "completed"
                      and (frames_root / video_id).is_dir())
        if not reused:
            extraction = frames_mod.process_video(record, upload_dir, frames_root, interval_seconds)
        if extraction["status"] != "completed":
            raise DetectionError(f"Frame extraction failed: {extraction['error']}")
        summary["frames_reused"] = reused
        summary["frame_interval_seconds"] = extraction["interval_seconds"]

        # 2. Load the model once (cached), then go through the frames sequentially.
        detector = detector_factory()
        summary.update(model_name=detector.model_name, confidence_threshold=detector.confidence,
                       device=detector.device)

        if annotated_dir.exists():
            shutil.rmtree(annotated_dir)
        annotated_dir.mkdir(parents=True)

        counts: Counter = Counter()
        per_frame = []
        for item in extraction["frames"]:
            src = frames_root / video_id / item["filename"]
            image = cv2.imdecode(np.frombuffer(src.read_bytes(), np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                raise DetectionError(f"Extracted frame {item['filename']} could not be read.")
            detections = detector.detect(image)
            ok, buf = cv2.imencode(".jpg", annotate(image, detections),
                                   [cv2.IMWRITE_JPEG_QUALITY, 95])
            if not ok:
                raise DetectionError(f"Annotated frame {item['filename']} could not be encoded.")
            (annotated_dir / item["filename"]).write_bytes(buf.tobytes())
            counts.update(d.label for d in detections)
            per_frame.append({
                "filename": item["filename"],
                "timestamp_seconds": item["timestamp_seconds"],
                "vehicle_count": len(detections),
                "detections": [d.as_dict() for d in detections],
            })
            del image, detections

        summary.update(
            status="completed",
            frames_analyzed=len(per_frame),
            total_detections=sum(counts.values()),
            by_class={name: counts.get(name, 0) for name in VEHICLE_CLASSES.values()},
            frames=per_frame,
        )
    except (DetectionError, OSError) as exc:
        summary["error"] = str(exc)
        shutil.rmtree(annotated_dir, ignore_errors=True)
    summary["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (upload_dir / f"{video_id}{DETECTION_SUFFIX}").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_detection(upload_dir: Path, video_id: str) -> dict | None:
    path = upload_dir / f"{video_id}{DETECTION_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
