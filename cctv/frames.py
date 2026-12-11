"""Phase 2: sequential frame extraction at a fixed time interval.

Memory: only one decoded frame is held at a time. Frames that are not needed are
skipped with VideoCapture.grab() (decode without the colour conversion/copy that
read() does), and only the wanted frames are retrieve()d and written to disk.
Seeking is deliberately not used: it is inaccurate on many CCTV codecs.
"""

import json
import re
import shutil
import time
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path

import cv2

from cctv.video_info import UnreadableVideoError, read_video_info

PROCESSING_SUFFIX = ".processing.json"
FRAME_NAME_RE = re.compile(r"^\d{2,}_\d{2}_\d{2}(_\d{3})?\.jpg$")


class ProcessingError(RuntimeError):
    """Frame extraction failed. Message is safe to show the user."""


def timestamp_label(seconds: float, with_millis: bool = False) -> str:
    """Seconds -> 'HH_MM_SS' (or 'HH_MM_SS_mmm'), usable in a filename."""
    total_ms = int(round(seconds * 1000))
    s, ms = divmod(total_ms, 1000)
    label = f"{s // 3600:02d}_{s % 3600 // 60:02d}_{s % 60:02d}"
    return f"{label}_{ms:03d}" if with_millis else label


@dataclass(frozen=True)
class ExtractedFrame:
    filename: str
    timestamp_seconds: float
    frame_index: int


def extract_frames(
    video_path: Path, out_dir: Path, interval_seconds: float = 5.0
) -> list[ExtractedFrame]:
    """Save one full-resolution JPEG every `interval_seconds` into `out_dir`.

    The first frame saved is at t = interval (matching 00_00_05.jpg for 5 s).
    The timestamp is computed from the frame index and the FPS.
    """
    if interval_seconds <= 0:
        raise ValueError("interval_seconds must be greater than 0")
    with_millis = abs(interval_seconds - round(interval_seconds)) > 1e-9

    cap = cv2.VideoCapture(str(video_path))
    try:  # the finally below guarantees release() on every path
        if not cap.isOpened():
            raise ProcessingError("The video file could not be opened.")
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        if fps <= 0:
            raise ProcessingError("The video reports no frame rate.")

        step = interval_seconds * fps  # frames between extractions (may be fractional)
        out_dir.mkdir(parents=True, exist_ok=True)

        saved: list[ExtractedFrame] = []
        k = 1
        target = round(step * k)
        index = 0
        while True:
            if not cap.grab():  # end of stream, or a decode failure
                break
            if index == target:
                ok, frame = cap.retrieve()
                if not ok:
                    raise ProcessingError(f"Frame {index} could not be decoded.")
                seconds = index / fps
                name = f"{timestamp_label(seconds, with_millis)}.jpg"
                ok, buf = cv2.imencode(".jpg", frame, [cv2.IMWRITE_JPEG_QUALITY, 95])
                if not ok:
                    raise ProcessingError(f"Frame {index} could not be encoded.")
                (out_dir / name).write_bytes(buf.tobytes())
                saved.append(ExtractedFrame(name, round(seconds, 3), index))
                del frame, buf
                k += 1
                target = round(step * k)
                while target <= index:  # interval shorter than one frame
                    k += 1
                    target = round(step * k)
            index += 1
        return saved
    finally:
        cap.release()


def process_video(record: dict, upload_dir: Path, frames_root: Path, interval_seconds: float) -> dict:
    """Run extraction for one stored video and persist a processing summary."""
    video_path = upload_dir / record["stored_name"]
    out_dir = frames_root / record["id"]
    started = time.perf_counter()
    summary = {
        "video_id": record["id"],
        "filename": record["original_name"],
        "format": record["extension"][1:].upper(),
        "interval_seconds": interval_seconds,
        "status": "failed",
        "error": None,
        "frames_extracted": 0,
        "frames": [],
    }
    try:
        info = read_video_info(video_path)
        summary.update(
            codec=info.codec,
            duration_seconds=round(info.duration_seconds, 3),
            total_frames=info.frame_count,
            fps=round(info.fps, 3),
            width=info.width,
            height=info.height,
        )
        # Re-processing replaces earlier frames instead of mixing two runs.
        if out_dir.exists():
            shutil.rmtree(out_dir)
        frames = extract_frames(video_path, out_dir, interval_seconds)
        summary.update(
            status="completed",
            frames_extracted=len(frames),
            frames=[
                {"filename": f.filename, "timestamp_seconds": f.timestamp_seconds,
                 "frame_index": f.frame_index}
                for f in frames
            ],
        )
    except (UnreadableVideoError, ProcessingError, ValueError, OSError) as exc:
        summary["error"] = str(exc)
        shutil.rmtree(out_dir, ignore_errors=True)
    summary["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (upload_dir / f"{record['id']}{PROCESSING_SUFFIX}").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return summary


def load_summary(upload_dir: Path, video_id: str) -> dict | None:
    path = upload_dir / f"{video_id}{PROCESSING_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
