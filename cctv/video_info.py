"""Read basic video metadata with OpenCV. Reads headers only, never decodes the whole file."""

from dataclasses import dataclass
from pathlib import Path

import cv2


class UnreadableVideoError(ValueError):
    """The file could not be opened as a video."""


@dataclass(frozen=True)
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_seconds: float
    codec: str = ""

    def as_dict(self) -> dict:
        return {
            "width": self.width,
            "height": self.height,
            "fps": round(self.fps, 3),
            "frame_count": self.frame_count,
            "duration_seconds": round(self.duration_seconds, 3),
            "codec": self.codec,
        }


def _codec(cap: cv2.VideoCapture) -> str:
    """FOURCC codec tag (e.g. 'avc1', 'MJPG') when the backend reports one."""
    code = int(cap.get(cv2.CAP_PROP_FOURCC))
    tag = "".join(chr((code >> (8 * i)) & 0xFF) for i in range(4))
    return tag if tag.isprintable() and tag.strip() else ""


def read_video_info(path: Path) -> VideoInfo:
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise UnreadableVideoError("OpenCV could not open this file as a video.")
        width = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = float(cap.get(cv2.CAP_PROP_FPS))
        frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if width <= 0 or height <= 0:
            raise UnreadableVideoError("The video reports no valid frame size.")
        if fps <= 0 or frames <= 0:
            raise UnreadableVideoError("The video reports no frame rate or no frames.")
        # Confirm at least the first frame actually decodes.
        ok, _ = cap.read()
        if not ok:
            raise UnreadableVideoError("The first frame could not be decoded.")
        return VideoInfo(width, height, fps, frames, frames / fps, _codec(cap))
    finally:
        cap.release()
