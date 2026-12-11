"""Simple-UI job runner: one background job per click on "Detect Accident".

Stages shown to the user (in order): uploading, processing, detecting, rendering, completed.
`progress` is a real fraction only where the backend can provide one (upload bytes, the
tracking pass, the video render). Otherwise it is None and the UI shows an indeterminate
indicator: no percentage is ever invented.

One job runs at a time (the pipeline is CPU heavy); a second request while one is running is
refused, which also prevents duplicate submissions.
"""

import threading
import time
from typing import Callable

STAGES = [
    ("uploading", "Uploading video"),
    ("processing", "Processing video"),
    ("detecting", "Detecting possible accidents"),
    ("rendering", "Generating accident clips"),
    ("completed", "Completed"),
]
STAGE_KEYS = [k for k, _ in STAGES]


class JobManager:
    def __init__(self) -> None:
        self._jobs: dict[str, dict] = {}
        self._lock = threading.Lock()

    def running_id(self) -> str | None:
        with self._lock:
            return next((vid for vid, j in self._jobs.items() if j["state"] == "running"), None)

    def start(self, video_id: str, work: Callable[[Callable], None]) -> bool:
        """Start `work(update)` on a thread. False if any job is already running."""
        with self._lock:
            if any(j["state"] == "running" for j in self._jobs.values()):
                return False
            self._jobs[video_id] = {"state": "running", "stage": "processing", "progress": None,
                                    "error": None, "started": time.time(), "finished": None}

        def update(stage: str, progress: float | None = None) -> None:
            with self._lock:
                self._jobs[video_id].update(stage=stage, progress=progress)

        def run() -> None:
            try:
                work(update)
                with self._lock:
                    self._jobs[video_id].update(state="completed", stage="completed", progress=1.0,
                                                finished=time.time())
            except Exception as exc:  # shown to the user; never leave a job "running" forever
                msg = str(exc) or type(exc).__name__
                with self._lock:
                    self._jobs[video_id].update(state="failed", error=msg, finished=time.time())

        threading.Thread(target=run, name=f"detect-{video_id[:8]}", daemon=True).start()
        return True

    def get(self, video_id: str) -> dict | None:
        with self._lock:
            j = self._jobs.get(video_id)
            return dict(j) if j else None


class JobFailed(Exception):
    """A pipeline step reported failure; the message is safe to show to the user."""


def describe_result(accident: dict, made: dict, video_id: str, url_for) -> dict:
    """Plain-language outcome: one entry per accident clip. No accident -> no clips at all."""
    clips = []
    for c in made.get("clips", []):
        clips.append({
            "index": c["index"], "title": f"Accident {c['index']}", "level": c["level"],
            "accident_time": c["accident_time"], "accident_seconds": c["accident_seconds"],
            "clip_start": _hms(c["start_seconds"]), "clip_end": _hms(c["end_seconds"]),
            "duration_seconds": c["duration_seconds"], "circle": c["circle"], "note": c["location_note"],
            "detections": c["detections"],
            "video_url": url_for("serve_clip", video_id=video_id, n=c["index"]),
            "download_url": url_for("download_clip", video_id=video_id, n=c["index"]),
        })
    if not clips:
        return {"verdict": "none", "headline": "No accident detected.", "detail": "", "clips": []}
    likely = [c for c in clips if c["level"] == "likely"]
    n = len(clips)
    if likely:
        verdict = "likely"
        headline = "Accident detected" if n == 1 else f"{n} accidents detected"
        detail = "Please review the clips: results are suggestions, not confirmed accidents."
    else:
        verdict = "possible"
        headline = "Possible accident detected" if n == 1 else f"{n} possible accidents detected"
        detail = "These need a human to review them: the system is not sure."
    return {"verdict": verdict, "headline": headline, "detail": detail, "clips": clips}


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
