"""Phase 5: render a copy of the video with an orange circle around the accident area.

Rules (from the requirement):
  * only events from the accident analysis get a circle; normal traffic and the other detected
    vehicles are never marked
  * the circle encloses the involved vehicles' tracked boxes and follows them while they move
  * if the location cannot be reliably localised, NO circle is drawn and the reason is reported
    (see localize.py); coordinates are never invented
  * same resolution and frame rate as the source; H.264 at CRF 18 (visually near-lossless);
    the original audio track is kept

The source is read frame by frame and piped to FFmpeg, so a long video never sits in RAM.
"""

import json
import subprocess
import tempfile
import time
from datetime import datetime, timezone
from pathlib import Path

import cv2

from cctv import accident as accident_mod
from cctv import tracking
from cctv.localize import circle_path, localize_event

HIGHLIGHT_SUFFIX = ".highlight.json"
MARK_BGR = (0, 0, 255)          # RED (OpenCV is BGR). The one place to change the circle colour.
ORANGE_BGR = MARK_BGR           # old name, kept so existing imports keep working
CRF = "18"
HOLD_TAIL_S = 0.2               # a circle is held this long after its last tracked sample


class HighlightError(Exception):
    pass


def ffmpeg_exe() -> str:
    try:
        import imageio_ffmpeg
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - environment problem
        raise HighlightError(f"FFmpeg is not available ({exc}). Install imageio-ffmpeg.") from exc


def circle_at(path: list, t: float):
    """Linear interpolation of a circle path at time t, or None outside its life."""
    if not path or t < path[0][0] or t > path[-1][0] + HOLD_TAIL_S:
        return None
    if t >= path[-1][0]:
        return path[-1][1:]
    for (ta, *a), (tb, *b) in zip(path, path[1:]):
        if ta <= t <= tb:
            k = 0.0 if tb == ta else (t - ta) / (tb - ta)
            return tuple(x + k * (y - x) for x, y in zip(a, b))
    return None


def draw_circle(frame, cx: float, cy: float, r: float, label: str | None = None) -> None:
    h = frame.shape[0]
    thickness = max(3, round(h / 150))
    cv2.circle(frame, (round(cx), round(cy)), round(r), MARK_BGR, thickness, cv2.LINE_AA)
    if label:
        scale = max(0.5, h / 900)
        x = max(4, round(cx - r))
        y = max(round(24 * scale) + 4, round(cy - r) - 8)
        for color, th in (((0, 0, 0), 4), (MARK_BGR, 2)):   # dark outline keeps it readable
            cv2.putText(frame, label, (x, y), cv2.FONT_HERSHEY_SIMPLEX, scale, color, th, cv2.LINE_AA)


def plan_circles(events: list, tracks: dict, include_possible: bool, after_s: float) -> list[dict]:
    """One entry per event: either a drawable path or the reason it is not drawn."""
    duration = tracks["meta"]["duration_seconds"]
    plans = []
    for i, ev in enumerate(events):
        entry = {"event_index": i, "timestamp": ev["timestamp"], "level": ev["level"],
                 "timestamp_seconds": ev["timestamp_seconds"]}
        loc = ev.get("location") or localize_event(ev, tracks)
        entry["location"] = loc
        if ev["level"] != "likely" and not include_possible:
            entry.update(drawn=False, skipped="possible event (not marked: include-possible is off)")
        elif loc["status"] != "ok":
            entry.update(drawn=False, skipped=f"localisation uncertain: {loc['reason']}")
        else:
            ev_loc = dict(ev, location=loc)
            t_end = min(duration, ev["timestamp_seconds"] + after_s)
            entry.update(drawn=True, path=circle_path(ev_loc, tracks, t_end))
        plans.append(entry)
    return plans


def render(src: Path, dst: Path, plans: list[dict], progress=None) -> dict:
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise HighlightError("OpenCV could not open the source video.")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    tmp = dst.with_name(dst.stem + ".part.mp4")
    vf = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if (w % 2 or h % 2) else []
    cmd = [ffmpeg_exe(), "-y", "-loglevel", "error",
           "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
           "-i", str(src), "-map", "0:v:0", "-map", "1:a:0?",
           "-c:v", "libx264", "-preset", "veryfast", "-crf", CRF, "-pix_fmt", "yuv420p", *vf,
           "-c:a", "aac", "-b:a", "128k", "-movflags", "+faststart", str(tmp)]
    drawn = [p for p in plans if p["drawn"]]
    written = marked = 0
    err = tempfile.TemporaryFile()
    proc = None
    try:
        proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            t = written / fps
            hit = False
            for p in drawn:
                c = circle_at(p["path"], t)
                if c:
                    draw_circle(frame, *c, label="POSSIBLE ACCIDENT - REVIEW" if p["level"] != "likely" else None)
                    hit = True
            marked += hit
            proc.stdin.write(frame.tobytes())
            written += 1
            if progress and total and written % 15 == 0:
                progress(min(1.0, written / total))
        proc.stdin.close()
        code = proc.wait()
        if code != 0:
            err.seek(0)
            raise HighlightError("FFmpeg failed: " + err.read().decode(errors="replace")[-400:])
        tmp.replace(dst)
    except OSError as exc:      # includes BrokenPipeError and a missing FFmpeg binary
        if proc:
            proc.kill()
        tmp.unlink(missing_ok=True)
        raise HighlightError(f"Rendering failed: {exc}") from exc
    except Exception:
        if proc:
            proc.kill()
        tmp.unlink(missing_ok=True)
        raise
    finally:
        cap.release()
        err.close()
    return {"frames_written": written, "frames_with_circle": marked, "width": w, "height": h,
            "fps": round(fps, 3), "codec": "h264", "crf": int(CRF),
            "size_bytes": dst.stat().st_size}


def run_highlight(record: dict, upload_dir: Path, tracks_dir: Path, highlight_dir: Path,
                  *, include_possible: bool = True, after_s: float = 6.0,
                  always_render: bool = False, progress=None) -> dict:
    video_id = record["id"]
    started = time.perf_counter()
    summary = {"video_id": video_id, "status": "failed", "error": None,
               "include_possible": include_possible, "output": None, "events": []}
    try:
        acc = accident_mod.load_accident(upload_dir, video_id)
        if not acc or acc.get("status") != "completed":
            raise HighlightError("Run accident detection first: there is no completed analysis.")
        tracks = tracking.load_tracks(tracks_dir / f"{video_id}.tracks.json")
        if not tracks:
            raise HighlightError("Saved tracking data is missing; run accident detection again.")
        plans = plan_circles(acc["events"], tracks, include_possible, after_s)
        summary["events"] = [{k: v for k, v in p.items() if k != "path"} |
                             ({"circle_from": round(p["path"][0][0], 2), "circle_to": round(p["path"][-1][0], 2)}
                              if p["drawn"] else {}) for p in plans]
        highlight_dir.mkdir(parents=True, exist_ok=True)
        dst = highlight_dir / f"{video_id}.mp4"
        dst.unlink(missing_ok=True)
        if always_render or any(p["drawn"] for p in plans):
            # always_render: with nothing to mark this is a plain, browser-playable H.264 copy
            summary["output"] = render(upload_dir / record["stored_name"], dst, plans, progress)
        summary["status"] = "completed"
        summary["circles_drawn"] = sum(p["drawn"] for p in plans)
    except (HighlightError, ValueError, OSError) as exc:
        summary["error"] = str(exc)
    summary["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (upload_dir / f"{video_id}{HIGHLIGHT_SUFFIX}").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_highlight(upload_dir: Path, video_id: str) -> dict | None:
    path = upload_dir / f"{video_id}{HIGHLIGHT_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
