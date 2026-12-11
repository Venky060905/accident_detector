"""Accident clips: for every detected accident, cut 5 s before to 5 s after (clamped to the video),
draw the red circle where the location is reliable, and save one independent MP4 per incident.

Rules:
  * window = [t - 5, t + 5] clamped to [0, duration]; never outside the original video
      3 s in a 60 s video  -> 0 - 8 s        58 s in a 60 s video -> 53 - 60 s
  * detections whose windows overlap are the SAME incident: one clip (no duplicates), covering
    the union of the windows; each detection still gets its own circle in it
  * no accident -> no clip at all (nothing is fabricated, the full video is not returned)
  * uncertain location -> the clip is still produced, but no circle is drawn
  * the clip keeps the source resolution and frame rate, H.264 CRF 18, and the original audio
  * frames are read sequentially once (never seeking), so cut points are exact: a clip starts at
    frame round(start * fps) and its time axis is the original video's time axis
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
from cctv.highlight import (CRF, HighlightError, circle_at, draw_circle, ffmpeg_exe,
                            plan_circles)

CLIPS_SUFFIX = ".clips.json"
BEFORE_S = 5.0
AFTER_S = 5.0


def clip_window(t: float, duration: float, before: float = BEFORE_S, after: float = AFTER_S) -> tuple[float, float]:
    """(start, end) seconds around an accident at t, always inside [0, duration]."""
    start = max(0.0, t - before)
    end = min(duration, t + after)
    return round(start, 3), round(max(start, end), 3)


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def plan_clips(events: list[dict], plans: list[dict], duration: float) -> list[dict]:
    """Group detections into incidents (overlapping windows merge) and build one clip each."""
    items = []
    for i, ev in enumerate(events):
        s, e = clip_window(ev["timestamp_seconds"], duration)
        items.append({"i": i, "ev": ev, "start": s, "end": e})
    items.sort(key=lambda x: x["start"])
    groups: list[list[dict]] = []
    for it in items:
        if groups and it["start"] <= max(x["end"] for x in groups[-1]):
            groups[-1].append(it)
        else:
            groups.append([it])
    clips = []
    for n, g in enumerate(groups, 1):
        # the headline accident of a clip: a likely one beats a possible one, then the most confident
        lead = max(g, key=lambda x: (x["ev"]["level"] == "likely", x["ev"]["confidence"]))
        start, end = min(x["start"] for x in g), min(duration, max(x["end"] for x in g))
        circles = [plans[x["i"]] for x in g if plans[x["i"]]["drawn"]]
        clips.append({
            "index": n, "level": "likely" if any(x["ev"]["level"] == "likely" for x in g) else "possible",
            "accident_seconds": lead["ev"]["timestamp_seconds"], "accident_time": _hms(lead["ev"]["timestamp_seconds"]),
            "start_seconds": start, "end_seconds": end,
            "detections": len(g), "event_indexes": [x["i"] for x in g],
            "circles": circles,
            "locations": [plans[x["i"]]["location"] for x in g],
        })
    return clips


def render_clips(src: Path, clips: list[dict], out_dir: Path, video_id: str, progress=None) -> list[dict]:
    """One sequential pass over the source; one encoder per clip. Returns per-clip output info."""
    cap = cv2.VideoCapture(str(src))
    if not cap.isOpened():
        raise HighlightError("OpenCV could not open the source video.")
    w, h = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH)), int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    fps = cap.get(cv2.CAP_PROP_FPS) or 25.0
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) or 0
    out_dir.mkdir(parents=True, exist_ok=True)
    pad = ["-vf", "pad=ceil(iw/2)*2:ceil(ih/2)*2"] if (w % 2 or h % 2) else []
    # exact frame ranges
    for c in clips:
        c["start_frame"] = int(round(c["start_seconds"] * fps))
        c["end_frame"] = int(round(c["end_seconds"] * fps))
        if total:
            c["end_frame"] = min(c["end_frame"], total)
        c["start_frame"] = min(c["start_frame"], max(0, c["end_frame"] - 1))
    results: dict[int, dict] = {}
    idx = 0
    try:
        for c in sorted(clips, key=lambda c: c["start_frame"]):
            # skip (decode only, no colour conversion) up to this clip's first frame
            while idx < c["start_frame"] and cap.grab():
                idx += 1
            dst = out_dir / f"{video_id}_clip{c['index']}.mp4"
            tmp = dst.with_name(dst.stem + ".part.mp4")
            dur = (c["end_frame"] - c["start_frame"]) / fps
            t_start = c["start_frame"] / fps
            cmd = [ffmpeg_exe(), "-y", "-loglevel", "error",
                   "-f", "rawvideo", "-pix_fmt", "bgr24", "-s", f"{w}x{h}", "-r", f"{fps:.6f}", "-i", "-",
                   "-ss", f"{t_start:.6f}", "-t", f"{dur:.6f}", "-i", str(src),
                   "-map", "0:v:0", "-map", "1:a:0?",
                   "-c:v", "libx264", "-preset", "veryfast", "-crf", CRF, "-pix_fmt", "yuv420p", *pad,
                   "-c:a", "aac", "-b:a", "128k", "-t", f"{dur:.6f}", "-movflags", "+faststart", str(tmp)]
            err = tempfile.TemporaryFile()
            proc = None
            written = marked = 0
            try:
                proc = subprocess.Popen(cmd, stdin=subprocess.PIPE, stderr=err)
                while idx < c["end_frame"]:
                    ok, frame = cap.read()
                    if not ok:
                        break
                    t = idx / fps                              # time on the ORIGINAL video's axis
                    hit = False
                    for p in c["circles"]:
                        circ = circle_at(p["path"], t)
                        if circ:
                            draw_circle(frame, *circ, label="POSSIBLE ACCIDENT - REVIEW" if p["level"] != "likely" else None)
                            hit = True
                    marked += hit
                    proc.stdin.write(frame.tobytes())
                    written += 1
                    idx += 1
                    if progress and total and written % 15 == 0:
                        progress(min(1.0, idx / total))
                proc.stdin.close()
                if proc.wait() != 0:
                    err.seek(0)
                    raise HighlightError("FFmpeg failed: " + err.read().decode(errors="replace")[-400:])
                tmp.replace(dst)
            except OSError as exc:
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
                err.close()
            results[c["index"]] = {"file": dst.name, "frames": written, "frames_with_circle": marked,
                                   "duration_seconds": round(written / fps, 3), "width": w, "height": h,
                                   "fps": round(fps, 3), "size_bytes": dst.stat().st_size,
                                   "start_seconds": round(c["start_frame"] / fps, 3),
                                   "end_seconds": round((c["start_frame"] + written) / fps, 3)}
    except Exception:
        for r in results.values():          # a half-finished set is worse than none
            (out_dir / r["file"]).unlink(missing_ok=True)
        raise
    finally:
        cap.release()
    return [results[c["index"]] for c in clips]


def run_clips(record: dict, upload_dir: Path, tracks_dir: Path, clips_dir: Path, progress=None) -> dict:
    video_id = record["id"]
    started = time.perf_counter()
    summary = {"video_id": video_id, "status": "failed", "error": None, "clips": []}
    try:
        acc = accident_mod.load_accident(upload_dir, video_id)
        if not acc or acc.get("status") != "completed":
            raise HighlightError("Run accident detection first: there is no completed analysis.")
        tracks = tracking.load_tracks(tracks_dir / f"{video_id}.tracks.json")
        if not tracks:
            raise HighlightError("Saved tracking data is missing; run accident detection again.")
        for old in clips_dir.glob(f"{video_id}_clip*.mp4") if clips_dir.is_dir() else []:
            old.unlink(missing_ok=True)
        duration = tracks["meta"]["duration_seconds"]
        events = acc["events"]
        # circles follow the vehicles until the end of the clip (5 s after the accident)
        plans = plan_circles(events, tracks, include_possible=True, after_s=AFTER_S)
        clips = plan_clips(events, plans, duration) if events else []
        if clips:
            outs = render_clips(upload_dir / record["stored_name"], clips, clips_dir, video_id, progress)
            for c, o in zip(clips, outs):
                drawn = bool(c["circles"])
                summary["clips"].append({
                    "index": c["index"], "level": c["level"], "accident_seconds": c["accident_seconds"],
                    "accident_time": c["accident_time"], "detections": c["detections"],
                    "start_seconds": o["start_seconds"], "end_seconds": o["end_seconds"],
                    "duration_seconds": o["duration_seconds"], "circle": drawn,
                    "location_note": ("Marked with a red circle." if drawn else
                                      "Location is uncertain, so no circle was drawn."),
                    "location_reasons": [loc.get("reason") for loc in c["locations"] if loc["status"] != "ok"],
                    "file": o["file"], "width": o["width"], "height": o["height"], "fps": o["fps"],
                    "size_bytes": o["size_bytes"], "frames_with_circle": o["frames_with_circle"],
                })
        summary["status"] = "completed"
    except (HighlightError, ValueError, OSError) as exc:
        summary["error"] = str(exc)
    summary["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (upload_dir / f"{video_id}{CLIPS_SUFFIX}").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_clips(upload_dir: Path, video_id: str) -> dict | None:
    path = upload_dir / f"{video_id}{CLIPS_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None
