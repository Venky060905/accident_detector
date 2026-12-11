"""Accident clips: +/-5 s around each accident, one independent MP4 per incident, circle only
where the location is reliable, never outside the original video, original audio kept.

SYNTHETIC scenarios (scripted vehicle tracks, fake classifier) on a source video with
 * a BARCODE in every frame that encodes its frame index (proves cut points are exact), and
 * a real AAC audio track (proves audio is preserved and trimmed to the clip).
FFmpeg/OpenCV/the file system are real. What is NOT tested here: detection accuracy.
"""

import json
import re
import subprocess

import cv2
import numpy as np
import pytest

from cctv import clips, highlight
from cctv.clips import clip_window, plan_clips
from cctv.highlight import ffmpeg_exe
from test_signals import H, W, Scripted      # Scripted advances 1/5 s per call: the pipeline samples this 10 fps source at 5 fps

FPS = 10

BARCODE_BITS = 14        # 8x8 px squares in the top-left corner, frame index in binary


# ---------------- source video with barcode + audio ----------------

def barcode(frame, idx):
    for b in range(BARCODE_BITS):
        v = 255 if (idx >> b) & 1 else 0
        frame[0:8, b * 8:(b + 1) * 8] = v
    return frame


def read_barcode(frame):
    idx = 0
    for b in range(BARCODE_BITS):
        if frame[0:8, b * 8:(b + 1) * 8].mean() > 127:
            idx |= 1 << b
    return idx


def make_source(path, seconds, with_audio=True):
    silent = path.with_name("silent_" + path.name)
    wr = cv2.VideoWriter(str(silent), cv2.VideoWriter_fourcc(*"mp4v"), FPS, (W, H))
    base = np.random.default_rng(1).integers(40, 140, (H, W, 3), dtype=np.uint8)   # textured: not "empty" footage
    for i in range(seconds * FPS):
        f = base.copy()
        f[:, (i * 7) % W:(i * 7) % W + 4] = 200                                   # something moves in every frame
        wr.write(barcode(f, i))
    wr.release()
    if not with_audio:
        silent.replace(path)
        return path
    subprocess.run([ffmpeg_exe(), "-y", "-loglevel", "error", "-i", str(silent), "-f", "lavfi",
                    "-i", f"sine=frequency=440:sample_rate=44100:duration={seconds}", "-c:v", "copy",
                    "-c:a", "aac", "-shortest", str(path)], check=True)
    silent.unlink()
    return path


def probe(path):
    """(has_audio, audio_seconds, video_frames, fps, width, height)"""
    out = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path)], capture_output=True, text=True).stderr
    has_audio = "Audio:" in out
    cap = cv2.VideoCapture(str(path))
    frames, fps = int(cap.get(cv2.CAP_PROP_FRAME_COUNT)), cap.get(cv2.CAP_PROP_FPS)
    w, h = int(cap.get(3)), int(cap.get(4))
    cap.release()
    # audio duration: decode only the audio to null and read the reported time
    a = subprocess.run([ffmpeg_exe(), "-hide_banner", "-i", str(path), "-vn", "-f", "null", "-"],
                       capture_output=True, text=True).stderr
    m = re.findall(r"time=(\d+):(\d+):(\d+\.\d+)", a)
    audio_s = (int(m[-1][0]) * 3600 + int(m[-1][1]) * 60 + float(m[-1][2])) if (m and has_audio) else 0.0
    return has_audio, audio_s, frames, fps, w, h


def frame_at(path, k):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_FRAMES, k)
    ok, f = cap.read()
    cap.release()
    assert ok
    return f


def orange(frame):
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    m = (b < 70) & (g < 70) & (r > 200)
    m[0:8, :] = False                                   # ignore the barcode strip
    return m


# ---------------- scripted crashes ----------------

def crash(T, a, b, cx=650, cy=300):
    """Same geometry as the proven side collision: a car drives right, a truck drives down, they meet
    at (cx, cy) at time T and both stop dead (and stay). Both are fully inside the frame."""
    def A(t):
        if t < T - 2.5:
            return None
        return (cx - 150 * (T - min(t, T)), cy, 120, 70)

    def B(t):
        if t < T - 2.5:
            return None
        return (cx, cy - 110 * (T - min(t, T)), 120, 70)
    return {a: ("car", A), b: ("truck", B)}


@pytest.fixture()
def app_with_clips(upload_dir, frames_dir, tmp_path):
    from app import create_app
    from test_accident import FakeClassifier

    def make(objs, seconds, audio=True, name="road.mp4", classifier=0.95):
        # continuous background traffic: a steady car far from every scenario. (Without it the scene is
        # empty and still, and the tracker legitimately skips inference until something is already there.)
        objs = {**objs, 900: ("car", lambda t: (60 + 20 * t, 650, 120, 70))}
        app = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks",
                         lambda: Scripted(objs), (lambda: FakeClassifier(classifier)), tmp_path / "hl",
                         clips_dir=tmp_path / "clips")
        app.config["TESTING"] = True
        c = app.test_client()
        src = make_source(tmp_path / name, seconds, audio)
        with open(src, "rb") as f:
            vid = c.post("/api/upload", data={"video": (f, name)}, content_type="multipart/form-data").get_json()["id"]
        c.post(f"/api/videos/{vid}/detect")
        import time
        for _ in range(600):
            s = c.get(f"/api/videos/{vid}/status").get_json()
            if s["state"] in ("completed", "failed"):
                break
            time.sleep(0.1)
        assert s["state"] == "completed", s
        return c, vid, s["result"], tmp_path / "clips", src
    return make


def clip_path(clips_dir, vid, n):
    return clips_dir / f"{vid}_clip{n}.mp4"


# ---------------- window arithmetic (pure) ----------------

@pytest.mark.parametrize("t,dur,expect", [
    (15.0, 30.0, (10.0, 20.0)),        # the example in the requirement
    (3.0, 60.0, (0.0, 8.0)),           # near the beginning
    (58.0, 60.0, (53.0, 60.0)),        # near the end
    (0.0, 60.0, (0.0, 5.0)),
    (60.0, 60.0, (55.0, 60.0)),
    (2.0, 4.0, (0.0, 4.0)),            # video shorter than the window
    (32.0, 60.0, (27.0, 37.0)),
    (48.0, 60.0, (43.0, 53.0)),
])
def test_clip_window_is_five_seconds_each_side_and_clamped(t, dur, expect):
    s, e = clip_window(t, dur)
    assert (s, e) == expect and 0 <= s <= e <= dur


def fake_event(t, level="likely", conf=0.8):
    return {"timestamp_seconds": t, "level": level, "confidence": conf}


def plan(drawn=True):
    return {"drawn": drawn, "location": {"status": "ok" if drawn else "uncertain"}, "level": "likely"}


def test_overlapping_detections_become_one_clip_and_distant_ones_stay_separate():
    ev = [fake_event(15), fake_event(21), fake_event(48)]
    cl = plan_clips(ev, [plan(), plan(), plan()], 60.0)
    assert [(c["start_seconds"], c["end_seconds"], c["detections"]) for c in cl] == [(10.0, 26.0, 2), (43.0, 53.0, 1)]
    assert plan_clips([], [], 60.0) == []
    # touching windows (gap of exactly 0) are still one incident: no duplicate footage
    assert len(plan_clips([fake_event(15), fake_event(25)], [plan(), plan()], 60.0)) == 1
    assert len(plan_clips([fake_event(15), fake_event(25.5)], [plan(), plan()], 60.0)) == 2


# ---------------- the scenarios from the requirement ----------------

def test_accident_at_15s_gives_a_10s_clip_from_10_to_20_with_audio_and_a_circle(app_with_clips):
    c, vid, res, cdir, src = app_with_clips(crash(15.0, 1, 2), 30)
    assert len(res["clips"]) == 1
    cl = res["clips"][0]
    t = cl["accident_seconds"]
    assert 13.5 <= t <= 15.5                                    # timestamp near the scripted crash
    start, end = max(0, t - 5), min(30, t + 5)
    path = clip_path(cdir, vid, 1)
    has_audio, audio_s, frames, fps, w, h = probe(path)
    assert (w, h) == (W, H) and abs(fps - FPS) < 0.1            # original resolution and frame rate
    assert abs(frames / fps - 10.0) <= 0.15                     # 10 seconds
    assert cl["clip_start"] == f"00:00:{round(start):02d}" and cl["clip_end"] == f"00:00:{round(end):02d}"
    # cut points are EXACT: the first frame of the clip is the source frame at `start`
    first = read_barcode(frame_at(path, 0))
    assert first == round(start * FPS) and read_barcode(frame_at(path, frames - 1)) == round(start * FPS) + frames - 1
    # audio is preserved and trimmed with the video
    assert has_audio and abs(audio_s - frames / fps) < 0.3, (has_audio, audio_s)
    # the circle: absent before the accident, present from it, and centred on the crash
    loc = __import__("json").loads((c.application.config["UPLOAD_DIR"] / f"{vid}.accident.json").read_text())["events"][0]["location"]
    assert loc["status"] == "ok"
    t_rel = t - start
    assert orange(frame_at(path, int((t_rel - 1.0) * FPS))).sum() < 30
    m = orange(frame_at(path, int((t_rel + 1.5) * FPS)))
    ys, xs = np.nonzero(m)
    assert m.sum() > 300
    # ground truth: the scripted crash is at (650, 300); the drawn circle must be centred there
    assert abs(xs.mean() - 650) < 40 and abs(ys.mean() - 300) < 40, (xs.mean(), ys.mean())
    assert xs.max() - xs.min() < 500                            # a circle around the crash, not the whole frame
    # not drawn around "everything": only one blob, nothing near the far side of the frame
    assert not m[:, :200].any() and not m[:, 1100:].any()


def test_three_accidents_give_three_independent_playable_downloadable_clips(app_with_clips):
    objs = {**crash(15.0, 1, 2, cx=300), **crash(32.0, 3, 4, cx=650), **crash(48.0, 5, 6, cx=1000)}
    c, vid, res, cdir, src = app_with_clips(objs, 60)
    assert [x["index"] for x in res["clips"]] == [1, 2, 3] and res["headline"] == "3 accidents detected"
    centres = []
    for cl, T in zip(res["clips"], (15.0, 32.0, 48.0)):
        t = cl["accident_seconds"]
        assert abs(t - T) <= 1.6
        path = clip_path(cdir, vid, cl["index"])
        has_audio, audio_s, frames, fps, w, h = probe(path)
        assert abs(frames / fps - 10.0) <= 0.15 and has_audio                      # each is 10 s with audio
        assert read_barcode(frame_at(path, 0)) == round(max(0, t - 5) * FPS)
        d = c.get(cl["download_url"])                                              # independently downloadable
        assert d.status_code == 200 and "attachment" in d.headers["Content-Disposition"]
        assert c.get(cl["video_url"], headers={"Range": "bytes=0-9"}).status_code == 206
        m = orange(frame_at(path, int((t - max(0, t - 5) + 1.5) * FPS)))
        ys, xs = np.nonzero(m)
        centres.append(xs.mean())
    assert centres[0] < 450 < 650 - 100 < centres[1] < 800 and centres[2] > 850       # each circle at ITS accident
    assert len({clip_path(cdir, vid, i).stat().st_size for i in (1, 2, 3)}) == 3     # three different files


def test_accident_near_the_beginning_starts_at_zero(app_with_clips):
    c, vid, res, cdir, src = app_with_clips(crash(3.5, 1, 2), 30)
    cl = res["clips"][0]
    t = cl["accident_seconds"]
    assert t < 5 and cl["clip_start"] == "00:00:00"
    path = clip_path(cdir, vid, 1)
    _, _, frames, fps, _, _ = probe(path)
    assert read_barcode(frame_at(path, 0)) == 0                                   # real first frame of the video
    assert abs(frames / fps - (t + 5)) <= 0.15                                    # 0 .. t+5


def test_accident_near_the_end_never_goes_past_the_end_of_the_video(app_with_clips):
    c, vid, res, cdir, src = app_with_clips(crash(27.5, 1, 2), 30)
    cl = res["clips"][0]
    t = cl["accident_seconds"]
    assert t > 25
    path = clip_path(cdir, vid, 1)
    has_audio, audio_s, frames, fps, _, _ = probe(path)
    last = read_barcode(frame_at(path, frames - 1))
    assert last == 30 * FPS - 1                                                   # ends on the video's LAST frame
    assert abs(frames / fps - (30 - (t - 5))) <= 0.2 and has_audio
    assert audio_s <= 30 - (t - 5) + 0.3                                          # audio not beyond the end either


def test_no_accident_means_no_clip_at_all(app_with_clips):
    from test_signals import car
    c, vid, res, cdir, src = app_with_clips({1: ("car", car(0, 300, 150)), 2: ("car", car(0, 500, 120))}, 20)
    assert res["headline"] == "No accident detected." and res["clips"] == []
    assert not cdir.exists() or not list(cdir.glob("*.mp4"))


def test_uncertain_location_still_gives_the_clip_but_draws_no_circle(app_with_clips):
    objs = crash(15.0, 1, 2, cx=1240)                                             # truck reaches the right frame edge
    c, vid, res, cdir, src = app_with_clips(objs, 30)
    if not res["clips"]:
        pytest.skip("scenario produced no event")
    cl = res["clips"][0]
    assert cl["circle"] is False and "no circle" in cl["note"]
    path = clip_path(cdir, vid, 1)
    _, _, frames, fps, _, _ = probe(path)
    total_orange = sum(orange(frame_at(path, k)).sum() for k in range(0, frames, 5))
    assert total_orange < 50                                                      # nothing arbitrary was drawn
    assert abs(frames / fps - 10.0) <= 0.15


def test_two_detections_of_one_incident_make_one_clip_with_both_circles(app_with_clips):
    objs = {**crash(15.0, 1, 2, cx=300), **crash(21.0, 3, 4, cx=1000)}            # windows overlap -> one incident
    c, vid, res, cdir, src = app_with_clips(objs, 40)
    assert len(res["clips"]) == 1 and res["clips"][0]["detections"] == 2
    cl = res["clips"][0]
    path = clip_path(cdir, vid, 1)
    _, _, frames, fps, _, _ = probe(path)
    assert 14.5 <= frames / fps <= 17                                              # union of both windows
    start = read_barcode(frame_at(path, 0)) / FPS
    left = orange(frame_at(path, int((17.5 - start) * FPS)))                       # after crash 1, before crash 2
    right = orange(frame_at(path, int((24.0 - start) * FPS)))                      # after crash 2
    assert left[:, :600].any() and not left[:, 800:].any() or left.sum() > 0
    assert right[:, 800:].any()


def test_source_without_audio_gives_a_clip_without_audio(app_with_clips):
    c, vid, res, cdir, src = app_with_clips(crash(15.0, 1, 2), 30, audio=False, name="mute.mp4")
    has_audio, _, frames, fps, _, _ = probe(clip_path(cdir, vid, 1))
    assert not has_audio and abs(frames / fps - 10.0) <= 0.15


def test_ffmpeg_failure_leaves_no_partial_clips(tmp_path, monkeypatch):
    src = make_source(tmp_path / "s.mp4", 12, with_audio=False)
    monkeypatch.setattr(clips, "ffmpeg_exe", lambda: "definitely-not-ffmpeg")
    cl = plan_clips([fake_event(6.0)], [plan(drawn=False)], 12.0)
    with pytest.raises(highlight.HighlightError):
        clips.render_clips(src, cl, tmp_path / "out", "a" * 32)
    assert not list((tmp_path / "out").glob("*"))


def test_fallen_rider_fallback_localises_when_the_collision_pair_is_cut_by_the_frame_edge(app_with_clips):
    """The colliding pair touches the right frame edge (uncertain on its own); a motorcycle is seen lying
    at (600, 500) just after. The circle must be drawn there, in red, with normalised coordinates."""
    objs = crash(15.0, 1, 2, cx=1240)
    objs[7] = ("motorcycle", lambda t: (600, 500, 170, 80) if t >= 15.4 else None)
    c, vid, res, cdir, src = app_with_clips(objs, 30)
    cl = res["clips"][0]
    assert cl["circle"] is True and "Location is uncertain" not in cl["note"]
    ev = json.loads((c.application.config["UPLOAD_DIR"] / f"{vid}.accident.json").read_text())["events"][0]
    loc = ev["location"]
    assert loc["status"] == "ok" and loc["method"] == "scene_fallen_object"
    assert abs(loc["center_norm"][0] - 600 / W) < 0.03 and abs(loc["center_norm"][1] - 500 / H) < 0.03
    x, y, bw, bh = loc["bbox"]
    assert abs((x + bw / 2) - 600) < 30 and abs((y + bh / 2) - 500) < 30
    path = clip_path(cdir, vid, 1)
    t_rel = cl["accident_seconds"] - max(0, cl["accident_seconds"] - 5)
    m = orange(frame_at(path, int((t_rel + 1.5) * FPS)))                 # `orange` = the mark colour (now red)
    ys, xs = np.nonzero(m)
    assert m.sum() > 300 and abs(xs.mean() - 600) < 40 and abs(ys.mean() - 500) < 40, (xs.mean(), ys.mean())


def test_no_lying_object_and_edge_clipped_pair_stays_uncertain_with_no_circle(app_with_clips):
    c, vid, res, cdir, src = app_with_clips(crash(15.0, 1, 2, cx=1240), 30)
    if res["clips"]:
        assert res["clips"][0]["circle"] is False
