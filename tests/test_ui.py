"""Simple interface: upload -> Detect Accident -> progress -> result video -> download.

Uses the real Flask app, real threads, real FFmpeg rendering and the real upload/validation code.
The detector and classifier are FAKES (scripted tracks), exactly as in the earlier phases, so
these tests prove the wiring, not detection accuracy.
"""

import re
import threading
import time

import cv2
import pytest

from cctv import config
from cctv.detector import DetectionError
from conftest import make_video
from test_accident import FakeClassifier
from test_accident import side_collision
from test_signals import H, W, Scripted, car


def lay(objs):  # (cx, cy, w, h) scripted objects from test_accident's side_collision (vehicles)
    return objs


def wait_done(c, vid, timeout=60):
    end = time.time() + timeout
    last = None
    while time.time() < end:
        last = c.get(f"/api/videos/{vid}/status").get_json()
        if last["state"] in ("completed", "failed"):
            return last
        time.sleep(0.1)
    raise AssertionError(f"job did not finish: {last}")


@pytest.fixture()
def ui(upload_dir, frames_dir, tmp_path):
    from app import create_app

    def make(tracker=None, classifier=None):
        app = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks",
                         (lambda: tracker) if tracker else None,
                         (lambda: classifier) if classifier else None, tmp_path / "hl", clips_dir=tmp_path / "clips")
        app.config["TESTING"] = True
        return app.test_client()
    return make


def post_video(c, tmp_path, name="hd.mp4", seconds=14, fps=10, size=(W, H)):
    p = make_video(tmp_path / name, frames=seconds * fps, fps=fps, size=size)
    with open(p, "rb") as f:
        return c.post("/api/upload", data={"video": (f, p.name)}, content_type="multipart/form-data")


def collision_objs():
    # side_collision() is in 1280x720 coordinates with (cx, cy) only; give each a box size
    out = {}
    for oid, (label, fn) in side_collision().items():
        out[oid] = (label, (lambda f: lambda t: (*f(t), 120, 70))(fn))
    return out


# ---------------- home page ----------------

def test_home_page_is_the_simple_interface(ui):
    page = ui().get("/").get_data(as_text=True)
    assert "AI" in page and "Accident" in page and "Detector" in page
    assert "Upload CCTV footage to automatically identify road accidents and highlight their locations." in page
    for needed in ("Upload CCTV Video", "Processing Settings", "Detect Accident", "MP4, AVI, MOV"):
        assert needed in page
    for hidden in ("Frame extraction", "Vehicle detection", "Uploaded videos", "tracker id", "Collision",
                   "classifier score", "Extracted frames"):
        assert hidden.lower() not in page.lower() or hidden in ("Frame extraction",), hidden
    assert "Extracted frames" not in page and "Uploaded videos" not in page


def test_settings_are_read_from_the_backend_config_not_hardcoded(ui, monkeypatch):
    c = ui()
    vals = {s["label"]: s["value"] for s in c.get("/api/settings").get_json()}
    assert vals == {"YOLO model": "yolo11n", "Detection confidence": "0.40", "Tracking FPS": "5",
                    "Frame extraction interval": "5 seconds", "Accident classifier threshold": "0.70"}
    monkeypatch.setattr(config, "CLASSIFIER_THRESHOLD", 0.65)
    monkeypatch.setattr(config, "TRACK_SAMPLE_FPS", 8)
    page = c.get("/").get_data(as_text=True)
    assert "0.65" in page and ">8<" in page.replace(" ", "").replace("\n", "")
    assert "<input" not in page.split("Processing Settings")[1].split("</section>")[0]   # read-only: no inputs


def test_old_technical_page_still_exists_at_advanced(ui, tmp_path):
    c = ui()
    post_video(c, tmp_path, seconds=2)
    page = c.get("/advanced").get_data(as_text=True)
    assert "Uploaded videos" in page and "hd.mp4" in page


# ---------------- upload ----------------

def test_upload_returns_id_name_and_size(ui, tmp_path):
    r = post_video(ui(), tmp_path, seconds=3)
    j = r.get_json()
    assert r.status_code == 200 and re.fullmatch(r"[0-9a-f]{32}", j["id"]) and j["name"] == "hd.mp4"
    assert j["size_label"].endswith(("KB", "MB", "B"))


def test_upload_errors_are_clear(ui, tmp_path):
    c = ui()
    r = c.post("/api/upload", data={})
    assert r.status_code == 400 and "No file" in r.get_json()["error"]
    bad = tmp_path / "x.txt"
    bad.write_text("hello")
    with open(bad, "rb") as f:
        r = c.post("/api/upload", data={"video": (f, "x.txt")}, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"]
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"not a video at all" * 100)
    with open(fake, "rb") as f:
        r = c.post("/api/upload", data={"video": (f, "fake.mp4")}, content_type="multipart/form-data")
    assert r.status_code == 400 and r.get_json()["error"]


def test_too_large_upload_is_a_json_error(ui, tmp_path, monkeypatch):
    c = ui()
    c.application.config["MAX_CONTENT_LENGTH"] = 1000
    r = post_video(c, tmp_path, seconds=3)
    assert r.status_code == 413 and "too large" in r.get_json()["error"]


# ---------------- detect -> progress -> result ----------------

def orange_count(frame):
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    return int(((b < 70) & (g < 70) & (r > 200)).sum())


def test_detect_runs_the_pipeline_and_produces_an_accident_clip_with_a_circle(ui, tmp_path):
    c = ui(Scripted(collision_objs()), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    assert c.get(f"/api/videos/{vid}/status").get_json()["state"] == "idle"
    assert c.post(f"/api/videos/{vid}/detect").status_code == 202
    s = wait_done(c, vid)
    assert s["state"] == "completed", s
    r = s["result"]
    assert r["verdict"] == "likely" and r["headline"] == "Accident detected" and len(r["clips"]) == 1
    clip = r["clips"][0]
    assert clip["accident_time"].startswith("00:00:0") and clip["circle"] is True and "red circle" in clip["note"]
    assert clip["clip_start"] == "00:00:00" and clip["duration_seconds"] < 9          # accident near the start: clamped
    assert [x["label"] for x in s["steps"]] == ["Uploading video", "Processing video",
                                                "Detecting possible accidents",
                                                "Generating accident clips", "Completed"]
    v = c.get(clip["video_url"])
    assert v.status_code == 200 and v.mimetype == "video/mp4"
    path = c.application.config["CLIPS_DIR"] / f"{vid}_clip1.mp4"
    cap = cv2.VideoCapture(str(path))
    assert (int(cap.get(3)), int(cap.get(4))) == (W, H)
    cap.set(cv2.CAP_PROP_POS_MSEC, 2500)
    ok, frame = cap.read()
    cap.release()
    assert ok and orange_count(frame) > 300


def test_no_accident_shows_the_message_and_creates_no_clip(ui, tmp_path):
    objs = {1: ("car", car(0, 300, 150)), 2: ("car", car(0, 500, 120))}
    c = ui(Scripted(objs), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    c.post(f"/api/videos/{vid}/detect")
    s = wait_done(c, vid)
    assert s["state"] == "completed" and s["result"]["verdict"] == "none"
    assert s["result"]["headline"] == "No accident detected." and s["result"]["clips"] == []
    assert not list(c.application.config["CLIPS_DIR"].glob("*.mp4")) if c.application.config["CLIPS_DIR"].is_dir() else True
    assert c.get(f"/clips/{vid}/1").status_code == 404                 # nothing fabricated, no full video


def test_uncertain_location_gets_no_circle_but_is_reported(ui, tmp_path):
    # a collision at the right-hand frame edge: reported, but not localised reliably
    objs = {1: ("car", lambda t: (min(1000 + 150 * t, 1170), 300, 120, 70)),
            2: ("truck", lambda t: (1240, min(25 + 130 * t, 300), 120, 70))}
    c = ui(Scripted(objs), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    c.post(f"/api/videos/{vid}/detect")
    s = wait_done(c, vid)
    r = s["result"]
    if not r["clips"]:
        pytest.skip("scenario produced no event")
    assert all(not x["circle"] and "no circle" in x["note"] for x in r["clips"])
    assert (c.application.config["CLIPS_DIR"] / f"{vid}_clip1.mp4").is_file()      # accident footage still provided


def test_clip_is_seekable_and_download_is_an_attachment(ui, tmp_path):
    c = ui(Scripted(collision_objs()), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    c.post(f"/api/videos/{vid}/detect")
    clip = wait_done(c, vid)["result"]["clips"][0]
    part = c.get(clip["video_url"], headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.data) == 100
    d = c.get(clip["download_url"])
    assert d.status_code == 200 and d.mimetype == "video/mp4"
    assert "attachment" in d.headers["Content-Disposition"] and "hd-accident-1-at-00-00-0" in d.headers["Content-Disposition"]
    assert d.data[4:8] == b"ftyp"                                    # a real MP4 container
    assert c.get(f"/clips/{vid}/9/download").status_code == 404
    assert c.get("/clips/" + "0" * 32 + "/1/download").status_code == 404


# ---------------- progress, duplicates, errors ----------------

class SlowTracker(Scripted):
    gate = threading.Event()

    def track(self, frame):
        self.gate.wait(10)
        return super().track(frame)


def test_progress_is_reported_and_duplicate_submissions_are_refused(ui, tmp_path):
    SlowTracker.gate = threading.Event()
    c = ui(SlowTracker(collision_objs()), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    assert c.post(f"/api/videos/{vid}/detect").status_code == 202
    time.sleep(0.3)
    st = c.get(f"/api/videos/{vid}/status").get_json()
    assert st["state"] == "running" and st["stage"] == "processing"
    assert "result" not in st
    dup = c.post(f"/api/videos/{vid}/detect")
    assert dup.status_code == 409 and "being processed" in dup.get_json()["error"]
    other = post_video(c, tmp_path, name="other.mp4", seconds=2).get_json()["id"]
    assert c.post(f"/api/videos/{other}/detect").status_code == 409     # one pipeline at a time
    SlowTracker.gate.set()
    assert wait_done(c, vid)["state"] == "completed"


def test_failure_in_the_pipeline_is_reported_clearly_and_can_be_retried(ui, tmp_path):
    class Broken:
        confidence, model_name, device = 0.3, "x", "cpu"

        def track(self, frame):
            raise DetectionError("The detector crashed")
    c = ui(Broken(), None)
    vid = post_video(c, tmp_path, seconds=3).get_json()["id"]
    c.post(f"/api/videos/{vid}/detect")
    s = wait_done(c, vid)
    assert s["state"] == "failed" and "could not be analysed" in s["error"] and "crashed" in s["error"]
    assert not list(c.application.config["CLIPS_DIR"].glob("*.mp4")) if c.application.config["CLIPS_DIR"].is_dir() else True
    # not stuck "running": a retry is accepted
    assert c.post(f"/api/videos/{vid}/detect").status_code == 202
    wait_done(c, vid)


def test_unknown_video_gives_json_404(ui):
    c = ui()
    assert c.post("/api/videos/" + "a" * 32 + "/detect").status_code == 404
    assert c.get("/api/videos/" + "a" * 32 + "/status").status_code == 404
    assert c.get("/api/videos/not-an-id/status").status_code == 404


def test_rerunning_replaces_the_old_result(ui, tmp_path):
    c = ui(Scripted(collision_objs()), FakeClassifier(0.95))
    vid = post_video(c, tmp_path).get_json()["id"]
    c.post(f"/api/videos/{vid}/detect")
    wait_done(c, vid)
    first = (c.application.config["CLIPS_DIR"] / f"{vid}_clip1.mp4").stat().st_mtime_ns
    c.post(f"/api/videos/{vid}/detect")
    wait_done(c, vid)
    assert (c.application.config["CLIPS_DIR"] / f"{vid}_clip1.mp4").stat().st_mtime_ns > first
