"""Phase 4 tests.

SYNTHETIC / MOCKED: scripted vehicle trajectories and fake detectors/classifiers. They
prove the logic does what it is designed to do. They say NOTHING about accuracy on real
CCTV footage, which has not been measured (no real accident footage is available yet).

REAL MODEL: real YOLO11n + ByteTrack and the real 3D ResNet, run on real images.
"""

import json
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

from cctv import accident, collision, config, tracking
from cctv.accident import level_for, run_accident_analysis
from cctv.classifier import AccidentClassifier, ClassifierError
from cctv.collision import CollisionParams, find_candidates

from conftest import make_video

W, H, FPS = 1280, 720, 5.0
CAR = (100, 60)  # box size; body length = sqrt(100*60) = 77 px


def box(cx, cy, size=CAR):
    return [int(cx - size[0] / 2), int(cy - size[1] / 2), int(cx + size[0] / 2), int(cy + size[1] / 2)]


def make_tracks(vehicles: dict, duration=14.0, fps=FPS, w=W, h=H):
    """vehicles: id -> (label, fn(t) -> (cx, cy) or None when absent)."""
    frames = []
    for k in range(int(duration * fps)):
        t = round(k / fps, 3)
        boxes = []
        for vid, (label, fn) in vehicles.items():
            pos = fn(t)
            if pos is not None:
                boxes.append([vid, label, 0.9, *box(*pos)])
        frames.append({"f": k * 2, "t": t, "b": boxes})
    meta = {"format": 1, "fps": 10.0, "width": w, "height": h, "frame_count": int(duration * 10),
            "duration_seconds": duration, "sample_fps": fps, "confidence": 0.3,
            "model": "synthetic", "device": "cpu", "frames_sampled": len(frames),
            "frames_inferred": len(frames), "frames_skipped_empty": 0,
            "tracker_ids_seen": len(vehicles), "elapsed_seconds": 0}
    return {"meta": meta, "frames": frames}


def line(x0, y0, vx, vy, stop_at=None):
    """Straight-line mover; frozen from `stop_at` seconds on."""
    def f(t):
        tt = t if stop_at is None else min(t, stop_at)
        return (x0 + vx * tt, y0 + vy * tt)
    return f


# ---------------- collision logic on SYNTHETIC trajectories ----------------

def side_collision():
    # A drives right, B drives down, they meet at (600, 300) at t=2.5, both stop dead.
    return {1: ("car", line(225, 300, 150, 0, stop_at=2.5)),
            2: ("truck", line(600, 25, 0, 110, stop_at=2.5))}


def test_synthetic_side_collision_is_flagged_near_contact_time():
    cands = find_candidates(make_tracks(side_collision()))
    assert len(cands) == 1
    c = cands[0]
    assert 1.6 <= c.t_impact <= 2.6, c.t_impact
    assert c.rule_score >= 0.5
    assert c.signals["decel"] >= 0.9 and c.signals["stopped"] == 1.0
    assert sorted(c.track_ids) == [1, 2]
    assert {v["label"] for v in c.involved} == {"car", "truck"}
    assert all(v["speed_before"] > 1.0 and v["speed_after"] < 0.15 for v in c.involved)


def test_synthetic_rear_end_collision_is_flagged():
    lead = line(100, 300, 60, 0, stop_at=2.3)                    # slow lead car, shoved then still
    follower = lambda t: (min(-250 + 230 * t, lead(t)[0] - 80), 300)  # fast bus, blocked by the lead
    cands = find_candidates(make_tracks({1: ("car", lead), 2: ("bus", follower)}))
    assert len(cands) == 1 and cands[0].signals["stopped"] == 1.0
    assert cands[0].signals["decel"] >= 0.9 and cands[0].signals["closing"] > 0.3


def test_synthetic_normal_traffic_is_not_flagged():
    v = {1: ("car", line(0, 200, 150, 0)), 2: ("car", line(0, 400, 120, 0)),
         3: ("bus", line(1280, 550, -100, 0)), 4: ("motorcycle", line(300, 0, 0, 90))}
    assert find_candidates(make_tracks(v)) == []


def test_synthetic_overtaking_with_overlap_is_not_flagged():
    # Boxes overlap for ~1 s while one car passes the other, but nobody slows or turns.
    v = {1: ("car", line(100, 300, 100, 0)), 2: ("car", line(0, 320, 180, 0))}
    assert find_candidates(make_tracks(v)) == []


def test_synthetic_traffic_jam_and_parked_cars_are_not_flagged():
    jam = {1: ("car", line(300, 300, 8, 0)), 2: ("car", line(380, 305, 6, 0))}
    parked = {1: ("car", line(300, 300, 0, 0)), 2: ("car", line(380, 305, 0, 0))}
    assert find_candidates(make_tracks(jam)) == []
    assert find_candidates(make_tracks(parked)) == []


def test_synthetic_hard_braking_without_contact_is_not_flagged():
    v = {1: ("car", line(100, 300, 200, 0, stop_at=3.0)), 2: ("car", line(100, 500, 20, 0))}
    assert find_candidates(make_tracks(v)) == []


def test_synthetic_contact_without_change_of_motion_is_not_flagged():
    # Known limitation, documented: a glancing contact where nobody changes speed or direction.
    v = {1: ("car", line(400, 300, 0, 80)), 2: ("car", line(300, 320, 130, 0))}
    assert find_candidates(make_tracks(v)) == []


def test_synthetic_sharp_turn_after_contact_scores_heading():
    def swerve(t):
        return (225 + 150 * t, 300) if t < 2.5 else (225 + 150 * 2.5, 300 + 150 * (t - 2.5))
    v = {1: ("car", swerve), 2: ("car", line(600, 300, 0, 0))}
    cands = find_candidates(make_tracks(v), CollisionParams(score_threshold=0.3))
    assert cands and cands[0].signals["heading"] >= 0.5


def test_synthetic_exit_through_frame_edge_is_not_a_vanish_signal():
    # B drives off the right edge right after touching A: no "vanished" credit.
    v = {1: ("car", line(1000, 300, 60, 0)), 2: ("car", line(700, 300, 330, 0))}
    for c in find_candidates(make_tracks(v), CollisionParams(score_threshold=0.0)):
        assert c.signals["vanished"] == 0.0


def test_synthetic_repeated_contacts_merge_into_one_event():
    v = side_collision()
    v[1] = ("car", lambda t, f=v[1][1]: (f(t)[0] + (6 if int(t * 5) % 2 else 0), f(t)[1]))  # jitter
    assert len(find_candidates(make_tracks(v))) == 1


def test_synthetic_two_separate_crashes_give_two_events():
    def enters(fn, t_in):  # vehicle that only appears from t_in on
        return lambda t: fn(t) if t >= t_in else None
    v = side_collision()                                              # crash 1 at ~2 s
    v[3] = ("car", enters(line(-250 + 150 * 0, 500, 150, 0, stop_at=9.0), 0))
    v[3] = ("car", enters(lambda t: (1100 - 150 * (9.0 - min(t, 9.0)), 500), 3.0))
    v[4] = ("bus", enters(lambda t: (1100, 500 - 110 * (9.0 - min(t, 9.0))), 4.5))  # crash 2 at ~9 s
    cands = find_candidates(make_tracks(v, duration=16))
    times = sorted(c.t_impact for c in cands)
    assert len(times) == 2, times
    assert 1.6 <= times[0] <= 2.6 and 7.5 <= times[1] <= 9.2


def test_synthetic_vehicle_lost_by_detector_at_impact_is_still_flagged():
    """Seen on the real staged run: at impact YOLO drops one vehicle, so boxes never overlap.
    A (moving right) and B (moving left) get within a few px, B then vanishes, A stops."""
    a = lambda t: (150 + 300 * min(t, 1.6), 300)               # at t=1.2 A spans x 460-560
    b = lambda t: (1100 - 400 * t, 300) if t < 1.3 else None   # at t=1.2 B spans x 570-670, then lost
    cands = find_candidates(make_tracks({1: ("bus", a), 2: ("bus", b)}))
    assert len(cands) == 1
    assert cands[0].signals["vanished"] == 1.0 and cands[0].signals["decel"] >= 0.9
    assert cands[0].signals["overlap"] == 0.5          # near contact only: partial credit


def test_synthetic_normal_queueing_behind_stopped_car_is_not_flagged():
    """False-positive guard: a car brakes smoothly over ~3 s and halts bumper-to-bumper
    behind a stopped car. Boxes get within the near-contact gap but nobody 'crashes'."""
    def brakes(t):  # starts at 150 px/s (1.9 BL/s), constant deceleration to rest at t=3
        tt = min(t, 3.0)
        return (200 + 150 * tt - 25 * tt * tt, 300)
    stopped = lambda t: (200 + 225 - 0 + 120, 300)      # parked at the end of the braking car's path
    assert find_candidates(make_tracks({1: ("car", brakes), 2: ("car", stopped)})) == []


def test_synthetic_close_pass_in_adjacent_lanes_is_not_flagged():
    v = {1: ("car", line(0, 300, 200, 0)), 2: ("car", line(0, 375, 90, 0))}  # ~15 px between lanes
    assert find_candidates(make_tracks(v)) == []


def test_synthetic_threshold_controls_sensitivity():
    tracks = make_tracks(side_collision())
    assert find_candidates(tracks, CollisionParams(score_threshold=0.99)) == []
    assert find_candidates(tracks, CollisionParams(score_threshold=0.3))


# ---------------- fusion rules ----------------

def test_level_likely_needs_both_stages():
    assert level_for(0.8, 0.9, 0.5, 0.7)[0] == "likely"
    assert level_for(0.8, 0.3, 0.5, 0.7)[0] == "possible"
    assert level_for(0.8, None, 0.5, 0.7)[0] == "possible"


def test_possible_confidence_is_capped_and_never_confirmed():
    level, conf = level_for(1.0, None, 0.5, 0.7)
    assert level == "possible" and conf <= accident.POSSIBLE_CAP
    assert level_for(0.6, 1.0, 0.5, 0.7)[1] <= 1.0


# ---------------- tracking pass + pipeline with FAKE detector/classifier ----------------

class ScriptedTracker:
    """Pretends to be YOLO+ByteTrack: returns scripted boxes per analysed frame."""
    confidence, model_name, device = 0.3, "scripted", "cpu"

    def __init__(self, vehicles, fps=FPS):
        self.vehicles, self.fps, self.calls = vehicles, fps, 0

    def track(self, frame):
        t = self.calls / self.fps
        self.calls += 1
        out = []
        for vid, (label, fn) in self.vehicles.items():
            pos = fn(t)
            if pos is not None:
                b = box(*pos)
                out.append(tracking_box(vid, label, b))
        return out


def tracking_box(vid, label, b):
    from cctv.detector import TrackedBox
    return TrackedBox(vid, label, 0.9, *b)


class FakeClassifier:
    name, device = "fake-classifier.pt", "cpu"

    def __init__(self, score=0.9, error=None):
        self.score, self.error, self.windows = score, error, []

    def score_window(self, video_path, t0, t1):
        self.windows.append((t0, t1))
        if self.error:
            raise ClassifierError(self.error)
        return self.score


def stored(client, tmp_path, name="road.mp4", seconds=14, fps=10):
    p = make_video(tmp_path / name, frames=seconds * fps, fps=fps, size=(160, 120))
    with open(p, "rb") as f:
        r = client.post("/upload", data={"video": (f, p.name)}, content_type="multipart/form-data")
    vid = re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)
    from cctv import storage
    return storage.get_video(client.application.config["UPLOAD_DIR"], vid)


def analyse(client, record, tracker, classifier, tmp_path, **kw):
    kw.setdefault("sample_fps", FPS)
    return run_accident_analysis(
        record, client.application.config["UPLOAD_DIR"], tmp_path / "tracks",
        lambda: tracker, (lambda: classifier) if classifier else None,
        track_conf=0.3, collision_params=CollisionParams(),
        classifier_threshold=0.7, **kw)


def test_pipeline_likely_when_both_stages_agree(client, tmp_path):
    rec = stored(client, tmp_path)
    clf = FakeClassifier(0.92)
    s = analyse(client, rec, ScriptedTracker(side_collision()), clf, tmp_path)
    assert s["status"] == "completed" and s["accident_detected"] is True
    e = s["events"][0]
    assert e["level"] == "likely" and e["classifier_score"] == 0.92
    assert 1.6 <= e["timestamp_seconds"] <= 2.6 and e["timestamp"].startswith("00:00:0")
    assert e["segment"]["start_seconds"] == 0.0                       # clamped, no negative time
    assert e["segment"]["end_seconds"] <= s["tracking"]["duration_seconds"]
    assert len(clf.windows) == 1                                      # classifier only on candidates
    assert {v["label"] for v in e["involved_vehicles"]} == {"car", "truck"}


def test_pipeline_possible_when_classifier_disagrees(client, tmp_path):
    rec = stored(client, tmp_path)
    s = analyse(client, rec, ScriptedTracker(side_collision()), FakeClassifier(0.2), tmp_path)
    assert s["accident_detected"] is False and s["possible_accident"] is True
    assert s["events"][0]["level"] == "possible" and s["events"][0]["confidence"] <= 0.6


def test_pipeline_normal_traffic_reports_no_events(client, tmp_path):
    rec = stored(client, tmp_path)
    cars = {1: ("car", line(0, 200, 150, 0)), 2: ("bus", line(1280, 500, -120, 0))}
    clf = FakeClassifier(0.99)  # an eager classifier must not create events by itself
    s = analyse(client, rec, ScriptedTracker(cars), clf, tmp_path)
    assert s["status"] == "completed" and s["events"] == []
    assert s["accident_detected"] is False and s["possible_accident"] is False
    assert clf.windows == []
    assert s["classifier"]["note"] == "not needed: no candidate events"


def test_pipeline_without_classifier_is_possible_only(client, tmp_path):
    rec = stored(client, tmp_path)
    s = analyse(client, rec, ScriptedTracker(side_collision()), None, tmp_path)
    assert s["accident_detected"] is False and s["events"][0]["level"] == "possible"
    assert s["classifier"]["name"] is None


def test_pipeline_classifier_error_is_recorded_not_fatal(client, tmp_path):
    rec = stored(client, tmp_path)
    s = analyse(client, rec, ScriptedTracker(side_collision()),
                FakeClassifier(error="Classifier inference failed: boom"), tmp_path)
    assert s["status"] == "completed" and "boom" in s["events"][0]["classifier_error"]
    assert s["events"][0]["level"] == "possible"


def test_tracks_are_saved_reused_and_timestamps_match_video(client, tmp_path):
    rec = stored(client, tmp_path)                       # 14 s at 10 fps
    t1 = ScriptedTracker(side_collision())
    s1 = analyse(client, rec, t1, FakeClassifier(), tmp_path)
    assert s1["tracks_reused"] is False and t1.calls == 70   # 14 s x 5 fps
    meta = s1["tracking"]
    assert meta["frames_sampled"] == 70 and meta["duration_seconds"] == 14.0
    saved = tracking.load_tracks(tmp_path / "tracks" / f"{rec['id']}.tracks.json")
    assert [fr["t"] for fr in saved["frames"][:4]] == [0.0, 0.2, 0.4, 0.6]
    t2 = ScriptedTracker(side_collision())
    s2 = analyse(client, rec, t2, FakeClassifier(), tmp_path)
    assert s2["tracks_reused"] is True and t2.calls == 0     # no second detector pass


def test_changed_settings_trigger_new_tracking(client, tmp_path):
    rec = stored(client, tmp_path)
    analyse(client, rec, ScriptedTracker({}), None, tmp_path, sample_fps=5)
    t2 = ScriptedTracker({}, fps=2.0)
    s = analyse(client, rec, t2, None, tmp_path, sample_fps=2)
    assert s["tracks_reused"] is False and t2.calls == 28


def test_empty_quiet_scene_skips_most_inference(tmp_path):
    path = tmp_path / "quiet.mp4"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), 10, (160, 120))
    for _ in range(100):
        wr.write(np.full((120, 160, 3), 90, np.uint8))
    wr.release()
    tr = ScriptedTracker({})
    out = tracking.track_video(path, tr, 5)
    assert out["meta"]["frames_sampled"] == 50
    assert out["meta"]["frames_inferred"] < 5 and out["meta"]["frames_skipped_empty"] > 45
    assert all(fr["b"] == [] for fr in out["frames"])


def test_busy_scene_is_never_skipped(tmp_path):
    path = make_video(tmp_path / "busy.mp4", frames=100, fps=10, size=(160, 120))
    tr = ScriptedTracker({1: ("car", line(100, 100, 5, 0))})
    out = tracking.track_video(path, tr, 5)
    assert out["meta"]["frames_inferred"] == 50 and out["meta"]["frames_skipped_empty"] == 0


def test_unreadable_video_raises_clean_error(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    from cctv.detector import DetectionError
    with pytest.raises(DetectionError):
        tracking.track_video(bad, ScriptedTracker({}), 5)


def test_capture_released_even_when_tracker_fails(tmp_path, monkeypatch):
    path = make_video(tmp_path / "v.mp4", frames=50, fps=10, size=(64, 48))
    created = []
    real = cv2.VideoCapture

    class Spy:
        def __init__(self, *a):
            self.cap, self.released = real(*a), False
            created.append(self)

        def __getattr__(self, n):
            return getattr(self.cap, n)

        def release(self):
            self.released = True
            self.cap.release()

    class Boom(ScriptedTracker):
        def track(self, frame):
            raise RuntimeError("tracker exploded")

    monkeypatch.setattr(tracking.cv2, "VideoCapture", Spy)
    with pytest.raises(RuntimeError):
        tracking.track_video(path, Boom({}), 5)
    assert created[-1].released


def test_no_clip_or_annotation_files_are_created(client, tmp_path):
    rec = stored(client, tmp_path)
    analyse(client, rec, ScriptedTracker(side_collision()), FakeClassifier(), tmp_path)
    produced = {p.suffix for p in tmp_path.rglob("*") if p.is_file()}
    assert produced <= {".mp4", ".json"}                  # only the upload + json results
    assert not list(tmp_path.rglob("*clip*"))


# ---------------- Flask integration (fake models) ----------------

@pytest.fixture()
def app_client(upload_dir, frames_dir, tmp_path):
    from app import create_app

    def make(tracker, classifier):
        app = create_app(upload_dir, frames_dir, tmp_path / "annotated", None, tmp_path / "tracks",
                         lambda: tracker, (lambda: classifier) if classifier else None)
        app.config["TESTING"] = True
        return app.test_client()
    return make


def upload_video(c, tmp_path, seconds=14):
    p = make_video(tmp_path / "road.mp4", frames=seconds * 10, fps=10, size=(160, 120))
    with open(p, "rb") as f:
        r = c.post("/upload", data={"video": (f, p.name)}, content_type="multipart/form-data")
    return re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)


def test_page_shows_yes_with_event_details(app_client, tmp_path):
    c = app_client(ScriptedTracker(side_collision()), FakeClassifier(0.95))
    vid = upload_video(c, tmp_path)
    page = c.post(f"/videos/{vid}/accident", follow_redirects=True).data.decode()
    assert "Accident detected" in page and "YES (likely)" in page and "LIKELY" in page
    assert "Read before trusting these results" in page and "not a verified vehicle count" in page


def test_page_shows_no_for_normal_traffic(app_client, tmp_path):
    c = app_client(ScriptedTracker({1: ("car", line(0, 200, 150, 0))}), FakeClassifier(0.99))
    vid = upload_video(c, tmp_path)
    page = c.post(f"/videos/{vid}/accident", follow_redirects=True).data.decode()
    assert "no accident events found" in page and "<strong>NO</strong>" in page


def test_page_reports_tracker_failure(app_client, tmp_path):
    from cctv.detector import DetectionError

    def broken():
        raise DetectionError("Could not load YOLO model 'x': offline")

    c = app_client(None, None)
    c.application.config["TRACKER_FACTORY"] = broken
    vid = upload_video(c, tmp_path)
    page = c.post(f"/videos/{vid}/accident", follow_redirects=True).data.decode()
    assert "Accident analysis failed" in page and "offline" in page


def test_unknown_video_404_and_older_features_still_work(app_client, tmp_path):
    c = app_client(ScriptedTracker({}), None)
    assert c.post("/videos/" + "0" * 32 + "/accident").status_code == 404
    vid = upload_video(c, tmp_path)
    page = c.get(f"/videos/{vid}").data.decode()
    for section in ("Frame extraction", "Vehicle detection", "Accident detection"):
        assert section in page


# ---------------- REAL MODELS ----------------

def real_models_available():
    return (config.MODELS_DIR / config.YOLO_MODEL).is_file() and config.CLASSIFIER_WEIGHTS.is_file()


needs_models = pytest.mark.skipif(not real_models_available(), reason="model weights not downloaded")


@pytest.fixture(scope="module")
def real_classifier():
    pytest.importorskip("torch")
    return AccidentClassifier(config.CLASSIFIER_WEIGHTS, "cpu")


@needs_models
def test_real_classifier_loads_and_reads_window(real_classifier, tmp_path):
    v = make_video(tmp_path / "w.avi", fourcc="MJPG", frames=100, fps=10, size=(160, 120))
    clip = real_classifier.read_window(v, 2.0, 5.0)
    assert clip.shape == (16, 112, 112, 3) and clip.dtype == np.float32
    assert 0.0 <= clip.min() and clip.max() <= 1.0


@needs_models
def test_real_classifier_score_is_valid_and_deterministic(real_classifier, tmp_path):
    v = make_video(tmp_path / "w.avi", fourcc="MJPG", frames=100, fps=10, size=(160, 120))
    a, b = real_classifier.score_window(v, 2.0, 5.0), real_classifier.score_window(v, 2.0, 5.0)
    assert 0.0 <= a <= 1.0 and a == pytest.approx(b, abs=1e-6)  # plumbing only; says nothing about accuracy


@needs_models
def test_real_classifier_handles_window_outside_video(real_classifier, tmp_path):
    v = make_video(tmp_path / "s.avi", fourcc="MJPG", frames=30, fps=10, size=(160, 120))
    assert real_classifier.read_window(v, -5.0, 1.0).shape[0] == 16     # before start
    assert real_classifier.read_window(v, 2.5, 20.0).shape[0] == 16     # past the end -> padded


def test_real_classifier_missing_weights_message(tmp_path):
    with pytest.raises(ClassifierError, match="weights not found"):
        AccidentClassifier(tmp_path / "nope.pt")


@needs_models
def test_real_yolo_bytetrack_keeps_one_id_for_one_moving_bus(tmp_path, upload_dir, frames_dir):
    """Real YOLO + real ByteTrack on a real bus photo sliding across the frame: one track id,
    no accident (a single vehicle can never trigger the vehicle-vs-vehicle detector)."""
    import ultralytics
    from app import create_app
    from cctv.detector import VehicleDetector

    bus = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    bus = cv2.resize(bus, (330, 440))
    path = tmp_path / "bus_slide.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
    for i in range(80):  # 8 s, bus moves 5 px per frame
        canvas = np.full((720, 1280, 3), 110, np.uint8)
        x = 100 + 5 * i
        canvas[140:580, x:x + 330] = bus
        wr.write(canvas)
    wr.release()

    out = tracking.track_video(
        path, VehicleDetector(config.YOLO_MODEL, config.MODELS_DIR, "cpu", 0.3, 640), 5)
    # people printed on the bus photo are now tracked too (Phase 4 general-purpose): judge the BUS
    ids = {b[0] for fr in out["frames"] for b in fr["b"] if b[1] == "bus"}
    assert out["meta"]["frames_sampled"] == 40
    assert len(ids) == 1
    assert {b[1] for fr in out["frames"] for b in fr["b"]} <= {"bus", "person"}
    assert sum(1 for fr in out["frames"] if any(b[1] == "bus" for b in fr["b"])) >= 36   # nearly every frame
    assert find_candidates(out) == []

    # And the full pipeline on the real models, end to end: an honest real NEGATIVE case.
    client = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks").test_client()
    with open(path, "rb") as f:
        r = client.post("/upload", data={"video": (f, path.name)}, content_type="multipart/form-data")
    vid = re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)
    client.post(f"/videos/{vid}/accident")
    s = json.loads((upload_dir / f"{vid}.accident.json").read_text())
    assert s["status"] == "completed" and s["events"] == [] and s["accident_detected"] is False
    assert s["tracking"]["model"] == config.YOLO_MODEL


@needs_models
def test_real_models_on_staged_bus_scene_collision_vs_control(tmp_path, upload_dir, frames_dir):
    """STAGED, not real footage: two real bus photos composited on a grey canvas.
    'collide': they drive toward each other and stop dead on contact (YOLO drops one bus at
    impact, as it would in a real crash). 'control': they pass in different lanes."""
    import ultralytics
    from app import create_app

    bus = cv2.resize(cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg")), (220, 293))
    imgs = (bus, cv2.flip(bus, 1))

    def render(name, positions):
        path = tmp_path / f"{name}.avi"
        wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 10, (1280, 720))
        for i in range(100):
            canvas = np.full((720, 1280, 3), 110, np.uint8)
            for img, (x, y) in zip(imgs, positions(i)):
                x0, x1 = max(0, int(x)), min(1280, int(x) + 220)
                if x1 > x0:
                    canvas[int(y):int(y) + 293, x0:x1] = img[:, x0 - int(x):x1 - int(x)]
            wr.write(canvas)
        wr.release()
        return path

    collide = render("collide", lambda i: [(30 * min(i, 17), 200), (1050 - 30 * min(i, 17), 200)])
    control = render("control", lambda i: [(30 * i - 220, 60), (1280 - 30 * i, 400)])

    class AlwaysYes:  # isolate the motion stage: classifier says yes to anything
        name, device = "always-yes", "cpu"
        def score_window(self, *a):
            return 0.99

    client = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks",
                        None, lambda: AlwaysYes()).test_client()
    results = {}
    for name, path in (("collide", collide), ("control", control)):
        with open(path, "rb") as f:
            r = client.post("/upload", data={"video": (f, path.name)}, content_type="multipart/form-data")
        vid = re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)
        client.post(f"/videos/{vid}/accident")
        results[name] = json.loads((upload_dir / f"{vid}.accident.json").read_text())
    assert results["collide"]["status"] == results["control"]["status"] == "completed"
    assert len(results["collide"]["events"]) == 1
    assert 1.2 <= results["collide"]["events"][0]["timestamp_seconds"] <= 2.2
    assert results["control"]["events"] == []   # an enthusiastic classifier alone creates nothing


# ---------------- REAL accident footage (user-supplied; skipped if the file is absent) ----------------

def _real_clip():
    import glob
    hits = glob.glob(str(Path.home() / "Downloads" / "vidssave.com*Cyberabad*.mp4"))
    return Path(hits[0]) if hits else None


@needs_models
@pytest.mark.skipif(_real_clip() is None, reason="real accident clip not on this machine")
def test_real_accident_clip_cyberabad(tmp_path, upload_dir, frames_dir):
    """Real elevated-CCTV clip, 29.6 s, 1280x720, busy road. A motorcycle rider is hit at
    ~14.5-14.7 s (verified by eye). Documented REAL result of the current system: it surfaces a
    POSSIBLE event within ~1 s of the impact, attributes it to the wrong vehicle pair, and the
    unvalidated classifier does not confirm it. This test pins that honest behaviour: the event
    must be near the impact and must never be reported as confirmed/likely on this evidence."""
    from app import create_app

    client = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks").test_client()
    with open(_real_clip(), "rb") as f:
        r = client.post("/upload", data={"video": (f, "clip.mp4")}, content_type="multipart/form-data")
    vid = re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)
    client.post(f"/videos/{vid}/accident")
    s = json.loads((upload_dir / f"{vid}.accident.json").read_text())
    assert s["status"] == "completed", s["error"]
    assert s["tracking"]["frames_sampled"] >= 140
    assert 1 <= len(s["events"]) <= 3                       # not a flood of false alarms
    assert any(13.5 <= e["timestamp_seconds"] <= 16.0 for e in s["events"])
    assert all(e["level"] != "confirmed" for e in s["events"])
    assert s["accident_detected"] is False                  # classifier did not agree (score ~0.13)

    # Phase 5 on the same REAL clip: the flagged pair sits at the right frame edge, so the
    # location is reported as uncertain and NO circle is drawn (nothing invented).
    client.post(f"/videos/{vid}/highlight", data={"include_possible": "1"})
    h = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert h["status"] == "completed"
    for e in h["events"]:
        assert e["drawn"] or "localisation uncertain" in e["skipped"]
    # REAL footage: the fall site is localised from the frames around the timestamp (the collision pair
    # alone was uncertain). The fallen motorcycle lies at about x 615-800, y 295-400 in the 1280x720 frame.
    e0 = h["events"][0]
    assert e0["drawn"], e0
    loc = e0["location"]
    assert loc["method"] == "scene_fallen_object"
    cx, cy = loc["center"]
    assert 560 <= cx <= 860 and 280 <= cy <= 440, loc["center"]
    assert 0.4 <= loc["center_norm"][0] <= 0.7 and 0.35 <= loc["center_norm"][1] <= 0.62
    # BOTH parties: the fallen motorcycle AND the dark SUV (track 297) that met it are in the ring with the impact point
    import math
    ids = {o["track_id"] for o in loc["parties"]["other"]}
    assert 297 in ids and loc["parties"]["responsibility"] in ("identified", "not_identified")
    assert math.dist(loc["impact_point"], loc["center"]) < loc["radius"]
    vb = loc["parties"]["victim"]["box"]
    assert all(math.dist(loc["center"], (x, y)) <= loc["radius"] for x in (vb[0], vb[2]) for y in (vb[1], vb[3]))
    assert h["circles_drawn"] == sum(e["drawn"] for e in h["events"])
