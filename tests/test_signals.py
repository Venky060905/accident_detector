"""Phase 4 (general-purpose): fall / person / overturn / abnormal-stop signals and evidence fusion.

ALL scenarios here are SYNTHETIC trajectories (tracks written by hand). They prove the logic
behaves as designed, including that look-alike NORMAL scenes are not flagged. They say nothing
about accuracy on real footage; scenarios without real footage stay UNVALIDATED (see report).
The REAL-model tests are at the bottom and are marked as such.
"""

import json
import re

import cv2
import numpy as np
import pytest

from cctv import accident, config, pose
from cctv.accident import run_accident_analysis
from cctv.collision import CollisionParams, build_tracks, find_candidates
from cctv.evidence import cluster, decide, from_candidate
from cctv.signals import (SignalParams, find_abnormal_stops, find_falls, find_overturns,
                          find_person_vehicle, rider_person_ids)

from conftest import make_video
from test_accident import FakeClassifier, ScriptedTracker, stored

W, H, FPS = 1280, 720, 5.0


def make(objs: dict, duration=14.0, fps=FPS):
    """objs: id -> (label, fn(t) -> (cx, cy, w, h) | None)."""
    frames = []
    for k in range(int(duration * fps)):
        t = round(k / fps, 3)
        boxes = []
        for oid, (label, fn) in objs.items():
            v = fn(t)
            if v is not None:
                cx, cy, w, h = v
                boxes.append([oid, label, 0.9, int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)])
        frames.append({"f": k * 2, "t": t, "b": boxes})
    meta = {"format": 2, "fps": 10.0, "width": W, "height": H, "frame_count": int(duration * 10),
            "duration_seconds": duration, "sample_fps": fps, "confidence": 0.3, "model": "synthetic",
            "device": "cpu", "frames_sampled": len(frames), "frames_inferred": len(frames),
            "frames_skipped_empty": 0, "tracker_ids_seen": len(objs), "elapsed_seconds": 0}
    return {"meta": meta, "frames": frames}


def evidence_for(data):
    tr = build_tracks(data["frames"])
    P = SignalParams()
    ev = [from_candidate(c) for c in find_candidates(data)]
    ev += find_falls(tr, data["meta"], P) + find_person_vehicle(tr, data["frames"], data["meta"], P)
    ev += find_overturns(tr, data["meta"], P) + find_abnormal_stops(tr, data["meta"], P)
    return ev


def families(ev):
    return sorted({e["family"] for e in ev})


# ---- reusable motion pieces (centre x,y and box w,h as functions of time) ----

def moto_upright(x0, y0, vx, fall_at=None, fall_pos=None):
    """Motorcycle+rider box, moving; if fall_at: collapses to a wide, low box and stops."""
    def f(t):
        if fall_at is None or t < fall_at:
            return (x0 + vx * t, y0, 60, 90)
        fx = x0 + vx * fall_at + 20 if fall_pos is None else fall_pos
        return (fx, y0 + 15, 110, 50)
    return f


def person_walk(x0, y0, vx, lie_at=None, lie_aspect_wh=(90, 32)):
    def f(t):
        if lie_at is not None and t >= lie_at:
            return (x0 + vx * lie_at, y0 + 30, *lie_aspect_wh)
        return (x0 + vx * t, y0, 30, 80)
    return f


def car(x0, y0, vx, stop_at=None):
    def f(t):
        tt = t if stop_at is None else min(t, stop_at)
        return (x0 + vx * tt, y0, 130, 70)
    return f


# ---------------- evidence math ----------------

def test_decide_single_family_is_only_possible_and_capped():
    lvl, conf = decide({"fall": 0.95}, None, 0.7)
    assert lvl == "possible" and conf <= 0.6


def test_decide_two_different_families_is_likely_without_classifier():
    assert decide({"fall": 0.7, "collision": 0.8}, None, 0.7)[0] == "likely"


def test_decide_primary_plus_agreeing_classifier_is_likely_but_classifier_alone_is_not_an_event():
    assert decide({"collision": 0.7}, 0.9, 0.7)[0] == "likely"
    assert decide({"collision": 0.7}, 0.5, 0.7)[0] == "possible"


def test_supporting_evidence_never_changes_the_level():
    base = decide({"fall": 0.7}, None, 0.7, supporting=0)
    more = decide({"fall": 0.7}, None, 0.7, supporting=3)
    assert base[0] == more[0] == "possible" and more[1] <= 0.6


def test_cluster_drops_groups_without_a_primary_signal():
    stop = {"family": "abnormal_stop", "t": 3.0, "track_ids": [1], "strength": 0.5, "involved": []}
    assert cluster([stop]) == []
    fall = {"family": "fall", "t": 4.0, "track_ids": [1], "strength": 0.7, "involved": []}
    assert len(cluster([stop, fall])) == 1


# ---------------- falls ----------------

def test_motorcycle_fall_without_any_vehicle_contact_is_detected():
    data = make({1: ("motorcycle", moto_upright(100, 400, 120, fall_at=5.0)),
                 2: ("car", car(0, 150, 150))})
    ev = evidence_for(data)
    falls = [e for e in ev if e["family"] == "fall"]
    assert falls and falls[0]["kind"] == "motorcycle_fall" and 4.8 <= falls[0]["t"] <= 6.0
    assert falls[0]["strength"] >= 0.55
    assert not [e for e in ev if e["family"] == "collision"]


def test_fall_with_new_track_id_after_the_fall_is_still_detected():
    """Trackers often give the fallen bike a NEW id: the moving track that ends next to it counts."""
    moving = lambda t: moto_upright(100, 400, 120)(t) if t < 5.0 else None
    lying = lambda t: (100 + 120 * 5.0 + 20, 415, 110, 50) if t >= 5.2 else None
    ev = [e for e in evidence_for(make({1: ("motorcycle", moving), 7: ("motorcycle", lying)})) if e["family"] == "fall"]
    assert ev and ev[0]["signals"]["handover"] is True


def test_rider_separation_is_reported_when_the_person_ends_up_lying():
    data = make({1: ("motorcycle", moto_upright(100, 400, 120, fall_at=5.0)),
                 2: ("person", lambda t: (100 + 120 * t, 400, 40, 70) if t < 5.0 else (100 + 120 * 5.0 + 90, 440, 85, 30))})
    kinds = {e["kind"] for e in evidence_for(data) if e["family"] == "fall"}
    assert "rider_separation" in kinds and "motorcycle_fall" in kinds


def test_pedestrian_fall_detected_as_possible_only():
    data = make({1: ("person", person_walk(300, 400, 25, lie_at=5.0))})
    ev = evidence_for(data)
    assert [e["kind"] for e in ev if e["family"] == "fall"] == ["pedestrian_fall"]
    groups = cluster(ev)
    assert len(groups) == 1
    from cctv.evidence import build_events
    e = build_events(groups, 14.0, 10.0)[0]
    assert decide(e["families"], None, 0.7)[0] == "possible"


def test_crouching_person_is_not_a_fall():
    crouch = lambda t: (300 + 25 * min(t, 5), 400, 40, 38) if t > 5 else (300 + 25 * t, 400, 30, 80)  # aspect ~0.95
    assert [e for e in evidence_for(make({1: ("person", crouch)})) if e["family"] == "fall"] == []


def test_person_lying_who_was_never_moving_is_not_a_fall():
    lies = lambda t: (400, 400, 90, 32)
    assert evidence_for(make({1: ("person", lies)})) == []


def test_normal_motorcycles_and_riders_are_not_flagged():
    objs = {1: ("motorcycle", moto_upright(0, 300, 140)), 2: ("person", lambda t: (140 * t, 285, 34, 70)),
            3: ("motorcycle", moto_upright(0, 500, 100)), 4: ("person", lambda t: (100 * t, 485, 34, 70)),
            5: ("car", car(0, 150, 160))}
    data = make(objs)
    assert [e for e in evidence_for(data) if e["family"] != "abnormal_stop"] == []
    assert rider_person_ids(build_events_tracks(data)) == {2, 4}


def build_events_tracks(data):
    return build_tracks(data["frames"])


def test_car_hits_motorcycle_gives_two_families_and_is_likely_without_classifier():
    """Collision signal + fall signal agree: 'likely' needs no classifier."""
    # car and motorcycle meet head-on at ~3 s and both stop dead; the rider and bike go down at 3.4 s
    car_f = lambda t: (200 + 150 * min(t, 3.0), 400, 130, 70)
    moto = lambda t: (1100 - 120 * min(t, 3.0), 400, 60, 90) if t < 3.4 else (745, 440, 110, 50)
    data = make({1: ("car", car_f), 2: ("motorcycle", moto)})
    ev = evidence_for(data)
    assert "collision" in families(ev) and "fall" in families(ev), families(ev)
    from cctv.evidence import build_events
    e = build_events(cluster(ev), 14.0, 10.0)
    assert len(e) == 1 and decide(e[0]["families"], None, 0.7)[0] == "likely"


# ---------------- person hit by a vehicle ----------------

def test_pedestrian_hit_by_moving_car_is_detected():
    car_f = car(100, 400, 200, stop_at=4.6)               # braking hard on contact
    person = lambda t: (1000, 400, 30, 80) if t < 4.5 else (1000, 430, 90, 32)   # was walking slowly, now down
    p_moving = lambda t: (1050 - 8 * t, 400, 30, 80) if t < 4.5 else (1014, 432, 90, 32)
    ev = evidence_for(make({1: ("car", car_f), 2: ("person", p_moving)}))
    hits = [e for e in ev if e["family"] == "person_vehicle"]
    assert hits and hits[0]["kind"] == "person_hit" and 3.5 <= hits[0]["t"] <= 5.2


def test_pedestrian_walking_past_a_moving_car_without_effect_is_not_flagged():
    car_f = car(100, 400, 180)                            # keeps going
    person = lambda t: (700, 330 + 20 * t, 30, 80)        # walks across, boxes touch for a moment
    assert [e for e in evidence_for(make({1: ("car", car_f), 2: ("person", person)}))
            if e["family"] == "person_vehicle"] == []


def test_person_stopping_next_to_a_stationary_car_is_not_flagged():
    taxi = lambda t: (600, 400, 130, 70)
    person = lambda t: (500 + 40 * min(t, 3.0), 400, 30, 80)
    assert [e for e in evidence_for(make({1: ("car", taxi), 2: ("person", person)}))
            if e["family"] == "person_vehicle"] == []


# ---------------- overturn (experimental) ----------------

def test_overturn_is_experimental_and_capped_to_possible():
    def flip(t):
        if t < 5.0:
            return (100 + 160 * t, 400, 130, 70)          # aspect 0.54
        return (100 + 160 * 5.0, 400, 60, 120)            # box turns tall (rolled), stays still
    ev = [e for e in evidence_for(make({1: ("car", flip)})) if e["family"] == "overturn"]
    assert ev and ev[0]["strength"] <= 0.55 and "experimental" in ev[0]["kind"]
    from cctv.evidence import build_events
    e = build_events(cluster(ev), 14.0, 10.0)[0]
    assert decide(e["families"], None, 0.7)[0] == "possible"


def test_car_that_simply_drives_on_with_changing_heading_is_not_an_overturn():
    def turn(t):
        a = min(1.0, max(0.0, (t - 3) / 3))               # gradual change over 3 s, keeps moving
        return (100 + 150 * t, 400, 130 - 70 * a, 70 + 50 * a)
    assert [e for e in evidence_for(make({1: ("car", turn)})) if e["family"] == "overturn"] == []


# ---------------- abnormal stop: supporting only ----------------

def stop_scene(queue=False):
    objs = {1: ("car", car(100, 400, 150, stop_at=4.0))}
    for k, y in enumerate((300, 330, 470)):
        objs[10 + k] = ("car", car(0 - 200 * k, y, 200))   # flow continues past the stopped car
    if queue:
        objs[20] = ("car", lambda t: (700 + 150, 400, 130, 70))  # a stopped car right ahead (~1.6 body lengths)
    return make(objs, duration=14.0)


def test_abrupt_stop_in_flowing_traffic_is_supporting_evidence_not_an_event():
    ev = evidence_for(stop_scene())
    assert any(e["family"] == "abnormal_stop" for e in ev)
    assert cluster(ev) == []                              # never an event on its own


def test_stop_behind_a_stopped_vehicle_is_a_queue_not_an_abnormal_stop():
    assert not [e for e in evidence_for(stop_scene(queue=True)) if e["family"] == "abnormal_stop"]


def test_everyone_stopping_at_a_red_light_is_not_abnormal():
    objs = {i: ("car", car(100 + 220 * i, 300 + 60 * (i % 3), 150, stop_at=4.0)) for i in range(5)}
    assert [e for e in evidence_for(make(objs)) if e["family"] == "abnormal_stop"] == []


# ---------------- pipeline: end to end with fake models ----------------

def hd_record(client, tmp_path):
    rec = stored(client, tmp_path, seconds=14, fps=10)
    return rec


class Scripted:
    """ScriptedTracker variant for (cx, cy, w, h) motion functions in 1280x720 coordinates."""
    confidence, model_name, device = 0.3, "scripted", "cpu"

    def __init__(self, objs):
        self.objs, self.calls = objs, 0

    def track(self, frame):
        from cctv.detector import TrackedBox
        t = self.calls / FPS
        self.calls += 1
        out = []
        for oid, (label, fn) in self.objs.items():
            v = fn(t)
            if v:
                cx, cy, w, h = v
                out.append(TrackedBox(oid, label, 0.9, int(cx - w / 2), int(cy - h / 2), int(cx + w / 2), int(cy + h / 2)))
        return out


def analyse(client, rec, objs, clf, tmp_path, **kw):
    return run_accident_analysis(
        rec, client.application.config["UPLOAD_DIR"], tmp_path / "tracks", lambda: Scripted(objs),
        (lambda: clf) if clf else None, sample_fps=FPS, track_conf=0.3, collision_params=CollisionParams(),
        classifier_threshold=0.7, **kw)


def test_pipeline_motorcycle_fall_is_possible_with_weak_classifier_and_likely_with_strong(client, tmp_path):
    objs = {1: ("motorcycle", moto_upright(100, 400, 120, fall_at=5.0)), 2: ("car", car(0, 150, 150))}
    rec = hd_record(client, tmp_path)
    low = analyse(client, rec, objs, FakeClassifier(0.1), tmp_path)
    assert low["status"] == "completed" and len(low["events"]) == 1
    e = low["events"][0]
    assert e["level"] == "possible" and e["families"] == ["fall"] and e["kind"].endswith("fall")
    assert e["confidence"] <= 0.6 and low["accident_detected"] is False
    # evidence is itemised so a missed scenario can be traced to the signal that missed it
    assert any(x["family"] == "fall" for x in e["evidence"])
    high = analyse(client, rec, objs, FakeClassifier(0.95), tmp_path)
    assert high["events"][0]["level"] == "likely"


def test_pipeline_classifier_alone_never_creates_an_event(client, tmp_path):
    objs = {1: ("car", car(0, 300, 150)), 2: ("person", person_walk(300, 500, 20))}
    s = analyse(client, hd_record(client, tmp_path), objs, FakeClassifier(0.99), tmp_path)
    assert s["events"] == [] and s["accident_detected"] is False


def test_pipeline_normal_crowded_traffic_with_people_and_riders_has_no_events(client, tmp_path):
    objs = {}
    for i in range(6):
        objs[i] = ("car", car(-150 * i, 120 + 80 * (i % 4), 140 + 10 * i))
    for i in range(4):
        objs[20 + i] = ("motorcycle", moto_upright(-100 * i, 560, 110 + 10 * i))
        objs[30 + i] = ("person", (lambda i: lambda t: (-100 * i + (110 + 10 * i) * t, 545, 34, 70))(i))
    for i in range(5):
        objs[40 + i] = ("person", person_walk(200 + 150 * i, 650, 10))
    s = analyse(client, hd_record(client, tmp_path), objs, FakeClassifier(0.95), tmp_path)
    assert s["status"] == "completed" and s["events"] == []


def test_pipeline_old_tracks_file_format_is_retracked(client, tmp_path):
    from cctv import tracking
    rec = hd_record(client, tmp_path)
    objs = {1: ("car", car(0, 300, 150))}
    analyse(client, rec, objs, None, tmp_path)
    p = tmp_path / "tracks" / f"{rec['id']}.tracks.json"
    d = json.loads(p.read_text())
    d["meta"]["format"] = 1                                   # a Phase-4-v1 file without people
    p.write_text(json.dumps(d))
    assert tracking.load_tracks(p) is None
    s = analyse(client, rec, objs, None, tmp_path)
    assert s["tracks_reused"] is False


# ---------------- pose refinement (FAKE pose model) ----------------

class FakePose:
    name = "fake-pose"

    def __init__(self, angle):
        self.angle = angle

    def torso_angle(self, crop):
        return self.angle


def test_pose_verdict_thresholds():
    assert pose.verdict([80, 85, 70])["verdict"] == "lying"
    assert pose.verdict([5, 10, 12])["verdict"] == "upright"
    assert pose.verdict([40])["verdict"] == "unclear"
    assert pose.verdict([None, None])["verdict"] == "no_keypoints"


def fall_objs():
    return {1: ("person", person_walk(300, 400, 25, lie_at=5.0))}


def test_pose_lying_strengthens_and_upright_removes_a_weak_person_fall(client, tmp_path):
    rec = hd_record(client, tmp_path)
    base = analyse(client, rec, fall_objs(), None, tmp_path)
    lying = analyse(client, rec, fall_objs(), None, tmp_path, pose_factory=lambda: FakePose(80))
    up = analyse(client, rec, fall_objs(), None, tmp_path, pose_factory=lambda: FakePose(8))
    assert len(base["events"]) == 1 and len(lying["events"]) == 1
    assert lying["events"][0]["rule_score"] > base["events"][0]["rule_score"]
    assert lying["pose"]["checked"] >= 1 and lying["pose"]["name"] == "fake-pose"
    assert up["events"] == []                                 # pose says upright: the box-shape cue is vetoed


def test_pose_failure_is_recorded_not_fatal(client, tmp_path):
    def broken():
        raise pose.PoseError("no weights")
    s = analyse(client, hd_record(client, tmp_path), fall_objs(), None, tmp_path, pose_factory=broken)
    assert s["status"] == "completed" and s["pose"]["error"] == "no weights" and len(s["events"]) == 1


# ---------------- REAL models ----------------

def _weights():
    return (config.MODELS_DIR / config.YOLO_MODEL).is_file()


real = pytest.mark.skipif(not _weights(), reason="YOLO weights not downloaded")


@real
def test_REAL_yolo_tracks_people_and_vehicles_in_a_real_photo(tmp_path):
    import ultralytics
    from pathlib import Path
    from cctv import tracking
    from cctv.detector import VehicleDetector
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    path = tmp_path / "bus.avi"
    wr = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 5, (img.shape[1], img.shape[0]))
    for _ in range(15):
        wr.write(img)
    wr.release()
    det = VehicleDetector(config.YOLO_MODEL, config.MODELS_DIR, "cpu", 0.3, 640)
    out = tracking.track_video(path, det, 5.0)
    labels = {b[1] for fr in out["frames"] for b in fr["b"]}
    assert "person" in labels and "bus" in labels, labels
    # a static real scene, people standing by a bus: nothing to report
    data = out
    tr = build_tracks(data["frames"])
    ev = [e for e in find_falls(tr, data["meta"]) + find_person_vehicle(tr, data["frames"], data["meta"])
          + find_overturns(tr, data["meta"])]
    assert ev == []


@real
def test_REAL_pose_model_sees_upright_and_lying_people():
    import ultralytics
    from pathlib import Path
    if not (config.MODELS_DIR / config.POSE_MODEL).is_file():
        pytest.skip("pose weights not downloaded yet")
    img = cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))
    chk = pose.PoseChecker(config.POSE_MODEL, config.MODELS_DIR, "cpu")
    up = chk.torso_angle(img)
    lying = chk.torso_angle(cv2.rotate(img, cv2.ROTATE_90_CLOCKWISE))
    assert up is not None and up < 25
    assert lying is not None and lying > 55
