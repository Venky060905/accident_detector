"""Phase 3 tests: logic with a scripted fake detector, plus real-model tests on real images."""

import hashlib
import re
from pathlib import Path

import cv2
import numpy as np
import pytest

import cctv.detection as detection_mod
from cctv import config
from cctv.detection import run_detection
from cctv.detector import (Detection, DetectionError, VehicleDetector, annotate,
                           get_detector, resolve_device)

from conftest import make_video


class FakeDetector:
    model_name = "fake-model.pt"
    confidence = 0.4
    device = "cpu"

    def __init__(self, per_call=None, fail_on_call=None):
        self.per_call = per_call or []
        self.fail_on_call = fail_on_call
        self.calls = 0

    def detect(self, image):
        self.calls += 1
        if self.fail_on_call == self.calls:
            raise DetectionError("Inference failed: boom")
        return self.per_call[self.calls - 1] if self.calls <= len(self.per_call) else []


def det(label, conf=0.9, box=(10, 10, 60, 50)):
    ids = {"car": 2, "motorcycle": 3, "bus": 5, "truck": 7}
    return Detection(label, ids[label], conf, *box)


def upload(client, path):
    with open(path, "rb") as f:
        r = client.post("/upload", data={"video": (f, path.name)},
                        content_type="multipart/form-data")
    return re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)


def digests(folder):
    return {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(folder.iterdir())}


@pytest.fixture()
def app_with(upload_dir, frames_dir, tmp_path):
    from app import create_app

    def make(detector):
        app = create_app(upload_dir, frames_dir, tmp_path / "annotated", lambda: detector)
        app.config["TESTING"] = True
        return app.test_client()

    return make


# ---------- annotation ----------

def test_annotate_keeps_resolution_and_does_not_touch_input():
    img = np.full((240, 320, 3), 100, np.uint8)
    before = img.copy()
    out = annotate(img, [det("car", 0.91, (50, 60, 150, 140))])
    assert out.shape == img.shape
    assert np.array_equal(img, before)  # original untouched
    assert not np.array_equal(out, img)


def test_annotate_draws_box_edges_at_the_right_place():
    img = np.zeros((200, 300, 3), np.uint8)
    out = annotate(img, [det("truck", 0.8, (100, 80, 200, 160))])
    assert out[120, 100].any() and out[120, 200].any()      # left / right edges
    assert out[160, 150].any()                              # bottom edge
    assert not out[120, 150].any()                          # interior left alone
    assert not out[20, 20].any()                            # outside left alone


def test_annotate_no_detections_returns_identical_copy():
    img = np.random.default_rng(0).integers(0, 255, (90, 120, 3), dtype=np.uint8)
    out = annotate(img, [])
    assert np.array_equal(out, img) and out is not img


def test_annotate_handles_box_at_frame_edge():
    img = np.zeros((100, 100, 3), np.uint8)
    out = annotate(img, [det("bus", 0.5, (0, 0, 99, 99))])
    assert out.shape == img.shape and out.any()


# ---------- device / config handling ----------

def test_device_cpu_and_auto_without_cuda(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    assert resolve_device("cpu") == "cpu"
    assert resolve_device("auto") == "cpu"
    with pytest.raises(DetectionError, match="CUDA is not available"):
        resolve_device("cuda")
    with pytest.raises(DetectionError, match="Unknown device"):
        resolve_device("tpu")


def test_device_auto_prefers_cuda_when_available(monkeypatch):
    import torch
    monkeypatch.setattr(torch.cuda, "is_available", lambda: True)
    assert resolve_device("auto") == "cuda:0"
    assert resolve_device("cpu") == "cpu"


@pytest.mark.parametrize("bad", [0, 1, -0.2, 1.5])
def test_invalid_confidence_rejected(bad, tmp_path):
    with pytest.raises(DetectionError, match="between 0 and 1"):
        VehicleDetector("yolo11n.pt", tmp_path, "cpu", bad)


def test_missing_weights_report_clean_error(tmp_path):
    with pytest.raises(DetectionError, match="Could not load YOLO model"):
        VehicleDetector("does-not-exist-model.pt", tmp_path, "cpu", 0.4)


def test_default_threshold_is_040():
    assert config.YOLO_CONFIDENCE == 0.40


# ---------- pipeline with a fake detector ----------

def prepare(client, tmp_path, frames=690, fps=30):
    return upload(client, make_video(tmp_path / "road.mp4", frames=frames, fps=fps, size=(160, 120)))


def test_counts_per_class_and_frames(app_with, tmp_path):
    fake = FakeDetector([
        [det("car"), det("car"), det("motorcycle")],
        [det("bus"), det("truck"), det("car")],
        [],
        [det("truck")],
    ])
    client = app_with(fake)
    vid = prepare(client, tmp_path)
    page = client.post(f"/videos/{vid}/detect", follow_redirects=True).data.decode()
    assert "Analysed 4 frames: 7 vehicle detections." in page
    assert "not unique vehicles" in page
    s = detection_mod.load_detection(client.application.config["UPLOAD_DIR"], vid)
    assert s["status"] == "completed" and s["frames_analyzed"] == 4
    assert s["total_detections"] == 7
    assert s["by_class"] == {"car": 3, "motorcycle": 1, "bus": 1, "truck": 2}
    assert s["model_name"] == "fake-model.pt" and s["confidence_threshold"] == 0.4
    assert [f["vehicle_count"] for f in s["frames"]] == [3, 3, 0, 1]
    assert s["frames"][0]["detections"][0]["box"] == [10, 10, 60, 50]


def test_annotated_frames_saved_and_originals_unchanged(app_with, tmp_path, frames_dir):
    client = app_with(FakeDetector([[det("car")]] * 4))
    vid = prepare(client, tmp_path)
    client.post(f"/videos/{vid}/process")                    # Phase 2 first
    before = digests(frames_dir / vid)
    client.post(f"/videos/{vid}/detect")
    assert digests(frames_dir / vid) == before               # originals byte-identical
    annotated = tmp_path / "annotated" / vid
    assert sorted(p.name for p in annotated.iterdir()) == sorted(before)
    for name in before:
        a = cv2.imread(str(annotated / name))
        o = cv2.imread(str(frames_dir / vid / name))
        assert a.shape == o.shape == (120, 160, 3)
        assert not np.array_equal(a, o)                      # box was drawn


def test_existing_frames_are_reused_not_re_extracted(app_with, tmp_path, monkeypatch):
    client = app_with(FakeDetector())
    vid = prepare(client, tmp_path)
    client.post(f"/videos/{vid}/process")

    def boom(*a, **k):
        raise AssertionError("frames were extracted twice")

    monkeypatch.setattr(detection_mod.frames_mod, "process_video", boom)
    client.post(f"/videos/{vid}/detect")
    s = detection_mod.load_detection(client.application.config["UPLOAD_DIR"], vid)
    assert s["status"] == "completed" and s["frames_reused"] is True


def test_detect_extracts_frames_when_missing(app_with, tmp_path, frames_dir):
    client = app_with(FakeDetector())
    vid = prepare(client, tmp_path)
    client.post(f"/videos/{vid}/detect")
    assert len(list((frames_dir / vid).glob("*.jpg"))) == 4


def test_no_vehicles_is_a_valid_completed_result(app_with, tmp_path):
    client = app_with(FakeDetector())
    vid = prepare(client, tmp_path)
    page = client.post(f"/videos/{vid}/detect", follow_redirects=True).data.decode()
    assert "0 vehicle detections" in page
    s = detection_mod.load_detection(client.application.config["UPLOAD_DIR"], vid)
    assert s["total_detections"] == 0 and len(list((tmp_path / "annotated" / vid).iterdir())) == 4


def test_model_load_failure_is_reported_cleanly(upload_dir, frames_dir, tmp_path):
    from app import create_app

    def broken():
        raise DetectionError("Could not load YOLO model 'x.pt': offline")

    client = create_app(upload_dir, frames_dir, tmp_path / "annotated", broken).test_client()
    vid = prepare(client, tmp_path)
    page = client.post(f"/videos/{vid}/detect", follow_redirects=True).data.decode()
    assert "Vehicle detection failed" in page and "offline" in page
    assert not (tmp_path / "annotated" / vid).exists()


def test_inference_error_midway_fails_and_cleans_up(app_with, tmp_path):
    client = app_with(FakeDetector(fail_on_call=3))
    vid = prepare(client, tmp_path)
    page = client.post(f"/videos/{vid}/detect", follow_redirects=True).data.decode()
    assert "Vehicle detection failed" in page and "boom" in page
    assert not (tmp_path / "annotated" / vid).exists()


def test_rerun_replaces_previous_annotations(app_with, tmp_path):
    client = app_with(FakeDetector([[det("car")]] * 8))
    vid = prepare(client, tmp_path)
    client.post(f"/videos/{vid}/detect")
    client.post(f"/videos/{vid}/detect")
    assert len(list((tmp_path / "annotated" / vid).iterdir())) == 4


def test_annotated_route_security_and_404(app_with, tmp_path):
    client = app_with(FakeDetector([[det("car")]] * 4))
    vid = prepare(client, tmp_path)
    client.post(f"/videos/{vid}/detect")
    ok = client.get(f"/annotated/{vid}/00_00_05.jpg")
    assert ok.status_code == 200 and ok.mimetype == "image/jpeg"
    assert client.get(f"/annotated/{vid}/..%2F..%2Fapp.py").status_code == 404
    assert client.get(f"/annotated/{vid}/evil.jpg").status_code == 404
    assert client.post("/videos/" + "0" * 32 + "/detect").status_code == 404


def test_detect_does_not_break_phase_1_and_2_pages(app_with, tmp_path):
    client = app_with(FakeDetector())
    vid = prepare(client, tmp_path)
    page = client.get(f"/videos/{vid}").data.decode()
    assert "Vehicle detection" in page and "Frame extraction" in page
    assert "No videos uploaded yet" not in client.get("/advanced").data.decode()


# ---------- REAL model, real image (CPU) ----------

BUS_BOX = (22, 231, 805, 756)  # reference bus box for ultralytics' bundled bus.jpg


@pytest.fixture(scope="module")
def real_detector():
    pytest.importorskip("ultralytics")
    try:
        return get_detector(config.YOLO_MODEL, config.MODELS_DIR, "cpu", 0.40, 640)
    except DetectionError as exc:
        pytest.skip(f"real model unavailable: {exc}")


@pytest.fixture(scope="module")
def bus_image():
    import ultralytics
    return cv2.imread(str(Path(ultralytics.__file__).parent / "assets" / "bus.jpg"))


def test_real_model_runs_on_cpu(real_detector):
    assert real_detector.device == "cpu"


def test_real_bus_class_confidence_and_box(real_detector, bus_image):
    found = real_detector.detect(bus_image)
    buses = [d for d in found if d.label == "bus"]
    assert len(buses) == 1 and buses[0].class_id == 5
    b = buses[0]
    assert b.confidence >= 0.8
    assert all(abs(a - e) <= 30 for a, e in zip((b.x1, b.y1, b.x2, b.y2), BUS_BOX)), b
    assert all(d.label in {"car", "motorcycle", "bus", "truck"} for d in found)  # persons ignored


def test_real_high_threshold_filters_detection(bus_image):
    pytest.importorskip("ultralytics")
    strict = get_detector(config.YOLO_MODEL, config.MODELS_DIR, "cpu", 0.99, 640)
    assert strict.detect(bus_image) == []


def test_real_image_without_vehicles_gives_nothing(real_detector):
    blank = np.full((480, 640, 3), 127, np.uint8)
    assert real_detector.detect(blank) == []


def test_real_annotation_label_is_rendered(real_detector, bus_image):
    d = real_detector.detect(bus_image)
    out = annotate(bus_image, d)
    assert out.shape == bus_image.shape
    # label band sits just above the box top-left corner and is filled with the class colour
    x1, y1 = d[0].x1, d[0].y1
    band = out[max(0, y1 - 8):y1 - 2, x1 + 1:x1 + 6]
    assert band.size and (band == np.array([255, 120, 0])).all(axis=2).any()


def test_real_end_to_end_through_flask(real_detector, bus_image, upload_dir, frames_dir, tmp_path):
    """Video made of the real bus photo -> upload -> detect -> annotated frames."""
    from app import create_app

    h, w = bus_image.shape[:2]
    path = tmp_path / "bus_scene.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"MJPG"), 2, (w, h))
    for _ in range(24):  # 12 s at 2 fps -> frames at 5 s and 10 s
        writer.write(bus_image)
    writer.release()

    client = create_app(upload_dir, frames_dir, tmp_path / "annotated",
                        lambda: real_detector).test_client()
    vid = upload(client, path)
    client.post(f"/videos/{vid}/process", data={"interval": "5"})
    originals = digests(frames_dir / vid)
    page = client.post(f"/videos/{vid}/detect", follow_redirects=True).data.decode()

    s = detection_mod.load_detection(upload_dir, vid)
    assert s["status"] == "completed" and s["frames_analyzed"] == 2
    assert s["by_class"] == {"car": 0, "motorcycle": 0, "bus": 2, "truck": 0}
    assert s["total_detections"] == 2
    assert [f["filename"] for f in s["frames"]] == ["00_00_05.jpg", "00_00_10.jpg"]
    assert "yolo11n.pt" in page and "0.4" in page
    assert digests(frames_dir / vid) == originals
    out = cv2.imread(str(tmp_path / "annotated" / vid / "00_00_05.jpg"))
    assert out.shape[:2] == (h, w)
