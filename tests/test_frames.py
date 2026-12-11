import json
import re

import cv2
import pytest

import cctv.frames as frames_mod
from cctv.frames import ProcessingError, extract_frames, timestamp_label

from conftest import make_video


def post_upload(client, path):
    with open(path, "rb") as f:
        r = client.post("/upload", data={"video": (f, path.name)},
                        content_type="multipart/form-data")
    return re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1)


def process(client, video_id, interval=None):
    data = {} if interval is None else {"interval": str(interval)}
    return client.post(f"/videos/{video_id}/process", data=data, follow_redirects=True)


# ---------- extraction core ----------

def test_timestamp_label():
    assert timestamp_label(5) == "00_00_05"
    assert timestamp_label(3725) == "01_02_05"
    assert timestamp_label(2.5, with_millis=True) == "00_00_02_500"


def test_every_5_seconds_names_and_counts(tmp_path):
    # 23 s at 30 fps = 690 frames -> frames at 5, 10, 15, 20 s
    v = make_video(tmp_path / "a.mp4", frames=690, fps=30, size=(160, 120))
    out = tmp_path / "out"
    result = extract_frames(v, out, 5)
    assert [f.filename for f in result] == [
        "00_00_05.jpg", "00_00_10.jpg", "00_00_15.jpg", "00_00_20.jpg"]
    assert [f.timestamp_seconds for f in result] == [5, 10, 15, 20]
    assert [f.frame_index for f in result] == [150, 300, 450, 600]
    assert sorted(p.name for p in out.iterdir()) == [f.filename for f in result]


def test_original_resolution_is_preserved(tmp_path):
    v = make_video(tmp_path / "a.avi", fourcc="MJPG", frames=120, fps=10, size=(320, 240))
    out = tmp_path / "out"
    extract_frames(v, out, 5)
    img = cv2.imread(str(out / "00_00_05.jpg"))
    assert img.shape[:2] == (240, 320)


def test_extracted_frame_is_the_right_frame(tmp_path):
    # make_video paints frame i with brightness (i*8) % 255, so content proves the index.
    v = make_video(tmp_path / "a.avi", fourcc="MJPG", frames=40, fps=10, size=(64, 48))
    out = tmp_path / "out"
    extract_frames(v, out, 1)
    for sec in (1, 2, 3):
        img = cv2.imread(str(out / f"00_00_0{sec}.jpg"), cv2.IMREAD_GRAYSCALE)
        expected = (sec * 10 * 8) % 255
        assert abs(int(img.mean()) - expected) <= 6, (sec, img.mean(), expected)


def test_video_shorter_than_interval_extracts_nothing(tmp_path):
    v = make_video(tmp_path / "s.mp4", frames=20, fps=10, size=(64, 48))
    assert extract_frames(v, tmp_path / "out", 5) == []


def test_fractional_interval_uses_millisecond_names(tmp_path):
    v = make_video(tmp_path / "a.avi", fourcc="MJPG", frames=60, fps=10, size=(64, 48))
    names = [f.filename for f in extract_frames(v, tmp_path / "out", 2.5)]
    assert names == ["00_00_02_500.jpg", "00_00_05_000.jpg"]


def test_invalid_interval_rejected(tmp_path, mp4):
    with pytest.raises(ValueError):
        extract_frames(mp4, tmp_path / "out", 0)


def test_unopenable_file_raises(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"not a video")
    with pytest.raises(ProcessingError):
        extract_frames(bad, tmp_path / "out", 5)


def test_capture_released_on_success_and_on_error(tmp_path, monkeypatch):
    v = make_video(tmp_path / "a.avi", fourcc="MJPG", frames=120, fps=10, size=(64, 48))
    created = []
    real = cv2.VideoCapture

    class Spy:
        def __init__(self, *a):
            self.cap = real(*a)
            self.released = False
            created.append(self)

        def __getattr__(self, name):
            return getattr(self.cap, name)

        def release(self):
            self.released = True
            self.cap.release()

    monkeypatch.setattr(frames_mod.cv2, "VideoCapture", Spy)
    extract_frames(v, tmp_path / "o1", 5)
    assert created[-1].released

    monkeypatch.setattr(frames_mod.cv2, "imencode", lambda *a, **k: (False, None))
    with pytest.raises(ProcessingError):
        extract_frames(v, tmp_path / "o2", 5)
    assert created[-1].released


def test_long_one_hour_video(tmp_path):
    """1 hour of footage (3600 frames at 1 fps) -> frames at 5 s, 10 s, ... 3595 s."""
    v = make_video(tmp_path / "long.avi", fourcc="MJPG", frames=3600, fps=1, size=(64, 48))
    result = extract_frames(v, tmp_path / "out", 5)
    assert len(result) == 719
    assert result[0].filename == "00_00_05.jpg"
    assert result[-1].filename == "00_59_55.jpg"


# ---------- Flask integration ----------

def test_process_mp4_via_app_shows_summary(client, tmp_path, frames_dir):
    v = make_video(tmp_path / "road.mp4", frames=690, fps=30, size=(160, 120))
    vid = post_upload(client, v)
    page = process(client, vid).data.decode()
    assert "COMPLETED" in page and "road.mp4" in page
    assert "Extracted 4 frames" in page
    assert "160 x 120" in page and "690" in page
    assert sorted(p.name for p in (frames_dir / vid).iterdir()) == [
        "00_00_05.jpg", "00_00_10.jpg", "00_00_15.jpg", "00_00_20.jpg"]


def test_process_avi_via_app(client, avi, frames_dir):
    vid = post_upload(client, avi)  # 30 frames at 10 fps = 3 s
    page = process(client, vid, interval=1).data.decode()
    assert "COMPLETED" in page
    assert sorted(p.name for p in (frames_dir / vid).iterdir()) == ["00_00_01.jpg", "00_00_02.jpg"]


def test_summary_persists_and_frames_are_served(client, tmp_path):
    vid = post_upload(client, make_video(tmp_path / "r.mp4", frames=300, fps=30, size=(64, 48)))
    process(client, vid)
    again = client.get(f"/videos/{vid}").data.decode()
    assert "COMPLETED" in again
    img = client.get(f"/frames/{vid}/00_00_05.jpg")
    assert img.status_code == 200 and img.mimetype == "image/jpeg"


def test_reprocess_replaces_old_frames(client, tmp_path, frames_dir):
    vid = post_upload(client, make_video(tmp_path / "r.avi", fourcc="MJPG",
                                         frames=100, fps=10, size=(64, 48)))
    process(client, vid, interval=5)
    process(client, vid, interval=2)
    names = sorted(p.name for p in (frames_dir / vid).iterdir())
    assert names == [f"00_00_0{s}.jpg" for s in (2, 4, 6, 8)]


def test_corrupted_video_reports_failure_and_leaves_no_frames(client, tmp_path, upload_dir, frames_dir):
    vid = post_upload(client, make_video(tmp_path / "ok.mp4", frames=300, fps=30, size=(64, 48)))
    # Corrupt the stored file after it passed upload validation.
    stored = next(upload_dir.glob(f"{vid}.mp4"))
    stored.write_bytes(stored.read_bytes()[:20])
    page = process(client, vid).data.decode()
    assert "Processing failed" in page and "FAILED" in page
    assert not (frames_dir / vid).exists()
    saved = json.loads((upload_dir / f"{vid}.processing.json").read_text())
    assert saved["status"] == "failed" and saved["error"]


def test_bad_interval_is_rejected(client, mp4):
    vid = post_upload(client, mp4)
    assert "between 0 and 3600" in process(client, vid, interval=-3).data.decode()
    assert "between 0 and 3600" in process(client, vid, interval="abc").data.decode()


def test_process_unknown_video_404(client):
    assert client.post("/videos/" + "0" * 32 + "/process").status_code == 404


def test_frame_route_blocks_traversal_and_bad_names(client):
    vid = "0" * 32
    assert client.get(f"/frames/{vid}/..%2F..%2Fapp.py").status_code == 404
    assert client.get(f"/frames/{vid}/evil.jpg").status_code == 404
    assert client.get("/frames/not-an-id/00_00_05.jpg").status_code == 404


def test_processing_does_not_pollute_video_listing(client, mp4):
    vid = post_upload(client, mp4)
    process(client, vid, interval=1)
    assert client.get("/advanced").data.count(b"clip.mp4") == 1
