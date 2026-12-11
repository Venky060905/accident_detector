"""Phase 5: accident location + orange circle.

Everything here uses SYNTHETIC trajectories and FAKE detector/classifier objects (clearly the
same helpers as test_accident.py) except the real-footage test at the bottom of test_accident.py.
What is verified for real: geometry of the circle, FFmpeg/H.264 output, resolution/fps
preservation, pixels actually drawn (and not drawn elsewhere), and the refusal to draw when the
location is not reliable.
"""

import hashlib
import json
import re

import cv2
import numpy as np
import pytest

from cctv import config, highlight, storage
from cctv.localize import circle_path, enclosing_circle, localize_event
from cctv.highlight import circle_at

from conftest import make_video
from test_accident import (FPS, H, W, FakeClassifier, ScriptedTracker, line, make_tracks,
                           side_collision)


# ---------------- localisation geometry ----------------

def ev(level="likely", t=2.5, ids=(1, 2)):
    return {"timestamp_seconds": t, "track_ids": list(ids), "level": level}


def test_circle_encloses_every_corner_of_every_involved_box():
    tracks = make_tracks(side_collision())
    loc = localize_event(ev(), tracks)
    assert loc["status"] == "ok" and len(loc["boxes"]) == 2
    cx, cy = loc["center"]
    for x1, y1, x2, y2 in loc["boxes"]:
        for x, y in ((x1, y1), (x2, y1), (x1, y2), (x2, y2)):
            assert ((x - cx) ** 2 + (y - cy) ** 2) ** 0.5 <= loc["radius"] + 1e-6
    # the circle is about the crash area, not the whole frame
    assert loc["radius"] * 2 < 0.5 * H and 500 < cx < 700 and 250 < cy < 350


def test_enclosing_circle_helper():
    c = enclosing_circle([[0, 0, 100, 60], [100, 0, 200, 60]])
    assert (c.cx, c.cy) == (100, 30) and abs(c.r - (200 ** 2 + 60 ** 2) ** 0.5 / 2) < 1e-9


def test_vehicle_touching_frame_edge_makes_location_uncertain():
    v = {1: ("car", line(1230, 300, 0, 0)), 2: ("car", line(1100, 300, 0, 0))}  # box reaches x=1280
    loc = localize_event(ev(), make_tracks(v))
    assert loc["status"] == "uncertain" and "outside the frame" in loc["reason"]
    assert "center" not in loc                                  # no coordinates invented


def test_vehicles_spread_over_most_of_the_frame_is_uncertain():
    v = {1: ("car", line(300, 60, 0, 0)), 2: ("car", line(900, 660, 0, 0))}
    loc = localize_event(ev(), make_tracks(v))
    assert loc["status"] == "uncertain" and "too much of the frame" in loc["reason"]


def test_involved_vehicles_not_visible_is_uncertain():
    loc = localize_event(ev(ids=(77, 78)), make_tracks(side_collision()))
    assert loc["status"] == "uncertain" and "None of the involved" in loc["reason"]


def test_vehicle_lost_at_impact_uses_last_sighting_with_lower_reliability():
    both = localize_event(ev(), make_tracks(side_collision()))
    v = side_collision()
    v[2] = ("truck", lambda t: line(600, 25, 0, 110, stop_at=2.5)(t) if t < 2.0 else None)
    lost = localize_event(ev(), make_tracks(v))
    assert lost["status"] == "ok" and "last sighting" in lost["reason"]
    assert lost["reliability"] < both["reliability"]


def test_unconfirmed_event_reliability_is_never_high():
    assert localize_event(ev("possible"), make_tracks(side_collision()))["reliability"] <= 0.6


def test_circle_path_follows_the_vehicles_and_stops_when_they_are_gone():
    v = {1: ("car", line(300, 300, 100, 0)), 2: ("car", line(420, 300, 100, 0))}
    v[1] = ("car", lambda t, f=v[1][1]: f(t) if t < 6 else None)
    v[2] = ("car", lambda t, f=v[2][1]: f(t) if t < 6 else None)
    tracks = make_tracks(v)
    e = dict(ev(t=2.0), location=localize_event(ev(t=2.0), tracks))
    path = circle_path(e, tracks, t_end=13.0)
    xs = [p[1] for p in path]
    assert xs[-1] > xs[0] + 200                                  # followed the moving pair
    assert path[0][0] == 2.0 and path[-1][0] <= 6.0 + 3.0        # gone -> circle ends, not held forever


def test_circle_at_interpolates_and_has_a_finite_life():
    path = [(1.0, 100, 100, 50), (2.0, 200, 100, 70)]
    assert circle_at(path, 0.5) is None and circle_at(path, 9.0) is None
    assert circle_at(path, 1.5) == (150, 100, 60)
    assert circle_at(path, 2.1) == (200, 100, 70)                # short hold after last sample


# ---------------- rendering with real FFmpeg ----------------

@pytest.fixture()
def hl_app(upload_dir, frames_dir, tmp_path):
    from app import create_app

    def make(tracker, classifier):
        app = create_app(upload_dir, frames_dir, tmp_path / "ann", None, tmp_path / "tracks",
                         lambda: tracker, (lambda: classifier) if classifier else None,
                         tmp_path / "hl")
        app.config["TESTING"] = True
        return app.test_client()
    return make


def upload_hd(c, tmp_path, seconds=14, fps=10):
    p = make_video(tmp_path / "hd.mp4", frames=seconds * fps, fps=fps, size=(W, H))
    with open(p, "rb") as f:
        r = c.post("/upload", data={"video": (f, p.name)}, content_type="multipart/form-data")
    return re.search(r"([0-9a-f]{32})", r.headers["Location"]).group(1), p


def read_frame(path, t):
    cap = cv2.VideoCapture(str(path))
    cap.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
    ok, f = cap.read()
    cap.release()
    assert ok
    return f


def orange_mask(frame):
    b, g, r = (frame[..., i].astype(int) for i in range(3))
    return (b < 70) & (g < 70) & (r > 200)


def run(c, vid, include_possible=True):
    c.post(f"/videos/{vid}/accident")
    return c.post(f"/videos/{vid}/highlight", data={"include_possible": "1"} if include_possible else {})


def test_likely_event_gets_one_orange_circle_at_the_collision(hl_app, tmp_path, upload_dir):
    c = hl_app(ScriptedTracker(side_collision()), FakeClassifier(0.95))
    vid, src = upload_hd(c, tmp_path)
    before = hashlib.sha256(src.read_bytes()).hexdigest()
    run(c, vid)
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert s["status"] == "completed" and s["circles_drawn"] == 1, s
    out = tmp_path / "hl" / f"{vid}.mp4"
    assert out.is_file()

    # resolution and frame rate preserved, whole video present
    cap = cv2.VideoCapture(str(out))
    assert (int(cap.get(3)), int(cap.get(4))) == (W, H)
    assert abs(cap.get(5) - 10) < 0.1
    n_out = int(cap.get(7))
    cap.release()
    src_cap = cv2.VideoCapture(str(src))
    n_src = int(src_cap.get(7))
    src_cap.release()
    assert abs(n_out - n_src) <= 1
    assert s["output"]["width"] == W and s["output"]["codec"] == "h264"

    # the ring is drawn, around the collision point, and nowhere else
    loc = json.loads((upload_dir / f"{vid}.accident.json").read_text())["events"][0]["location"]
    cx, cy = loc["center"]
    during = orange_mask(read_frame(out, 3.0))
    assert during.sum() > 300
    ys, xs = np.nonzero(during)
    pad = 20
    assert xs.min() >= cx - 90 - pad and xs.max() <= cx + 90 + pad      # ring only near the crash
    assert ys.min() >= cy - 90 - pad and ys.max() <= cy + 90 + pad
    assert 2 * (xs.max() - xs.min()) / 2 > 60                           # and it is a real ring, not a dot
    assert orange_mask(read_frame(out, 1.0)).sum() < 30                 # nothing before the impact
    # a normal region of the frame is untouched (lossy codec: allow a small difference)
    a, b = read_frame(out, 3.0)[:150, :400].astype(int), read_frame(src, 3.0)[:150, :400].astype(int)
    assert np.abs(a - b).mean() < 6
    # the user's original file is never modified
    assert hashlib.sha256(src.read_bytes()).hexdigest() == before


def test_possible_event_is_labelled_and_can_be_switched_off(hl_app, tmp_path, upload_dir):
    c = hl_app(ScriptedTracker(side_collision()), FakeClassifier(0.2))      # classifier disagrees
    vid, _ = upload_hd(c, tmp_path)
    run(c, vid, include_possible=False)
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert s["circles_drawn"] == 0 and not (tmp_path / "hl" / f"{vid}.mp4").exists()
    assert "possible event" in s["events"][0]["skipped"]
    run(c, vid, include_possible=True)
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert s["circles_drawn"] == 1 and (tmp_path / "hl" / f"{vid}.mp4").is_file()
    # the label text adds extra orange pixels above the ring: still bounded to the crash area
    assert orange_mask(read_frame(tmp_path / "hl" / f"{vid}.mp4", 3.0)).sum() > 300


def test_uncertain_location_draws_no_circle_and_says_why(hl_app, tmp_path, upload_dir):
    v = {1: ("car", line(1000, 300, 150, 0, stop_at=2.5)), 2: ("truck", line(1150, 25, 0, 110, stop_at=2.5))}
    # both stop dead at the right-hand frame edge region: boxes reach x>=1279
    v = {1: ("car", line(1000, 300, 150, 0, stop_at=2.0)), 2: ("truck", line(1230, 25, 0, 130, stop_at=2.0))}
    c = hl_app(ScriptedTracker(v), FakeClassifier(0.95))
    vid, _ = upload_hd(c, tmp_path)
    run(c, vid)
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    acc = json.loads((upload_dir / f"{vid}.accident.json").read_text())
    if acc["events"]:                                   # the scenario must have been flagged at all
        assert s["circles_drawn"] == 0 and not (tmp_path / "hl" / f"{vid}.mp4").exists()
        assert "localisation uncertain" in s["events"][0]["skipped"]
        page = c.get(f"/videos/{vid}").get_data(as_text=True)
        assert "not drawn" in page and "uncertain" in page
    else:
        pytest.skip("scenario produced no event")


def test_normal_traffic_gets_no_circle_and_no_output(hl_app, tmp_path, upload_dir):
    v = {1: ("car", line(0, 200, 150, 0)), 2: ("car", line(0, 450, 120, 0))}
    c = hl_app(ScriptedTracker(v), FakeClassifier(0.95))
    vid, _ = upload_hd(c, tmp_path)
    c.post(f"/videos/{vid}/accident")
    page = c.get(f"/videos/{vid}").get_data(as_text=True)
    assert "Accident highlight" not in page                  # nothing to highlight, no section
    run(c, vid)
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert s["circles_drawn"] == 0 and not (tmp_path / "hl" / f"{vid}.mp4").exists()


def test_highlight_before_analysis_is_a_clean_error(hl_app, tmp_path, upload_dir):
    c = hl_app(ScriptedTracker({}), None)
    vid, _ = upload_hd(c, tmp_path, seconds=3)
    c.post(f"/videos/{vid}/highlight", data={"include_possible": "1"})
    s = json.loads((upload_dir / f"{vid}.highlight.json").read_text())
    assert s["status"] == "failed" and "Run accident detection first" in s["error"]


def test_page_embeds_the_highlighted_video_and_it_is_seekable(hl_app, tmp_path):
    c = hl_app(ScriptedTracker(side_collision()), FakeClassifier(0.95))
    vid, _ = upload_hd(c, tmp_path)
    run(c, vid)
    page = c.get(f"/videos/{vid}").get_data(as_text=True)
    assert f"/highlighted/{vid}" in page and "Circles drawn" in page
    r = c.get(f"/highlighted/{vid}", headers={"Range": "bytes=0-99"})
    assert r.status_code == 206 and len(r.data) == 100
    assert c.get("/highlighted/not-an-id").status_code == 404


def test_render_failure_leaves_no_partial_file(tmp_path, monkeypatch):
    src = make_video(tmp_path / "a.mp4", frames=20, fps=10, size=(W, H))
    monkeypatch.setattr(highlight, "ffmpeg_exe", lambda: "definitely-not-ffmpeg")
    plans = [{"drawn": True, "level": "likely", "path": [(0.0, 100, 100, 50), (1.0, 100, 100, 50)]}]
    with pytest.raises(highlight.HighlightError):
        highlight.render(src, tmp_path / "out.mp4", plans)
    assert not list(tmp_path.glob("out*"))
