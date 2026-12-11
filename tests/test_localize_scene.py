"""Scene localisation: BOTH parties (victim + the other vehicle) and the impact point in ONE circle.
SYNTHETIC tracks (hand-built, 5 fps, 1280x720). Real-footage behaviour is asserted in test_accident.py."""

import math

from cctv import localize

W, H = 1280, 720


def tracks_from(objs, seconds=7.0, fps=5):
    """objs: {id: (label, fn(t) -> (x1, y1, x2, y2) | None)}"""
    frames = []
    for k in range(int(seconds * fps)):
        t = round(k / fps, 3)
        b = []
        for oid, (label, fn) in objs.items():
            box = fn(t)
            if box:
                b.append([oid, label, 0.9, *[int(v) for v in box]])
        frames.append({"f": k * 2, "t": t, "b": b})
    return {"meta": {"width": W, "height": H, "fps": 10.0, "duration_seconds": seconds, "format": 2}, "frames": frames}


def rect(cx, cy, w, h):
    return (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)


def bike(t):
    """Rides right at 200 px/s along y=500, is hit at t=3.0 (x=800) and then lies still."""
    if t < 3.0:
        return rect(200 + 200 * t, 500, 70, 110)
    return rect(800, 520, 170, 70)


def hitter(t):
    """A car coming from the left at 330 px/s that meets the bike at t=3.0 and stops."""
    x = 640 - 330 * (3.0 - t) if t < 3.0 else 640        # arrives at the bike exactly at t=3.0
    return rect(x, 480, 200, 120)


EVENT = {"timestamp_seconds": 3.0, "level": "possible"}


def contains(loc, box, slack=2.0):
    cx, cy = loc["center"]
    return all(math.dist((cx, cy), (x, y)) <= loc["radius"] + slack
               for x in (box[0], box[2]) for y in (box[1], box[3]))


def test_other_party_is_identified_from_contact_and_both_are_in_one_circle():
    far_car = lambda t: rect(100 + 120 * t, 150, 160, 90)                 # passes far away: must not be involved
    tr = tracks_from({1: ("motorcycle", bike), 2: ("car", hitter), 3: ("car", far_car)})
    loc = localize.localize_event(EVENT, tr)
    assert loc["status"] == "ok" and loc["method"] == "scene_fallen_object"
    assert loc["parties"]["responsibility"] == "identified"
    assert [o["track_id"] for o in loc["parties"]["other"]] == [2]
    assert loc["parties"]["victim"]["track_ids"] == [1]
    assert 3 not in loc["track_ids"]
    # one circle containing the victim, the other vehicle and the impact point
    victim = loc["parties"]["victim"]["box"]
    other = loc["parties"]["other"][0]["box"]
    assert contains(loc, victim) and contains(loc, other)
    ix, iy = loc["impact_point"]
    assert math.dist((ix, iy), loc["center"]) < loc["radius"]
    assert other[0] <= ix <= victim[2] + 80                              # the impact lies between the two parties
    # padded: neither party touches the ring
    for b in (victim, other):
        assert max(math.dist(loc["center"], (x, y)) for x in (b[0], b[2]) for y in (b[1], b[3])) < loc["radius"]
    # resolution-independent coordinates
    assert abs(loc["center_norm"][0] - loc["center"][0] / W) < 1e-3 and abs(loc["center_norm"][1] - loc["center"][1] / H) < 1e-3
    assert 0 < loc["radius_norm"] < 1


def test_two_equally_plausible_vehicles_mark_the_scene_without_blaming_either():
    right = lambda t: rect(960 if t >= 3.0 else 960 + 100 * (3.0 - t), 520, 200, 120)   # meets the bike from the other side, same time
    tr = tracks_from({1: ("motorcycle", bike), 2: ("car", hitter), 4: ("car", right)})
    loc = localize.localize_event(EVENT, tr)
    assert loc["status"] == "ok"
    assert loc["parties"]["responsibility"] == "not_identified"
    assert "could not be told apart" in loc["reason"]
    ids = {o["track_id"] for o in loc["parties"]["other"]}
    assert ids == {2, 4}                                                           # the whole scene, nobody singled out
    for o in loc["parties"]["other"]:
        assert contains(loc, o["box"])


def test_no_vehicle_in_contact_marks_only_the_fallen_party_and_says_so():
    tr = tracks_from({1: ("motorcycle", bike), 3: ("car", lambda t: rect(100 + 120 * t, 150, 160, 90))})
    loc = localize.localize_event(EVENT, tr)
    assert loc["status"] == "ok" and loc["parties"]["responsibility"] == "none" and loc["parties"]["other"] == []
    assert "only the fallen party is marked" in loc["reason"]


def test_a_vehicle_that_was_already_beside_the_site_is_not_blamed_for_an_earlier_pass():
    """A car that passed the SPOT well before the rider got there (no contact at the fall) is not the other party."""
    early = lambda t: rect(1000 - 400 * t, 520, 200, 120) if t < 2.0 else None    # leaves before the fall
    tr = tracks_from({1: ("motorcycle", bike), 5: ("car", early)})
    loc = localize.localize_event(EVENT, tr)
    assert loc["parties"]["other"] == []


def test_the_ring_stays_on_the_site_while_the_other_vehicle_drives_away():
    drive_off = lambda t: rect(640 + 300 * (t - 3.0), 480, 200, 120) if t >= 3.0 else hitter(t)
    tr = tracks_from({1: ("motorcycle", bike), 2: ("car", drive_off)})
    ev = dict(EVENT, location=localize.localize_event(EVENT, tr))
    path = localize.circle_path(ev, tr, 7.0)
    assert len(path) == 2 and path[0][1:] == path[1][1:]                           # fixed centre and radius
    assert path[0][0] <= 3.0 and path[1][0] == 7.0


def test_a_fallen_rider_whose_second_track_is_mislabelled_car_is_still_one_victim():
    """Detectors flip a lying bike between 'motorcycle' and 'car': the overlapping second track is the same object."""
    ghost = lambda t: rect(805, 520, 160, 75) if 3.2 <= t <= 3.6 else None
    tr = tracks_from({1: ("motorcycle", bike), 6: ("car", ghost), 2: ("car", hitter)})
    loc = localize.localize_event(EVENT, tr)
    assert 6 in loc["parties"]["victim"]["track_ids"]
    assert [o["track_id"] for o in loc["parties"]["other"]] == [2]
