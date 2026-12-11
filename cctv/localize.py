"""Phase 5: where in the frame did the event happen? (circle centre, radius, reliability)

The location comes only from the tracked boxes of the vehicles the collision stage says were
involved: the circle is the smallest circle that encloses all of them (plus a small margin).
Nothing is invented. If the evidence does not support a trustworthy circle, the result is
status="uncertain" with a plain-language reason, and NO circle is drawn downstream.

Reasons a location is rejected as uncertain:
  * no involved vehicle was seen close to the impact time
  * an involved vehicle touches the frame edge (it is partly outside the picture, so the
    circle could not enclose the whole vehicle)
  * the enclosing circle would be huge (the "collision area" would then be most of the frame)
"""

import math
from dataclasses import dataclass

from cctv.collision import COLLISION_LABELS, build_tracks
from cctv.signals import SignalParams, lying_score

LOOK_AROUND_S = 0.6        # involved boxes are taken from this long around the impact time
LOST_HOLD_S = 1.0          # a vehicle lost this recently before impact may still be used (last box)
MARGIN = 1.08              # circle radius = enclosing radius x this
MIN_RADIUS_FRAC = 0.04     # of frame height
MAX_DIAMETER_FRAC = 0.70   # of frame height; bigger means the location is not really localised
SCENE_BEFORE_S = 1.0       # fallback: look this long before ...
SCENE_AFTER_S = 2.0        # ... and after the event time for a fallen rider / person
SCENE_MIN_LYING = 0.5      # lying_score needed to treat an object as the fall site
SCENE_NEIGHBOUR_GAP = 0.5  # a vehicle is part of the spot if its gap is under this x the fallen body length
CONTACT_BEFORE_S = 0.8     # contact is judged from this long before the fall (the earlier of the event time and the first lying sample) ...
CONTACT_AFTER_S = 0.2      # ... to this long after the later of them
SAME_OBJECT_OVERLAP = 0.4  # a track covering this much of the fallen box is the SAME thing under another id
CONTACT_GAP_BODIES = 0.6   # a gap of this many fallen-body lengths means 'no contact'
APPROACH_BODIES = 0.15     # moved this much closer (in body lengths) = it was closing in
IDENTIFIED_MIN = 0.6       # a party needs this score to be named ...
IDENTIFIED_MARGIN = 0.6    # ... and the runner-up must score at most this fraction of it
SCENE_PADDING = 1.15       # scene circle padding (so neither party touches the ring)
SCENE_MAX_DIAMETER_FRAC = 1.0
EDGE_PX = 2                # a box within this many pixels of the frame edge is "touching" it


@dataclass(frozen=True)
class Circle:
    cx: float
    cy: float
    r: float


def enclosing_circle(boxes: list) -> Circle:
    """Circle through the corners of the union rectangle: contains every box completely."""
    x1 = min(b[0] for b in boxes)
    y1 = min(b[1] for b in boxes)
    x2 = max(b[2] for b in boxes)
    y2 = max(b[3] for b in boxes)
    return Circle((x1 + x2) / 2, (y1 + y2) / 2, math.hypot(x2 - x1, y2 - y1) / 2)


def _touches_edge(box, w, h) -> bool:
    return box[0] <= EDGE_PX or box[1] <= EDGE_PX or box[2] >= w - 1 - EDGE_PX or box[3] >= h - 1 - EDGE_PX


def _with_normalised(loc: dict, w: int, h: int) -> dict:
    """Add resolution-independent coordinates (0-1) to an 'ok' location."""
    if loc.get("status") != "ok":
        return loc
    cx, cy = loc["center"]
    r = loc["radius"]
    x1, y1 = max(0.0, cx - r), max(0.0, cy - r)
    x2, y2 = min(float(w), cx + r), min(float(h), cy + r)
    loc["center_norm"] = [round(cx / w, 4), round(cy / h, 4)]
    loc["radius_norm"] = round(r / h, 4)                       # fraction of frame height
    loc["bbox"] = [round(x1), round(y1), round(x2 - x1), round(y2 - y1)]            # x, y, width, height (px)
    loc["bbox_norm"] = [round(x1 / w, 4), round(y1 / h, 4), round((x2 - x1) / w, 4), round((y2 - y1) / h, 4)]
    return loc


def localize_event(event: dict, tracks_data: dict) -> dict:
    """Collision-pair localisation first; if that cannot give a reliable circle, look at the frames
    around the event time for the fall site (scene fallback). Never silently skips: either a circle
    with coordinates or a stated reason."""
    meta = tracks_data["meta"]
    loc = _pair_location(event, tracks_data)
    if loc["status"] != "ok":
        alt = _scene_location(event, tracks_data)
        if alt is not None:
            loc = alt
    return _with_normalised(loc, meta["width"], meta["height"])


def _gap(a, b) -> float:
    """Pixel gap between two boxes (0 when they touch or overlap)."""
    return math.hypot(max(a[0] - b[2], b[0] - a[2], 0), max(a[1] - b[3], b[1] - a[3], 0))


def _overlap_frac(a, b) -> float:
    """Overlap area as a fraction of box b."""
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, iw) * max(0.0, ih) / max(1.0, (b[2] - b[0]) * (b[3] - b[1]))


def _centre(b):
    return ((b[0] + b[2]) / 2, (b[1] + b[3]) / 2)


def _other_party(tracks, victim_ids, victim_samples, body, t_lo, t_hi):
    """Who did the fallen party meet? Every other vehicle is scored by its CONTACT with the victim around
    the time of the fall (and whether it was closing in). Returns (ranked, t_contact) where ranked =
    [(score, tid, box_at_contact, t)] best first. Nothing about "nearest" or "biggest" is assumed."""
    def ref_at(t):
        t_near, box = min(victim_samples, key=lambda s: abs(s[0] - t))
        return box if abs(t_near - t) <= 0.5 else None

    ranked = []
    for tid, tr in tracks.items():
        if tid in victim_ids or tr.label not in COLLISION_LABELS:
            continue
        samples = [(t, b) for t, b in zip(tr.t, tr.box) if t_lo <= t <= t_hi]
        if not samples:
            continue
        best = None
        for t, b in samples:
            ref = ref_at(t)
            if ref is None:
                continue
            ov = _overlap_frac(b, ref)
            contact = 1.0 if ov > 0.05 else max(0.0, 1.0 - _gap(b, ref) / (CONTACT_GAP_BODIES * body))
            if best is None or contact > best[0]:
                best = (contact, t, b, ref)
        if best is None or best[0] <= 0.0:
            continue
        contact, t_c, b_c, ref_c = best
        d0 = math.dist(_centre(samples[0][1]), _centre(ref_at(samples[0][0]) or ref_c))
        d1 = math.dist(_centre(b_c), _centre(ref_c))
        approach = 1.0 if d0 - d1 > APPROACH_BODIES * body else 0.5     # closing in vs. merely there
        ranked.append((round(contact * (0.6 + 0.4 * approach), 3), tid, b_c, t_c))
    ranked.sort(key=lambda r: -r[0])
    return ranked


def _scene_location(event: dict, tracks_data: dict):
    """Fallback: the lying two-wheeler/person near the event time is the VICTIM; the other party is the
    vehicle in contact with it around the fall (temporal evidence). One circle covers both and the
    impact point. If no single party stands out, the scene is marked WITHOUT assigning blame."""
    meta = tracks_data["meta"]
    w, h = meta["width"], meta["height"]
    t0 = event["timestamp_seconds"]
    P = SignalParams()
    tracks = build_tracks(tracks_data["frames"])
    best = None                                            # (score, -|dt|, tid, i)
    for tid, tr in tracks.items():
        for i, t in enumerate(tr.t):
            if -SCENE_BEFORE_S <= t - t0 <= SCENE_AFTER_S:
                sc = lying_score(tr, i, P)
                if sc >= SCENE_MIN_LYING and not _touches_edge(tr.box[i], w, h):
                    cand = (sc, -abs(t - t0), tid, i)
                    if best is None or cand > best:
                        best = cand
    if best is None:
        return None
    _, _, tid, i = best
    tr = tracks[tid]
    fallen, t_f = tr.box[i], tr.t[i]
    body = max(fallen[2] - fallen[0], fallen[3] - fallen[1])

    # the victim party: the fallen object, its other ids (tracker id switches) and the rider
    victim_ids = {tid}
    victim_samples = [(t, b) for t, b in zip(tr.t, tr.box)]
    t_lie = next((tr.t[j] for j in range(len(tr.t)) if lying_score(tr, j, P) >= SCENE_MIN_LYING), t_f)   # first lying sample
    for oid, o in tracks.items():
        if oid == tid:
            continue
        if o.label in ("motorcycle", "bicycle", "person"):
            near = [(t, b) for t, b in zip(o.t, o.box)
                    if -SCENE_BEFORE_S - 1.0 <= t - t0 <= SCENE_AFTER_S and _gap(b, fallen) <= SCENE_NEIGHBOUR_GAP * body]
        else:      # the detector often flips a fallen bike to "car": judge by overlap with the fallen box, not by label
            near = [(t, b) for t, b in zip(o.t, o.box)
                    if abs(t - t_f) <= 1.2 and _overlap_frac(fallen, b) >= SAME_OBJECT_OVERLAP]
        if True:
            if near:
                victim_ids.add(oid)
                victim_samples += near
    victim_samples = [(t, b) for t, b in victim_samples if -SCENE_BEFORE_S - 1.0 <= t - t0 <= SCENE_AFTER_S]
    victim_boxes = [fallen] + [b for t, b in victim_samples if abs(t - t_f) <= 0.4 and b != fallen]

    ranked = _other_party(tracks, victim_ids, victim_samples, body,
                          min(t0, t_lie) - CONTACT_BEFORE_S, max(t0, t_lie) + CONTACT_AFTER_S)
    others, blame, other_info = [], "none", None
    if ranked and ranked[0][0] >= IDENTIFIED_MIN:
        top = ranked[0]
        runner = ranked[1][0] if len(ranked) > 1 else 0.0
        if runner <= IDENTIFIED_MARGIN * top[0]:
            others, blame = [top], "identified"
        else:
            others, blame = [r for r in ranked if r[0] >= 0.5 * top[0]], "not_identified"
    elif ranked and ranked[0][0] >= 0.3:
        others, blame = [r for r in ranked if r[0] >= 0.3], "not_identified"

    boxes = list(victim_boxes) + [r[2] for r in others]
    ids = sorted(victim_ids | {r[1] for r in others})
    # impact point: where the two parties' boxes meet (centre of their intersection, else midpoint of the gap)
    impact = None
    if others:
        ob = others[0][2]
        ix1, iy1 = max(fallen[0], ob[0]), max(fallen[1], ob[1])
        ix2, iy2 = min(fallen[2], ob[2]), min(fallen[3], ob[3])
        if ix2 > ix1 and iy2 > iy1:
            impact = ((ix1 + ix2) / 2, (iy1 + iy2) / 2)
        else:
            (ax, ay), (bx, by) = _centre(fallen), _centre(ob)
            impact = ((ax + bx) / 2, (ay + by) / 2)

    c = enclosing_circle(boxes)
    r = max(c.r * SCENE_PADDING, MIN_RADIUS_FRAC * h)
    limited = False
    if 2 * r > SCENE_MAX_DIAMETER_FRAC * h:                # too big to draw: keep the interaction area only
        limited = True
        keep = [fallen]
        for _, _, ob, _ in others:
            ex = SCENE_NEIGHBOUR_GAP * 2 * body            # the part of the other party near the victim
            keep.append((max(ob[0], fallen[0] - ex), max(ob[1], fallen[1] - ex),
                         min(ob[2], fallen[2] + ex), min(ob[3], fallen[3] + ex)))
        c = enclosing_circle(keep)
        r = max(c.r * SCENE_PADDING, MIN_RADIUS_FRAC * h)
    if impact is not None and math.dist(impact, (c.cx, c.cy)) > r:      # impact point must be inside
        r = math.dist(impact, (c.cx, c.cy)) * 1.1
    if blame == "identified":
        o = others[0]
        who = f"The fallen {tr.label} met a {tracks[o[1]].label} (track {o[1]}) at {o[3]:.1f} s."
    elif blame == "not_identified":
        who = "More than one vehicle was close to the fallen rider; the responsible one could not be told apart, so the whole scene is marked."
    else:
        who = "No other vehicle was in contact with the fallen party; only the fallen party is marked."
    return {
        "status": "ok", "method": "scene_fallen_object", "reliability": 0.5 if blame == "identified" else 0.4,
        "reason": f"Located from the frames around the event. {who}"
                  + (" Circle limited to the interaction area (the vehicle is larger than the frame allows)." if limited else ""),
        "center": [round(c.cx, 1), round(c.cy, 1)], "radius": round(r, 1),
        "boxes": [list(b) for b in boxes], "track_ids": ids,
        "max_diameter_frac": SCENE_MAX_DIAMETER_FRAC,
        "t_start": round(min(t for t, _ in victim_samples), 2),     # the circle appears when the fallen party is first seen at the site
        "parties": {"victim": {"label": tr.label, "track_ids": sorted(victim_ids), "box": list(fallen)},
                    "other": ([{"label": tracks[r_[1]].label, "track_id": r_[1], "score": r_[0], "box": list(r_[2])}
                               for r_ in others]),
                    "responsibility": blame},
        "impact_point": [round(impact[0], 1), round(impact[1], 1)] if impact else None,
    }


def _pair_location(event: dict, tracks_data: dict) -> dict:
    """Returns {"status": "ok"|"uncertain", "reliability": 0..1, "reason": str, ...}.

    On "ok" it also holds "center": [x, y], "radius", and "boxes" (the vehicles enclosed)."""
    meta = tracks_data["meta"]
    w, h = meta["width"], meta["height"]
    t0 = event["timestamp_seconds"]
    wanted = set(event.get("track_ids", []))
    tracks = {tid: tr for tid, tr in build_tracks(tracks_data["frames"]).items() if tid in wanted}

    boxes, seen_live, seen_last = [], 0, 0
    for tid, tr in tracks.items():
        live = [i for i, t in enumerate(tr.t) if abs(t - t0) <= LOOK_AROUND_S]
        if live:
            i = min(live, key=lambda k: abs(tr.t[k] - t0))
            boxes.append(tr.box[i])
            seen_live += 1
            continue
        before = [i for i, t in enumerate(tr.t) if t0 - LOST_HOLD_S <= t < t0]
        if before:  # lost at impact (detectors often drop a vehicle when it is hit)
            boxes.append(tr.box[before[-1]])
            seen_last += 1

    def uncertain(reason):
        return {"status": "uncertain", "reliability": 0.0, "reason": reason}

    if not boxes:
        return uncertain("None of the involved vehicles was visible near the time of the event.")
    if any(_touches_edge(b, w, h) for b in boxes):
        return uncertain("An involved vehicle is partly outside the frame, so the collision "
                         "area cannot be enclosed reliably.")
    c = enclosing_circle(boxes)
    r = max(c.r * MARGIN, MIN_RADIUS_FRAC * h)
    if 2 * r > MAX_DIAMETER_FRAC * h:
        return uncertain(f"The involved vehicles are spread over too much of the frame "
                         f"(circle diameter would be {2 * r / h:.0%} of its height).")

    # reliability: how much of the location is directly observed
    reliability = 1.0
    if len(boxes) < 2:
        reliability -= 0.35          # only one vehicle located
    reliability -= 0.25 * seen_last / max(1, len(boxes))   # vehicle taken from its last sighting
    if event.get("level") != "likely":
        reliability = min(reliability, 0.6)                # unconfirmed event: never "high"
    return {
        "status": "ok", "reliability": round(max(0.0, reliability), 2),
        "reason": ("Circle encloses the tracked boxes of the involved vehicles"
                   + (" (one vehicle placed at its last sighting before impact)" if seen_last else "")
                   + (" (only one vehicle could be located)" if len(boxes) < 2 else "") + "."),
        "center": [round(c.cx, 1), round(c.cy, 1)], "radius": round(r, 1),
        "boxes": [list(b) for b in boxes],
    }


def circle_path(event: dict, tracks_data: dict, t_end: float) -> list[tuple]:
    """Per tracked-frame circle for [impact, t_end]: [(t, cx, cy, r), ...].

    Follows the involved vehicles as they move (union of their boxes at each sample). If they
    all disappear: stay put for a while when they were stationary (a crash site), otherwise stop."""
    h = tracks_data["meta"]["height"]
    t0 = event["timestamp_seconds"]
    anchor = event["location"]
    if anchor.get("method") == "scene_fallen_object":
        # A crash scene is stationary: the ring stays on the site (vehicles that drive away would drag it off the victim).
        t_start = min(t0, anchor.get("t_start", t0))
        cx, cy, r = anchor["center"][0], anchor["center"][1], anchor["radius"]
        return [(t_start, cx, cy, r), (t_end, cx, cy, r)]
    wanted = set(anchor.get("track_ids") or event.get("track_ids", []))   # the fallback names its own objects
    tracks = {tid: tr for tid, tr in build_tracks(tracks_data["frames"]).items() if tid in wanted}
    path: list[tuple] = [(t0, anchor["center"][0], anchor["center"][1], anchor["radius"])]
    last = path[0]
    last_seen_t = t0
    sm_cx, sm_cy, sm_r = last[1], last[2], last[3]
    for fr in tracks_data["frames"]:
        t = fr["t"]
        if t <= t0 or t > t_end:
            continue
        here = []
        for tr in tracks.values():
            for i in range(len(tr.t)):
                if tr.t[i] == t:
                    here.append(tr.box[i])
        if here:
            c = enclosing_circle(here)
            r = max(c.r * (SCENE_PADDING if anchor.get("method") == "scene_fallen_object" else MARGIN), MIN_RADIUS_FRAC * h)
            if 2 * r <= anchor.get("max_diameter_frac", MAX_DIAMETER_FRAC) * h:   # a sudden huge circle would be misleading
                sm_cx, sm_cy, sm_r = (0.5 * sm_cx + 0.5 * c.cx, 0.5 * sm_cy + 0.5 * c.cy,
                                      0.5 * sm_r + 0.5 * r)
            last_seen_t = t
        elif t - last_seen_t > 3.0:
            break                                    # nothing seen for 3 s: stop marking
        path.append((t, sm_cx, sm_cy, sm_r))
    return path
