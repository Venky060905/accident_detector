"""Phase 4: independent evidence signals computed from tracks (no video, no GPU).

Each detector returns a list of evidence dicts:
    {"family", "kind", "t", "strength" (0..1, heuristic, NOT a probability), "track_ids",
     "signals": {...components...}, "involved": [{track_id,label,box,speed_before,speed_after}]}

Families (see evidence.py for how they are combined):
  collision       vehicle-on-vehicle contact + change of motion      (collision.py)
  fall            a two-wheeler or person that was moving and is now lying and still,
                  incl. rider separation. ID-robust: a trackers often gives the fallen
                  bike/person a NEW id, so a moving track that ends next to a new lying
                  track counts as the same story.
  person_vehicle  a person touched by a moving vehicle and then lying / stopped
  overturn        EXPERIMENTAL: a car/bus/truck whose box shape changes abruptly while it
                  stops. Capped so that on its own it can only ever be "possible".
  abnormal_stop   SUPPORTING evidence only: a moving vehicle stops abruptly in a live lane.
                  It never creates or upgrades an event by itself.

Everything works on boxes only, so shape cues are coarse: a person's box that goes from
tall to wide is a hint of a fall, not proof (people sit, crouch and bend). That is why no
signal here confirms anything alone.
"""

import math
import statistics
from dataclasses import dataclass

from cctv.collision import _Track, _clip01, _gap_ratio, _overlap_ratio, build_tracks  # noqa: F401

TWO_WHEELERS = {"motorcycle", "bicycle"}
ROAD_VEHICLES = {"car", "bus", "truck"}
CAN_HIT_PERSON = ROAD_VEHICLES | {"motorcycle"}


@dataclass(frozen=True)
class SignalParams:
    min_person_px: float = 24.0        # shorter person boxes are too noisy for shape cues
    min_two_wheeler_px: float = 20.0
    moving_base: float = 0.5           # body lengths/s that count as "moving" (vehicles)
    moving_base_person: float = 0.3
    lying_threshold: float = 0.5       # per-sample lying score that counts as lying
    lying_min_samples: int = 2         # consecutive samples (>= 0.4 s at 5 fps)
    handover_dist: float = 2.0         # body lengths: a lost moving track next to a new lying one
    primary_min: float = 0.55          # fall / person-vehicle / overturn evidence threshold
    overturn_cap: float = 0.55         # experimental signal: never stronger than this
    overturn_shape_min: float = 0.5
    stop_still_s: float = 4.0          # abnormal stop: stationary at least this long
    stop_abrupt_s: float = 1.2         # ...after being at speed this recently
    stop_flow_vehicles: int = 2        # ...while this many other vehicles pass by
    stop_queue_gap: float = 2.0        # a stopped vehicle this close (body lengths) = queue, not abnormal
    contact_gap_s: float = 0.8
    overlap_min: float = 0.10
    near_gap: float = 0.15
    exclusion_s: float = 6.0           # one detector reports one event per track per this window


def aspect(box) -> float:
    return (box[3] - box[1]) / max(1, box[2] - box[0])


def moving_score(v, base: float) -> float:
    if v is None:
        return 0.0
    return _clip01((v - 0.6 * base) / (0.8 * base))


def still_score(v) -> float:
    if v is None:
        return 0.5          # not enough samples after the event: neither proof nor refutation
    return _clip01((0.3 - v) / 0.2)


def _info(tr: _Track, t0: float, window=1.0):
    k = tr.at(t0)
    return {"track_id": tr.id, "label": tr.label, "box": list(tr.box[k]),
            "speed_before": _r(tr.speed(t0 - 1.5, t0)), "speed_after": _r(tr.speed(t0 + 0.4, t0 + 2.0))}


def _r(v):
    return None if v is None else round(v, 3)


def _base(tr: _Track, P: SignalParams) -> float:
    return P.moving_base_person if tr.label == "person" else P.moving_base


def _dist_bl(ax, ay, bx, by, size) -> float:
    return math.hypot(ax - bx, ay - by) / max(1.0, size)


def lying_score(tr: _Track, i: int, P: SignalParams) -> float:
    """0..1 evidence that the object in sample i is lying down, from its box shape only."""
    b = tr.box[i]
    w, h = b[2] - b[0], b[3] - b[1]
    a = h / max(1, w)
    if tr.label == "person":
        if h < P.min_person_px:
            return 0.0
        return _clip01((0.90 - a) / 0.30)             # 0.75 -> 0.5, 0.60 or lower -> 1.0
    if tr.label not in TWO_WHEELERS or max(w, h) < P.min_two_wheeler_px:
        return 0.0
    absolute = _clip01((0.95 - a) / 0.30)
    pre = [q for q, t in zip(tr.box, tr.t) if tr.t[i] - 2.5 <= t <= tr.t[i] - 0.8]
    relative = 0.0
    if pre:
        pa = statistics.median(aspect(q) for q in pre)
        if pa > 0:
            relative = _clip01((1 - a / pa - 0.20) / 0.40)   # a collapse seen on the SAME track
    return max(0.8 * absolute, relative)                      # shape alone is weaker evidence


def _lying_runs(tr: _Track, P: SignalParams) -> list[int]:
    """Indices where a run of >= lying_min_samples consecutive lying samples starts."""
    starts, run = [], 0
    for i in range(len(tr.t)):
        ok = lying_score(tr, i, P) >= P.lying_threshold
        run = run + 1 if ok else 0
        if run == P.lying_min_samples:
            starts.append(i - P.lying_min_samples + 1)
        elif run > P.lying_min_samples:
            pass
    # keep one start per exclusion window
    out, last = [], -1e9
    for i in starts:
        if tr.t[i] - last >= 6.0:
            out.append(i)
            last = tr.t[i]
    return out


# ------------------------------------------------------------------ fall / rider separation

def find_falls(tracks: dict, meta: dict, P: SignalParams = SignalParams()) -> list[dict]:
    out = []
    cands = [t for t in tracks.values() if t.label in TWO_WHEELERS or t.label == "person"]
    for L in cands:
        for i0 in _lying_runs(L, P):
            tL = L.t[i0]
            n = P.lying_min_samples
            lying = statistics.mean(lying_score(L, i, P) for i in range(i0, min(len(L.t), i0 + n + 1)))
            still = still_score(L.speed(tL + 0.2, tL + 2.0))
            moving = moving_score(L.speed(tL - 1.5, tL - 0.2), _base(L, P))
            handover_from = None
            for Q in cands + [t for t in tracks.values() if t.label in ROAD_VEHICLES]:
                if Q is L or not Q.t:
                    continue
                if Q.label in ROAD_VEHICLES:
                    continue          # a car stopping near someone is not a handover
                if not (tL - 1.2 <= Q.t[-1] <= tL + 0.2):
                    continue
                size = max(L.size[i0], Q.size[-1])
                if _dist_bl(Q.cx[-1], Q.cy[-1], L.cx[i0], L.cy[i0], size) > P.handover_dist:
                    continue
                m = 0.9 * moving_score(Q.speed(Q.t[-1] - 1.5, Q.t[-1]), _base(Q, P))
                if m > moving:
                    moving, handover_from = m, Q
            if moving < 0.5 or lying < 0.5 or still < 0.5:
                continue
            companion, companion_two_wheeler = 0.0, False
            for C in cands:
                if C is L:
                    continue
                for j in range(len(C.t)):
                    if tL - 0.4 <= C.t[j] <= tL + 1.0 and lying_score(C, j, P) >= P.lying_threshold:
                        size = max(L.size[i0], C.size[j])
                        if _dist_bl(C.cx[j], C.cy[j], L.cx[i0], L.cy[i0], size) <= 2.0:
                            companion = 1.0
                            companion_two_wheeler = companion_two_wheeler or C.label in TWO_WHEELERS
                            break
            strength = 0.30 * moving + 0.35 * lying + 0.25 * still + 0.10 * companion
            if strength < P.primary_min:
                continue
            two_wheel_story = (L.label in TWO_WHEELERS or companion_two_wheeler
                               or (handover_from is not None and handover_from.label in TWO_WHEELERS))
            if L.label == "person" and two_wheel_story:
                kind = "rider_separation"
            elif L.label == "person":
                kind = "pedestrian_fall"
            else:
                kind = f"{L.label}_fall"
            ids = [L.id] + ([handover_from.id] if handover_from else [])
            inv = [_info(L, tL)] + ([_info(handover_from, handover_from.t[-1])] if handover_from else [])
            out.append({
                "family": "fall", "kind": kind, "t": round(tL, 3), "strength": round(strength, 3),
                "track_ids": ids, "involved": inv,
                "signals": {"moving_before": round(moving, 3), "lying": round(lying, 3),
                            "still_after": round(still, 3), "companion_down": companion,
                            "handover": handover_from is not None},
                "person_box": list(L.box[i0]) if L.label == "person" else None,
            })
    return out


# ------------------------------------------------------------------ person hit by vehicle

def rider_person_ids(tracks: dict, P: SignalParams = SignalParams()) -> set:
    """Persons that sit on a motorcycle/bicycle for a while: riders, not pedestrians."""
    riders = set()
    for M in (t for t in tracks.values() if t.label in TWO_WHEELERS):
        mb = dict(zip(M.t, M.box))
        for Pn in (t for t in tracks.values() if t.label == "person"):
            common = [t for t in Pn.t if t in mb]
            if len(common) < 3:
                continue
            hits = 0
            pb = dict(zip(Pn.t, Pn.box))
            for t in common:
                a, b = pb[t], mb[t]
                cy = (a[1] + a[3]) / 2
                if _overlap_ratio(a, b) >= 0.25 and cy <= (b[1] + b[3]) / 2 + 0.25 * (b[3] - b[1]):
                    hits += 1
            if hits >= 3 and hits >= 0.6 * len(common):
                riders.add(Pn.id)
    return riders


def find_person_vehicle(tracks: dict, frames: list, meta: dict, P: SignalParams = SignalParams()) -> list[dict]:
    riders = rider_person_ids(tracks, P)
    episodes: dict = {}
    for fr in frames:
        pers = [b for b in fr["b"] if b[1] == "person" and b[0] not in riders]
        vehs = [b for b in fr["b"] if b[1] in CAN_HIT_PERSON]
        for pb in pers:
            for vb in vehs:
                ov = _overlap_ratio(pb[3:7], vb[3:7])
                touched = ov >= P.overlap_min
                if not touched and _gap_ratio(pb[3:7], vb[3:7]) > P.near_gap:
                    continue
                eps = episodes.setdefault((pb[0], vb[0]), [])
                if eps and fr["t"] - eps[-1][1] <= P.contact_gap_s:
                    eps[-1][1] = fr["t"]
                else:
                    eps.append([fr["t"], fr["t"]])
    out = []
    width, height = meta["width"], meta["height"]
    for (pid, vid), eps in episodes.items():
        Pn, V = tracks[pid], tracks[vid]
        for t0, _t1 in eps:
            v_vpre = V.speed(t0 - 0.8, t0)
            v_vpost = V.speed(t0 + 0.4, t0 + 2.0)
            veh_moving = v_vpre is not None and v_vpre >= P.moving_base
            veff = 0.0
            if veh_moving and v_vpost is not None:
                veff = _clip01(((v_vpre - v_vpost) / v_vpre - 0.3) / 0.5)
            # person effect
            lying = 0.0
            for j in range(len(Pn.t)):
                if t0 <= Pn.t[j] <= t0 + 2.0:
                    lying = max(lying, lying_score(Pn, j, P))
            p_pre = Pn.speed(t0 - 1.0, t0)
            p_post = Pn.speed(t0 + 0.4, t0 + 2.0)
            stopped_after_moving = (p_pre is not None and p_pre >= P.moving_base_person
                                    and p_post is not None and p_post < 0.12)
            pe = 1.0 if lying >= 0.5 else (0.6 if stopped_after_moving else 0.0)
            if pe == 0.0 and Pn.t[-1] - t0 <= 1.5 and Pn.t[-1] < meta["duration_seconds"] - 2.0:
                x1, y1, x2, y2 = Pn.box[-1]
                if 0.05 * width < x1 and x2 < 0.95 * width and 0.05 * height < y1 and y2 < 0.95 * height:
                    pe = 0.5                           # person track ends right after contact
            if not (pe == 1.0 and (veh_moving or lying >= 0.8)) and not (pe >= 0.5 and veff >= 0.3):
                continue
            strength = 0.25 * 1.0 + 0.45 * pe + 0.30 * veff
            if strength < P.primary_min - 0.05:
                continue
            out.append({
                "family": "person_vehicle", "kind": "person_hit", "t": round(t0, 3),
                "strength": round(strength, 3), "track_ids": [pid, vid],
                "involved": [_info(Pn, t0), _info(V, t0)],
                "signals": {"person_effect": pe, "vehicle_decel": round(veff, 3),
                            "vehicle_moving": veh_moving},
                "person_box": list(Pn.box[Pn.at(t0)]),
            })
    return _one_per_window(out, P)


# ------------------------------------------------------------------ overturn (experimental)

def find_overturns(tracks: dict, meta: dict, P: SignalParams = SignalParams()) -> list[dict]:
    out = []
    for V in (t for t in tracks.values() if t.label in ROAD_VEHICLES):
        best = None
        for i, t0 in enumerate(V.t):
            pre = [aspect(b) for b, t in zip(V.box, V.t) if t0 - 1.2 <= t <= t0]
            post = [aspect(b) for b, t in zip(V.box, V.t) if t0 + 0.6 <= t <= t0 + 1.8]
            if len(pre) < 2 or len(post) < 2:
                continue
            a, b = statistics.median(pre), statistics.median(post)
            f = max(a / b, b / a) if a > 0 and b > 0 else 1.0
            shape = _clip01((f - 1.5) / 1.0)
            moving = moving_score(V.speed(t0 - 1.5, t0), P.moving_base)
            still = still_score(V.speed(t0 + 0.6, t0 + 3.0))
            if shape < P.overturn_shape_min or moving < 0.5 or still < 0.5:
                continue
            s = min(P.overturn_cap, 0.4 * shape + 0.3 * moving + 0.3 * still)
            if best is None or s > best[0]:
                best = (s, t0, shape, moving, still)
        if best and best[0] >= 0.5:
            s, t0, shape, moving, still = best
            out.append({"family": "overturn", "kind": "vehicle_overturn_experimental", "t": round(t0, 3),
                        "strength": round(s, 3), "track_ids": [V.id], "involved": [_info(V, t0)],
                        "signals": {"shape_change": round(shape, 3), "moving_before": round(moving, 3),
                                    "still_after": round(still, 3)}})
    return out


# ------------------------------------------------------------------ abnormal stop (supporting only)

def find_abnormal_stops(tracks: dict, meta: dict, P: SignalParams = SignalParams()) -> list[dict]:
    out = []
    width, height = meta["width"], meta["height"]
    vehicles = [t for t in tracks.values() if t.label in ROAD_VEHICLES | {"motorcycle"}]
    for V in vehicles:
        for i in range(1, len(V.t)):
            t0 = V.t[i]
            v_before = V.speed(t0 - P.stop_abrupt_s, t0 - 0.2)
            v_after = V.speed(t0 + 0.2, t0 + P.stop_still_s)
            if v_before is None or v_after is None or v_before < P.moving_base or v_after >= 0.15:
                continue
            if V.t[-1] < t0 + P.stop_still_s - 0.4:
                continue            # it did not stay in view long enough to call it stationary
            x1, y1, x2, y2 = V.box[i]
            if x1 < 0.03 * width or x2 > 0.97 * width or y1 < 0.03 * height or y2 > 0.97 * height:
                continue
            passing, queue = set(), False
            for O in vehicles:
                if O is V:
                    continue
                size = max(V.size[i], 1.0)
                # others must keep MOVING through the whole stationary period (flow continues)
                o_after = O.speed(t0 + 0.2, t0 + P.stop_still_s)
                if o_after is not None and o_after >= P.moving_base:
                    for j in range(len(O.t)):
                        if t0 + 0.2 <= O.t[j] <= t0 + P.stop_still_s and _dist_bl(O.cx[j], O.cy[j], V.cx[i], V.cy[i], size) <= 3.0:
                            passing.add(O.id)
                            break
                tq = t0 + 1.0                      # judge the queue at the stopped position
                k, iv = O.at(tq), V.at(tq)
                if abs(O.t[k] - tq) <= 0.4:
                    o_around = O.speed(tq - 1.0, tq + 1.0)
                    if o_around is not None and o_around < 0.15 \
                            and _dist_bl(O.cx[k], O.cy[k], V.cx[iv], V.cy[iv], size) <= P.stop_queue_gap:
                        queue = True
            if queue or len(passing) < P.stop_flow_vehicles:
                continue
            out.append({"family": "abnormal_stop", "kind": "abnormal_stop", "t": round(t0, 3),
                        "strength": round(min(0.6, 0.4 + 0.05 * len(passing)), 3),
                        "track_ids": [V.id], "involved": [_info(V, t0)],
                        "signals": {"speed_before": round(v_before, 3), "speed_after": round(v_after, 3),
                                    "vehicles_passing": len(passing)}})
            break
    return out


def _one_per_window(items: list[dict], P: SignalParams) -> list[dict]:
    keep: list[dict] = []
    for e in sorted(items, key=lambda e: -e["strength"]):
        if all(abs(e["t"] - k["t"]) > P.exclusion_s or not set(e["track_ids"]) & set(k["track_ids"]) for k in keep):
            keep.append(e)
    return sorted(keep, key=lambda e: e["t"])
