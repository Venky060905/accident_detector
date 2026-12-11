"""Phase 4, stage 1: find possible collisions from vehicle tracks (no video, no GPU).

YOLO only says where vehicles are. This module looks at HOW tracked vehicles move
relative to each other over time. Overlapping boxes alone are NOT enough (vehicles
overtake and occlude each other all the time), so a candidate needs a contact AND a
sudden change of motion afterwards. Signals, each scaled 0..1:

  overlap   boxes touch / intersect (near-contact gets partial credit)
  closing   the two vehicles were approaching each other just before contact
  decel     a vehicle that was moving slows sharply after contact
  heading   a vehicle that was moving changes direction sharply after contact
  stopped   a vehicle that was moving stays almost still afterwards
  vanished  a track ends right after contact, away from the frame edge

Speeds are in "body lengths per second" (pixel speed / box size), which removes most of
the effect of camera distance. All thresholds live in CollisionParams so they can be tuned
against real footage. The score is a heuristic in [0,1], NOT a calibrated probability.
"""

import math
from dataclasses import dataclass, field


# Only these take part in vehicle-vs-vehicle contact. People are excluded on purpose: a rider
# always overlaps their own motorcycle. Pedestrians are handled in signals.py.
COLLISION_LABELS = {"car", "motorcycle", "bus", "truck", "bicycle"}


@dataclass(frozen=True)
class CollisionParams:
    overlap_min: float = 0.10        # intersection / smaller box area that counts as contact
    near_gap: float = 0.15           # boxes this close (fraction of vehicle size) are "near contact":
                                     # detectors often lose one vehicle at impact, so boxes may never overlap
    near_only_min_signal: float = 0.6  # near-contact needs a stronger motion change than real overlap
    pre_speed_window_s: float = 0.8  # speed "just before" contact (short, so slow braking is not a crash)
    contact_gap_s: float = 0.8       # frames closer in time than this belong to one contact
    pre_window_s: float = 1.5        # motion measured this long before contact...
    post_start_s: float = 0.4        # ...and from here...
    post_end_s: float = 2.0          # ...to here after contact
    stopped_end_s: float = 3.0
    min_moving_speed: float = 0.5    # body lengths/s: slower than this was not "moving"
    stopped_speed: float = 0.15
    score_threshold: float = 0.50    # candidate if score >= this (and the gate below holds)
    merge_window_s: float = 6.0
    border_margin: float = 0.05      # fraction of frame: a track ending here just left the view
    weights: dict = field(default_factory=lambda: {
        "overlap": 0.20, "closing": 0.20, "decel": 0.30,
        "heading": 0.15, "stopped": 0.10, "vanished": 0.05})


@dataclass
class Candidate:
    t_impact: float
    rule_score: float
    signals: dict
    track_ids: list
    involved: list          # per-vehicle info at the moment of contact
    window_start: float
    window_end: float


def _clip01(x: float) -> float:
    return max(0.0, min(1.0, x))


def _overlap_ratio(a, b) -> float:
    ix = min(a[2], b[2]) - max(a[0], b[0])
    iy = min(a[3], b[3]) - max(a[1], b[1])
    if ix <= 0 or iy <= 0:
        return 0.0
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return (ix * iy) / smaller if smaller > 0 else 0.0


def _gap_ratio(a, b) -> float:
    """Distance between two boxes (0 if they overlap) relative to the smaller vehicle size."""
    dx = max(0, max(a[0], b[0]) - min(a[2], b[2]))
    dy = max(0, max(a[1], b[1]) - min(a[3], b[3]))
    smaller = min((a[2] - a[0]) * (a[3] - a[1]), (b[2] - b[0]) * (b[3] - b[1]))
    return math.hypot(dx, dy) / math.sqrt(smaller) if smaller > 0 else float("inf")


class _Track:
    """Time series for one tracker id: parallel lists, ordered by time."""

    def __init__(self, track_id, label):
        self.id, self.label = track_id, label
        self.t, self.cx, self.cy, self.size, self.box = [], [], [], [], []

    def add(self, t, box):
        self.t.append(t)
        self.box.append(box)
        self.cx.append((box[0] + box[2]) / 2)
        self.cy.append((box[1] + box[3]) / 2)
        self.size.append(math.sqrt(max(1.0, (box[2] - box[0]) * (box[3] - box[1]))))

    def speed(self, t0, t1):
        """Mean speed (body lengths/s) over [t0, t1], or None if fewer than 2 points."""
        pts = [i for i, t in enumerate(self.t) if t0 <= t <= t1]
        if len(pts) < 2:
            return None
        path = sum(math.hypot(self.cx[b] - self.cx[a], self.cy[b] - self.cy[a])
                   for a, b in zip(pts, pts[1:]))
        dt = self.t[pts[-1]] - self.t[pts[0]]
        size = sum(self.size[i] for i in pts) / len(pts)
        return path / (size * dt) if dt > 0 else None

    def heading(self, t0, t1):
        """Direction of net movement over [t0, t1] in degrees, or None if it barely moved."""
        pts = [i for i, t in enumerate(self.t) if t0 <= t <= t1]
        if len(pts) < 2:
            return None
        a, b = pts[0], pts[-1]
        dx, dy = self.cx[b] - self.cx[a], self.cy[b] - self.cy[a]
        size = sum(self.size[i] for i in pts) / len(pts)
        if math.hypot(dx, dy) < 0.3 * size:
            return None
        return math.degrees(math.atan2(dy, dx))

    def at(self, t):
        i = min(range(len(self.t)), key=lambda k: abs(self.t[k] - t))
        return i


def _angle_diff(a: float, b: float) -> float:
    d = abs(a - b) % 360
    return 360 - d if d > 180 else d


def build_tracks(frames: list[dict]) -> dict:
    tracks: dict = {}
    for fr in frames:
        for tid, label, _conf, x1, y1, x2, y2 in fr["b"]:
            tr = tracks.get(tid)
            if tr is None:
                tr = tracks[tid] = _Track(tid, label)
            tr.add(fr["t"], (x1, y1, x2, y2))
    return tracks


def find_candidates(tracks_data: dict, params: CollisionParams = CollisionParams()) -> list[Candidate]:
    """Score every contact between two tracked vehicles and return merged candidates."""
    meta, frames = tracks_data["meta"], tracks_data["frames"]
    tracks = build_tracks(frames)
    width, height = meta["width"], meta["height"]
    duration = meta["duration_seconds"]
    p = params

    # 1. contact episodes per pair of track ids: [t_first, t_last, max_overlap, touched]
    episodes: dict = {}
    for fr in frames:
        boxes = [b for b in fr["b"] if b[1] in COLLISION_LABELS]
        for i in range(len(boxes)):
            for j in range(i + 1, len(boxes)):
                ov = _overlap_ratio(boxes[i][3:7], boxes[j][3:7])
                touched = ov >= p.overlap_min
                if not touched and _gap_ratio(boxes[i][3:7], boxes[j][3:7]) > p.near_gap:
                    continue
                key = tuple(sorted((boxes[i][0], boxes[j][0])))
                eps = episodes.setdefault(key, [])
                if eps and fr["t"] - eps[-1][1] <= p.contact_gap_s:
                    eps[-1][1] = fr["t"]
                    eps[-1][2] = max(eps[-1][2], ov)
                    eps[-1][3] = eps[-1][3] or touched
                else:
                    eps.append([fr["t"], fr["t"], ov, touched])

    # 2. score each episode
    scored: list[Candidate] = []
    for (ida, idb), eps in episodes.items():
        a, b = tracks[ida], tracks[idb]
        for t0, t_last, max_ov, touched in eps:
            sig = _signals(a, b, t0, max_ov, touched, width, height, duration, p)
            change = max(sig["decel"], sig["heading"])
            # contact alone is never enough; boxes that only came close need stronger evidence
            gate = change >= 0.3 if touched else (change >= p.near_only_min_signal
                                                  or sig["vanished"] == 1.0)
            score = sum(p.weights[k] * sig[k] for k in p.weights)
            if not gate or score < p.score_threshold:
                continue
            involved = []
            for tr in (a, b):
                k = tr.at(t0)
                involved.append({
                    "track_id": tr.id, "label": tr.label, "box": list(tr.box[k]),
                    "speed_before": _round(tr.speed(t0 - p.pre_window_s, t0)),
                    "speed_after": _round(tr.speed(t0 + p.post_start_s, t0 + p.post_end_s)),
                })
            scored.append(Candidate(
                t_impact=round(t0, 3), rule_score=round(score, 3),
                signals={k: round(v, 3) for k, v in sig.items()},
                track_ids=[ida, idb], involved=involved,
                window_start=round(max(0.0, t0 - p.pre_window_s), 3),
                window_end=round(min(duration, t_last + p.post_end_s), 3)))
    return _merge(scored, p)


def _round(v):
    return None if v is None else round(v, 3)


def _signals(a: _Track, b: _Track, t0, max_ov, touched, width, height, duration, p) -> dict:
    pre = (t0 - p.pre_window_s, t0)
    pre_speed = (t0 - p.pre_speed_window_s, t0)
    post = (t0 + p.post_start_s, t0 + p.post_end_s)
    post_long = (t0 + p.post_start_s, t0 + p.stopped_end_s)

    decel = heading = stopped = vanished = 0.0
    for tr in (a, b):
        v_pre, v_post = tr.speed(*pre_speed), tr.speed(*post)
        if v_pre is None or v_pre < p.min_moving_speed:
            continue  # it was not moving before contact: nothing to "suddenly change"
        if v_post is not None:
            decel = max(decel, _clip01(((v_pre - v_post) / v_pre - 0.3) / 0.5))
            v_long = tr.speed(*post_long)
            if v_long is not None and v_long < p.stopped_speed:
                stopped = 1.0
        h_pre, h_post = tr.heading(*pre), tr.heading(*post)
        if h_pre is not None and h_post is not None:
            heading = max(heading, _clip01((_angle_diff(h_pre, h_post) - 25) / 65))
        # track ends right after contact, not at the edge of the picture, not at video end
        end_t = tr.t[-1]
        if t0 <= end_t <= t0 + 1.5 and end_t < duration - 2.0:
            x1, y1, x2, y2 = tr.box[-1]
            mx, my = p.border_margin * width, p.border_margin * height
            if mx < x1 and x2 < width - mx and my < y1 and y2 < height - my:
                vanished = 1.0

    # closing: were the two centres getting closer just before contact?
    k_now, k_before = a.at(t0), a.at(t0 - 1.0)
    j_now, j_before = b.at(t0), b.at(t0 - 1.0)
    d_now = math.hypot(a.cx[k_now] - b.cx[j_now], a.cy[k_now] - b.cy[j_now])
    d_before = math.hypot(a.cx[k_before] - b.cx[j_before], a.cy[k_before] - b.cy[j_before])
    size = (a.size[k_now] + b.size[j_now]) / 2
    dt = max(0.2, a.t[k_now] - a.t[k_before])
    closing = _clip01(((d_before - d_now) / size / dt))

    overlap = _clip01(max_ov / 0.4) if touched else 0.5  # near contact: partial credit
    return {"overlap": overlap, "closing": closing, "decel": decel,
            "heading": heading, "stopped": stopped, "vanished": vanished}


def _merge(cands: list[Candidate], p: CollisionParams) -> list[Candidate]:
    """One real crash produces several contact episodes; keep the strongest per event."""
    merged: list[Candidate] = []
    for c in sorted(cands, key=lambda c: c.t_impact):
        for m in merged:
            if (abs(c.t_impact - m.t_impact) <= p.merge_window_s
                    and (set(c.track_ids) & set(m.track_ids)
                         or abs(c.t_impact - m.t_impact) <= 2.0)):
                if c.rule_score > m.rule_score:
                    m.t_impact, m.rule_score, m.signals, m.involved = (
                        c.t_impact, c.rule_score, c.signals, c.involved)
                m.track_ids = sorted(set(m.track_ids) | set(c.track_ids))
                m.window_start = min(m.window_start, c.window_start)
                m.window_end = max(m.window_end, c.window_end)
                break
        else:
            merged.append(c)
    return merged
