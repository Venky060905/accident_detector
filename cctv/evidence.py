"""Phase 4: combine independent evidence into events and decide the level.

Rules (the approved design):
  * "primary" families can start an event: collision, fall, person_vehicle, overturn.
  * "abnormal_stop" is supporting only: it is listed and nudges confidence, but it can never
    create an event or raise a level. "Every sudden stop is an accident" is false.
  * The video classifier is a vote, not an event source.
  * possible = at least one primary signal.
    likely   = two DIFFERENT primary families agree (close in time and place) OR one primary
               signal plus the classifier at/above its threshold.
  * Nothing is ever "confirmed", and a single signal never gets beyond "possible".
"""

from cctv.collision import Candidate, build_tracks
from cctv.signals import _gap_ratio

PRIMARY_FAMILIES = ("collision", "fall", "person_vehicle", "overturn")
SUPPORTING_FAMILIES = ("abnormal_stop",)
POSSIBLE_CAP = 0.60
CLUSTER_WINDOW_S = 5.0
CLUSTER_GAP_BL = 2.0      # evidence this close (body lengths) and this close in time belongs together


def from_candidate(c: Candidate) -> dict:
    return {"family": "collision", "kind": "vehicle_collision", "t": c.t_impact,
            "strength": c.rule_score, "track_ids": list(c.track_ids), "involved": c.involved,
            "signals": c.signals}


def _union_box(ev: dict):
    boxes = [v["box"] for v in ev["involved"]]
    return [min(b[0] for b in boxes), min(b[1] for b in boxes),
            max(b[2] for b in boxes), max(b[3] for b in boxes)] if boxes else None


def _close(a: dict, b: dict) -> bool:
    if abs(a["t"] - b["t"]) > CLUSTER_WINDOW_S:
        return False
    if set(a["track_ids"]) & set(b["track_ids"]):
        return True
    ba, bb = _union_box(a), _union_box(b)
    return bool(ba and bb and _gap_ratio(ba, bb) <= CLUSTER_GAP_BL)


def cluster(evidence: list[dict]) -> list[list[dict]]:
    """Single-linkage clusters; a cluster without a primary item is dropped."""
    groups: list[list[dict]] = []
    for ev in sorted(evidence, key=lambda e: e["t"]):
        hit = [g for g in groups if any(_close(ev, o) for o in g)]
        if not hit:
            groups.append([ev])
            continue
        hit[0].append(ev)
        for extra in hit[1:]:          # the new item bridges two groups
            hit[0].extend(extra)
            groups.remove(extra)
    return [g for g in groups if any(e["family"] in PRIMARY_FAMILIES for e in g)]


def decide(families: dict, clf_score: float | None, clf_threshold: float,
           supporting: int = 0) -> tuple[str, float]:
    """families: primary family -> strongest strength. Returns (level, confidence)."""
    ranked = sorted(families.values(), reverse=True)
    top = ranked[0]
    others = ranked[1:]
    clf_agrees = clf_score is not None and clf_score >= clf_threshold
    if len(ranked) >= 2 or clf_agrees:
        extra = others + ([clf_score] if clf_agrees else [])
        conf = 0.5 * top + 0.5 * (sum(extra) / len(extra))
        return "likely", round(min(1.0, conf + 0.03 * supporting), 3)
    return "possible", round(min(POSSIBLE_CAP, 0.6 * top + 0.02 * supporting), 3)


def build_events(groups: list[list[dict]], duration: float, padding: float) -> list[dict]:
    events = []
    for g in groups:
        prim = [e for e in g if e["family"] in PRIMARY_FAMILIES]
        lead = max(prim, key=lambda e: e["strength"])
        families: dict = {}
        for e in prim:
            families[e["family"]] = max(families.get(e["family"], 0.0), e["strength"])
        ids = sorted({i for e in g for i in e["track_ids"]})
        involved, seen = [], set()
        for e in sorted(g, key=lambda e: -e["strength"]):
            for v in e["involved"]:
                if v["track_id"] not in seen:
                    seen.add(v["track_id"])
                    involved.append(v)
        events.append({
            "timestamp_seconds": lead["t"], "lead": lead, "families": families,
            "supporting": [e for e in g if e["family"] in SUPPORTING_FAMILIES],
            "evidence": g, "track_ids": ids, "involved": involved,
            "segment": {"start_seconds": round(max(0.0, lead["t"] - padding), 3),
                        "end_seconds": round(min(duration, lead["t"] + padding), 3)},
        })
    return events
