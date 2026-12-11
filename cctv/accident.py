"""Phase 4 pipeline: tracking pass -> collision candidates -> classifier second opinion -> events.

Honesty rules built in:
  * An event exists only if the collision-motion stage found a contact plus a sudden change
    of motion. The classifier can raise confidence but cannot create events on its own.
  * "likely" needs BOTH stages to agree. Rule-only events are "possible" and are capped,
    never reported as confirmed. Nothing here is confirmed by a human.
  * Confidence values are heuristic scores in [0, 1], not calibrated probabilities.
No clip is cut here; the time range and the location (or why it is uncertain) are reported.
Drawing the circle is the separate step in highlight.py.
"""

import json
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from cctv import pose, signals, tracking
from cctv.classifier import AccidentClassifier, ClassifierError
from cctv.collision import CollisionParams, build_tracks, find_candidates
from cctv.evidence import (PRIMARY_FAMILIES, SUPPORTING_FAMILIES, build_events, cluster, decide,
                           from_candidate)
from cctv.signals import SignalParams
from cctv.detector import DetectionError, VehicleDetector
from cctv.localize import localize_event

ACCIDENT_SUFFIX = ".accident.json"
from cctv.evidence import POSSIBLE_CAP  # noqa: E402,F401  (a single-signal event never looks more certain)
CLASSIFIER_HALF_WINDOW_S = 1.5
NOTES = [
    "Scores are heuristic, uncalibrated values in [0,1], not probabilities.",
    "Several independent signals are combined: vehicle collision, fall / rider separation, "
    "person hit by a vehicle and (experimental) vehicle overturn. 'abnormal stop' is only "
    "supporting evidence. No single signal is ever enough for 'likely'.",
    "'possible' = one signal family saw something; 'likely' = two different families agree, or one "
    "family plus the video classifier. Nothing here is confirmed by a human.",
    "The pretrained classifier has no published metrics or training data and has not been "
    "validated on this footage; its threshold is a placeholder.",
    "Only the scenarios that were tested on real footage may be called supported (see the "
    "evaluation report). Crashes into road infrastructure are not detectable by these signals.",
    "Shape cues use bounding boxes only: sitting, crouching or bending people can look like falls.",
    "The accident location is taken from the tracked boxes of the objects the analysis blamed. "
    "If that attribution is wrong, so is the location; if the location is unreliable no circle is drawn.",
]


def level_for(rule: float, clf: float | None, rule_thr: float, clf_thr: float) -> tuple[str, float]:
    """Collision-only special case of evidence.decide(); kept for the original Phase 4 tests."""
    return decide({"collision": rule}, clf, clf_thr)


def run_accident_analysis(
    record: dict,
    upload_dir: Path,
    tracks_dir: Path,
    tracker_factory: Callable[[], VehicleDetector],
    classifier_factory: Callable[[], AccidentClassifier] | None,
    *,
    sample_fps: float,
    track_conf: float,
    collision_params: CollisionParams,
    classifier_threshold: float,
    segment_padding: float = 10.0,
    signal_params: SignalParams = SignalParams(),
    pose_factory: Callable | None = None,
    on_stage: Callable | None = None,
) -> dict:
    video_id = record["id"]
    video_path = upload_dir / record["stored_name"]
    started = time.perf_counter()
    summary: dict = {
        "video_id": video_id, "filename": record["original_name"], "status": "failed",
        "error": None, "accident_detected": False, "possible_accident": False,
        "events": [], "notes": NOTES,
        "parameters": {"sample_fps": sample_fps, "track_confidence": track_conf,
                       "rule_threshold": collision_params.score_threshold,
                       "classifier_threshold": classifier_threshold},
    }
    try:
        # 1. tracks: reuse a saved pass if it was made with the same settings
        tracks_path = tracks_dir / f"{video_id}.tracks.json"
        tracks = tracking.load_tracks(tracks_path)
        reused = bool(tracks and tracks["meta"]["sample_fps"] == sample_fps
                      and tracks["meta"]["confidence"] == track_conf)
        stage = on_stage or (lambda *_: None)
        if not reused:
            stage("processing", 0.0)
            tracks = tracking.track_video(video_path, tracker_factory(), sample_fps,
                                          progress=lambda f: stage("processing", f))
            tracking.save_tracks(tracks_path, tracks)
        summary["tracks_reused"] = reused
        summary["tracking"] = tracks["meta"]
        duration = tracks["meta"]["duration_seconds"]

        stage("detecting", None)
        # 2. independent evidence signals, all computed from the saved tracks
        track_objs = build_tracks(tracks["frames"])
        evidence = [from_candidate(c) for c in find_candidates(tracks, collision_params)]
        evidence += signals.find_falls(track_objs, tracks["meta"], signal_params)
        evidence += signals.find_person_vehicle(track_objs, tracks["frames"], tracks["meta"], signal_params)
        evidence += signals.find_overturns(track_objs, tracks["meta"], signal_params)
        evidence += signals.find_abnormal_stops(track_objs, tracks["meta"], signal_params)
        summary["evidence_counts"] = {f: sum(e["family"] == f for e in evidence)
                                      for f in PRIMARY_FAMILIES + SUPPORTING_FAMILIES}
        groups = cluster(evidence)

        # 2b. optional pose refinement of person-based evidence (flagged persons only)
        pose_info = {"name": None, "error": None, "checked": 0}
        if pose_factory is not None and any(e.get("person_box") for g in groups for e in g):
            try:
                checker = pose_factory()
                pose_info["name"] = checker.name
                for g in groups:
                    for e in g:
                        if e.get("person_box"):
                            res = pose.check_person(video_path, checker, e["t"], e["person_box"])
                            e["pose"] = res
                            pose_info["checked"] += 1
                            if res["verdict"] == "lying":
                                e["strength"] = round(min(1.0, e["strength"] + 0.10), 3)
                            elif res["verdict"] == "upright":
                                e["strength"] = round(e["strength"] * 0.5, 3)
            except pose.PoseError as exc:
                pose_info["error"] = str(exc)
            # a veto can remove an event's only primary signal
            groups = [g for g in ([e for e in g if not (e["family"] in PRIMARY_FAMILIES and e["strength"] < 0.5)]
                                  for g in groups) if any(e["family"] in PRIMARY_FAMILIES for e in g)]
        summary["pose"] = pose_info
        candidates = build_events(groups, duration, segment_padding)

        # 3. second opinion on each event window (a vote, never an event source)
        classifier, classifier_error = None, None
        if candidates and classifier_factory is not None:
            try:
                classifier = classifier_factory()
            except ClassifierError as exc:
                classifier_error = str(exc)
        elif candidates:
            classifier_error = "Classifier is not configured."
        if classifier:
            summary["classifier"] = {"name": classifier.name, "device": classifier.device}
        elif not candidates:  # nothing to double-check, so the model was never loaded
            summary["classifier"] = {"name": None, "error": None, "note": "not needed: no candidate events"}
        else:
            summary["classifier"] = {"name": None, "error": classifier_error}

        events = []
        for c in candidates:
            t0 = c["timestamp_seconds"]
            clf_score, clf_error = None, None
            if classifier is not None:
                try:
                    clf_score = round(classifier.score_window(
                        video_path, t0 - CLASSIFIER_HALF_WINDOW_S, t0 + CLASSIFIER_HALF_WINDOW_S), 4)
                except ClassifierError as exc:
                    clf_error = str(exc)
            level, confidence = decide(c["families"], clf_score, classifier_threshold, len(c["supporting"]))
            lead = c["lead"]
            event = {
                "level": level,  # "likely" or "possible"; never "confirmed"
                "timestamp_seconds": t0,
                "timestamp": _hms(t0),
                "kind": lead["kind"],
                "families": sorted(c["families"]),
                "confidence": confidence,
                "rule_score": lead["strength"],   # strongest motion/geometry signal
                "classifier_score": clf_score,
                "classifier_error": clf_error,
                "signals": lead["signals"],
                # reported time range only: no clip is cut in this phase
                "segment": c["segment"],
                "involved_vehicles": c["involved"],
                "track_ids": c["track_ids"],
                "evidence": [{k: v for k, v in e.items() if k not in ("involved", "person_box")}
                             for e in c["evidence"]],
            }
            event["location"] = localize_event(event, tracks)  # status ok | uncertain
            events.append(event)
        summary.update(
            status="completed", events=events,
            accident_detected=any(e["level"] == "likely" for e in events),
            possible_accident=any(e["level"] == "possible" for e in events),
        )
    except (DetectionError, ClassifierError, ValueError, OSError) as exc:
        summary["error"] = str(exc)
    summary["processed_at"] = datetime.now(timezone.utc).isoformat(timespec="seconds")
    summary["elapsed_seconds"] = round(time.perf_counter() - started, 2)
    (upload_dir / f"{video_id}{ACCIDENT_SUFFIX}").write_text(
        json.dumps(summary, indent=2), encoding="utf-8")
    return summary


def load_accident(upload_dir: Path, video_id: str) -> dict | None:
    path = upload_dir / f"{video_id}{ACCIDENT_SUFFIX}"
    return json.loads(path.read_text(encoding="utf-8")) if path.is_file() else None


def _hms(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"
