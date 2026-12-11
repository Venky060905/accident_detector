"""Phase 1: upload and inspect CCTV videos. No detection yet."""

from pathlib import Path

from flask import (Flask, abort, flash, jsonify, redirect, render_template, request, send_from_directory,
                   url_for)
from werkzeug.exceptions import RequestEntityTooLarge

from cctv import (accident, clips, collision, config, detection, detector, frames, highlight, job, pose,
                  storage)
from cctv.classifier import AccidentClassifier
from cctv.validation import ValidationError


def format_duration(seconds: float) -> str:
    s = int(round(seconds))
    return f"{s // 3600:02d}:{s % 3600 // 60:02d}:{s % 60:02d}"


def format_size(num_bytes: int) -> str:
    size = float(num_bytes)
    for unit in ("B", "KB", "MB", "GB"):
        if size < 1024 or unit == "GB":
            return f"{size:.0f} {unit}" if unit == "B" else f"{size:.1f} {unit}"
        size /= 1024
    return f"{size:.1f} GB"


def create_app(
    upload_dir: Path | None = None,
    frames_dir: Path | None = None,
    annotated_dir: Path | None = None,
    detector_factory=None,
    tracks_dir: Path | None = None,
    tracker_factory=None,
    classifier_factory=None,
    highlight_dir: Path | None = None,
    pose_factory=None,
    clips_dir: Path | None = None,
) -> Flask:
    app = Flask(__name__)
    app.config["UPLOAD_DIR"] = Path(upload_dir or config.UPLOAD_DIR)
    app.config["FRAMES_DIR"] = Path(frames_dir or config.FRAMES_DIR)
    app.config["ANNOTATED_DIR"] = Path(annotated_dir or config.ANNOTATED_DIR)

    def default_detector_factory():
        # Cached per process, so the model loads once, not per request or per frame.
        return detector.get_detector(config.YOLO_MODEL, config.MODELS_DIR, config.YOLO_DEVICE,
                                     config.YOLO_CONFIDENCE, config.YOLO_IMGSZ)

    app.config["DETECTOR_FACTORY"] = detector_factory or default_detector_factory
    app.config["TRACKS_DIR"] = Path(tracks_dir or config.TRACKS_DIR)
    app.config["HIGHLIGHT_DIR"] = Path(highlight_dir or config.HIGHLIGHT_DIR)
    app.config["CLIPS_DIR"] = Path(clips_dir or config.ACCIDENT_CLIPS_DIR)

    def default_tracker_factory():
        # A fresh instance per analysis: the tracker keeps state between frames of one video.
        return detector.VehicleDetector(config.YOLO_MODEL, config.MODELS_DIR, config.YOLO_DEVICE,
                                        config.TRACK_CONFIDENCE, config.YOLO_IMGSZ)

    classifier_cache: dict = {}

    def default_classifier_factory():
        if "c" not in classifier_cache:  # 133 MB model: load once per process
            classifier_cache["c"] = AccidentClassifier(config.CLASSIFIER_WEIGHTS, "cpu")
        return classifier_cache["c"]

    pose_cache: dict = {}

    def default_pose_factory():
        if "p" not in pose_cache:  # small model, loaded once, used only on flagged person crops
            pose_cache["p"] = pose.PoseChecker(config.POSE_MODEL, config.MODELS_DIR, "cpu")
        return pose_cache["p"]

    app.config["POSE_FACTORY"] = pose_factory or (default_pose_factory if config.POSE_ENABLED else None)
    app.config["TRACKER_FACTORY"] = tracker_factory or default_tracker_factory
    app.config["CLASSIFIER_FACTORY"] = classifier_factory or default_classifier_factory
    app.config["MAX_CONTENT_LENGTH"] = config.MAX_UPLOAD_BYTES
    app.config["SECRET_KEY"] = "phase1-flash-messages-only"  # no auth/sessions of value
    app.jinja_env.filters["duration"] = format_duration
    app.jinja_env.filters["filesize"] = format_size

    jobs = job.JobManager()
    app.config["JOBS"] = jobs

    def settings_list() -> list[dict]:
        """Read-only processing settings, taken from the backend configuration (never hardcoded)."""
        return [
            {"label": "YOLO model", "value": Path(config.YOLO_MODEL).stem},
            {"label": "Detection confidence", "value": f"{config.YOLO_CONFIDENCE:.2f}"},
            {"label": "Tracking FPS", "value": f"{config.TRACK_SAMPLE_FPS:g}"},
            {"label": "Frame extraction interval", "value": f"{config.FRAME_INTERVAL_SECONDS:g} seconds"},
            {"label": "Accident classifier threshold", "value": f"{config.CLASSIFIER_THRESHOLD:.2f}"},
        ]

    @app.get("/")
    def index():
        return render_template(
            "app.html", settings=settings_list(), formats=config.ALLOWED_EXTENSIONS_LABEL,
            max_upload=format_size(config.MAX_UPLOAD_BYTES))

    @app.get("/advanced")
    def advanced():
        """The original technical page (video list, frames, detection, diagnostics). Not linked
        from the simple interface; kept so nothing built in earlier phases is lost."""
        videos = storage.list_videos(app.config["UPLOAD_DIR"])
        return render_template("index.html", videos=videos, selected=None, config=config)

    # ---------------- simple interface API ----------------

    @app.get("/api/settings")
    def api_settings():
        return jsonify(settings_list())

    @app.post("/api/upload")
    def api_upload():
        file = request.files.get("video")
        if file is None:
            return jsonify(error="No file was sent."), 400
        try:
            record = storage.save_upload(app.config["UPLOAD_DIR"], file)
        except ValidationError as exc:
            return jsonify(error=str(exc)), 400
        return jsonify(id=record["id"], name=record["original_name"],
                       size_label=format_size(record["size_bytes"]),
                       duration_seconds=record.get("duration_seconds"))

    def run_pipeline(record: dict):
        """Existing pipeline, unchanged: accident analysis -> localisation -> accident clips."""
        vid = record["id"]
        upload, tracks_dir, clips_dir_ = app.config["UPLOAD_DIR"], app.config["TRACKS_DIR"], app.config["CLIPS_DIR"]

        def work(update):
            (upload / f"{vid}{clips.CLIPS_SUFFIX}").unlink(missing_ok=True)   # never show a stale result
            for old in clips_dir_.glob(f"{vid}_clip*.mp4") if clips_dir_.is_dir() else []:
                old.unlink(missing_ok=True)
            result = accident.run_accident_analysis(
                record, upload, tracks_dir, app.config["TRACKER_FACTORY"], app.config["CLASSIFIER_FACTORY"],
                sample_fps=config.TRACK_SAMPLE_FPS, track_conf=config.TRACK_CONFIDENCE,
                collision_params=collision.CollisionParams(score_threshold=config.RULE_THRESHOLD),
                classifier_threshold=config.CLASSIFIER_THRESHOLD,
                segment_padding=config.SEGMENT_PADDING_SECONDS,
                pose_factory=app.config["POSE_FACTORY"], on_stage=update)
            if result["status"] != "completed":
                raise job.JobFailed(f"The video could not be analysed: {result['error']}")
            if result["events"]:                       # nothing detected -> nothing to render
                update("rendering", 0.0)
            made = clips.run_clips(record, upload, tracks_dir, clips_dir_, progress=lambda f: update("rendering", f))
            if made["status"] != "completed":
                raise job.JobFailed(f"The accident clips could not be created: {made['error'] or 'unknown error'}")
        return work

    @app.post("/api/videos/<video_id>/detect")
    def api_detect(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            return jsonify(error="That video was not found. Please upload it again."), 404
        if not jobs.start(video_id, run_pipeline(record)):
            return jsonify(error="Another video is being processed. Please wait until it finishes."), 409
        return jsonify(started=True), 202

    @app.get("/api/videos/<video_id>/status")
    def api_status(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            return jsonify(error="That video was not found."), 404
        j = jobs.get(video_id)
        if j is None:
            return jsonify(state="idle", steps=[{"key": k, "label": l} for k, l in job.STAGES])
        out = {"state": j["state"], "stage": j["stage"], "progress": j["progress"], "error": j["error"],
               "steps": [{"key": k, "label": l} for k, l in job.STAGES]}
        if j["state"] == "completed":
            acc = accident.load_accident(app.config["UPLOAD_DIR"], video_id) or {}
            made = clips.load_clips(app.config["UPLOAD_DIR"], video_id) or {"clips": []}
            out["result"] = job.describe_result(acc, made, video_id, url_for)
        return jsonify(out)

    def clip_record(video_id: str, n: int):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        made = clips.load_clips(app.config["UPLOAD_DIR"], video_id) if record else None
        entry = next((c for c in (made or {}).get("clips", []) if c["index"] == n), None)
        if entry is None or not (app.config["CLIPS_DIR"] / entry["file"]).is_file():
            abort(404)
        return record, entry

    @app.get("/clips/<video_id>/<int:n>")
    def serve_clip(video_id: str, n: int):
        _, entry = clip_record(video_id, n)
        return send_from_directory(app.config["CLIPS_DIR"], entry["file"], conditional=True)

    @app.get("/clips/<video_id>/<int:n>/download")
    def download_clip(video_id: str, n: int):
        record, entry = clip_record(video_id, n)
        stem = Path(record["original_name"]).stem
        return send_from_directory(app.config["CLIPS_DIR"], entry["file"], as_attachment=True,
                                   download_name=f"{stem}-accident-{n}-at-{entry['accident_time'].replace(':', '-')}.mp4")

    @app.post("/upload")
    def upload():
        file = request.files.get("video")
        if file is None:
            flash("No file was sent.", "error")
            return redirect(url_for("index"))
        try:
            record = storage.save_upload(app.config["UPLOAD_DIR"], file)
        except ValidationError as exc:
            flash(str(exc), "error")
            return redirect(url_for("index"))
        flash(f"Uploaded {record['original_name']}.", "ok")
        return redirect(url_for("view_video", video_id=record["id"]))

    @app.get("/videos/<video_id>")
    def view_video(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        videos = storage.list_videos(app.config["UPLOAD_DIR"])
        summary = frames.load_summary(app.config["UPLOAD_DIR"], video_id)
        return render_template(
            "index.html", videos=videos, selected=record, config=config, summary=summary,
            detection=detection.load_detection(app.config["UPLOAD_DIR"], video_id),
            accident=accident.load_accident(app.config["UPLOAD_DIR"], video_id),
            highlight=highlight.load_highlight(app.config["UPLOAD_DIR"], video_id),
            highlight_ready=(app.config["HIGHLIGHT_DIR"] / f"{video_id}.mp4").is_file(),
        )

    @app.post("/videos/<video_id>/accident")
    def detect_accidents(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        # Synchronous for now; a long video makes this request wait (see README/limitations).
        result = accident.run_accident_analysis(
            record, app.config["UPLOAD_DIR"], app.config["TRACKS_DIR"],
            app.config["TRACKER_FACTORY"], app.config["CLASSIFIER_FACTORY"],
            sample_fps=config.TRACK_SAMPLE_FPS, track_conf=config.TRACK_CONFIDENCE,
            collision_params=collision.CollisionParams(score_threshold=config.RULE_THRESHOLD),
            classifier_threshold=config.CLASSIFIER_THRESHOLD,
            segment_padding=config.SEGMENT_PADDING_SECONDS,
            pose_factory=app.config["POSE_FACTORY"],
        )
        # a highlighted video made from an older analysis would now be misleading: drop it
        (app.config["HIGHLIGHT_DIR"] / f"{video_id}.mp4").unlink(missing_ok=True)
        (app.config["UPLOAD_DIR"] / f"{video_id}{highlight.HIGHLIGHT_SUFFIX}").unlink(missing_ok=True)
        if result["status"] != "completed":
            flash(f"Accident analysis failed: {result['error']}", "error")
        else:
            n = len(result["events"])
            flash(f"Accident analysis finished: {n} possible event(s) found." if n
                  else "Accident analysis finished: no accident events found.", "ok")
        return redirect(url_for("view_video", video_id=video_id))

    @app.post("/videos/<video_id>/highlight")
    def highlight_accidents(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        result = highlight.run_highlight(
            record, app.config["UPLOAD_DIR"], app.config["TRACKS_DIR"], app.config["HIGHLIGHT_DIR"],
            include_possible=request.form.get("include_possible") == "1",
            after_s=config.HIGHLIGHT_AFTER_SECONDS)
        if result["status"] != "completed":
            flash(f"Highlighting failed: {result['error']}", "error")
        elif result["circles_drawn"]:
            flash(f"Highlighted video created with {result['circles_drawn']} circle(s).", "ok")
        else:
            flash("No circle was drawn: no event was reliably localised (see the reasons below).", "ok")
        return redirect(url_for("view_video", video_id=video_id))

    @app.get("/highlighted/<video_id>")
    def serve_highlighted(video_id: str):
        if not storage.is_valid_id(video_id):
            abort(404)
        return send_from_directory(app.config["HIGHLIGHT_DIR"], f"{video_id}.mp4", conditional=True)

    @app.post("/videos/<video_id>/detect")
    def detect_vehicles(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        existing = frames.load_summary(app.config["UPLOAD_DIR"], video_id)
        interval = existing["interval_seconds"] if existing else config.FRAME_INTERVAL_SECONDS
        # Synchronous for now, like Phase 2; the first run also loads the model.
        result = detection.run_detection(
            record, app.config["UPLOAD_DIR"], app.config["FRAMES_DIR"],
            app.config["ANNOTATED_DIR"], app.config["DETECTOR_FACTORY"], interval,
        )
        if result["status"] == "completed":
            flash(f"Analysed {result['frames_analyzed']} frames: "
                  f"{result['total_detections']} vehicle detections.", "ok")
        else:
            flash(f"Vehicle detection failed: {result['error']}", "error")
        return redirect(url_for("view_video", video_id=video_id))

    @app.get("/annotated/<video_id>/<name>")
    def serve_annotated(video_id: str, name: str):
        if not storage.is_valid_id(video_id) or not frames.FRAME_NAME_RE.match(name):
            abort(404)
        return send_from_directory(app.config["ANNOTATED_DIR"] / video_id, name)

    @app.post("/videos/<video_id>/process")
    def process(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        try:
            interval = float(request.form.get("interval") or config.FRAME_INTERVAL_SECONDS)
        except ValueError:
            interval = 0
        if not 0 < interval <= 3600:
            flash("Frame interval must be between 0 and 3600 seconds.", "error")
            return redirect(url_for("view_video", video_id=video_id))
        # Synchronous on purpose for now: simple, and fine for the first phases.
        summary = frames.process_video(
            record, app.config["UPLOAD_DIR"], app.config["FRAMES_DIR"], interval
        )
        if summary["status"] == "completed":
            flash(f"Extracted {summary['frames_extracted']} frames.", "ok")
        else:
            flash(f"Processing failed: {summary['error']}", "error")
        return redirect(url_for("view_video", video_id=video_id))

    @app.get("/frames/<video_id>/<name>")
    def serve_frame(video_id: str, name: str):
        if not storage.is_valid_id(video_id) or not frames.FRAME_NAME_RE.match(name):
            abort(404)
        return send_from_directory(app.config["FRAMES_DIR"] / video_id, name)

    @app.get("/files/<video_id>")
    def serve_file(video_id: str):
        record = storage.get_video(app.config["UPLOAD_DIR"], video_id)
        if record is None:
            abort(404)
        # conditional=True enables HTTP range requests so the player can seek.
        return send_from_directory(
            app.config["UPLOAD_DIR"], record["stored_name"], conditional=True
        )

    @app.errorhandler(RequestEntityTooLarge)
    def too_large(_):
        if request.path.startswith("/api/"):
            return jsonify(error=f"File is too large (limit {format_size(config.MAX_UPLOAD_BYTES)})."), 413
        flash(f"File is too large (limit {format_size(config.MAX_UPLOAD_BYTES)}).", "error")
        return redirect(url_for("index"))

    return app


app = create_app()

if __name__ == "__main__":
    app.run(host="127.0.0.1", port=8000, debug=False)
