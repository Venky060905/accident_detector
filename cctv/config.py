"""Central settings. Override with environment variables if needed."""

import os
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

STORAGE_DIR = Path(os.environ.get("CCTV_STORAGE_DIR", BASE_DIR / "storage"))
UPLOAD_DIR = Path(os.environ.get("CCTV_UPLOAD_DIR", STORAGE_DIR / "uploads"))
FRAMES_DIR = Path(os.environ.get("CCTV_FRAMES_DIR", STORAGE_DIR / "frames"))
ANNOTATED_DIR = Path(os.environ.get("CCTV_ANNOTATED_DIR", STORAGE_DIR / "annotated_frames"))
TRACKS_DIR = Path(os.environ.get("CCTV_TRACKS_DIR", STORAGE_DIR / "tracks"))
ACCIDENT_CLIPS_DIR = Path(os.environ.get("CCTV_CLIPS_DIR", STORAGE_DIR / "accident_clips"))  # the result clips
HIGHLIGHT_DIR = Path(os.environ.get("CCTV_HIGHLIGHT_DIR", STORAGE_DIR / "highlighted"))

# Phase 2: seconds between extracted frames.
FRAME_INTERVAL_SECONDS = 5.0

TEMP_DIR_NAME = ".tmp"

ALLOWED_EXTENSIONS = {".mp4", ".avi", ".mov"}

# CCTV recordings are large; default cap is 10 GB.
MAX_UPLOAD_BYTES = int(float(os.environ.get("CCTV_MAX_UPLOAD_GB", "10")) * 1024**3)

# Browsers can play these natively; AVI usually needs a download/other player.
BROWSER_PLAYABLE = {".mp4", ".mov"}

# Phase 3: vehicle detection (pretrained COCO weights; downloaded on first use).
MODELS_DIR = Path(os.environ.get("CCTV_MODELS_DIR", BASE_DIR / "models"))
YOLO_MODEL = os.environ.get("CCTV_YOLO_MODEL", "yolo11n.pt")
YOLO_CONFIDENCE = float(os.environ.get("CCTV_YOLO_CONF", "0.40"))
# "auto" = CUDA if available else CPU. Or "cpu", "cuda", "cuda:0".
YOLO_DEVICE = os.environ.get("CCTV_YOLO_DEVICE", "auto")
YOLO_IMGSZ = int(os.environ.get("CCTV_YOLO_IMGSZ", "640"))

# Phase 4: accident detection (two stages: collision scoring on tracks, then a clip classifier).
TRACK_SAMPLE_FPS = float(os.environ.get("CCTV_TRACK_FPS", "5"))     # frames analysed per second
TRACK_CONFIDENCE = float(os.environ.get("CCTV_TRACK_CONF", "0.30"))  # lower than detection: tracker needs weak boxes
CLASSIFIER_WEIGHTS = Path(os.environ.get("CCTV_CLASSIFIER_WEIGHTS", MODELS_DIR / "crash_detector_3dresnet_jit.pt"))
RULE_THRESHOLD = float(os.environ.get("CCTV_RULE_THRESHOLD", "0.50"))
# UNCALIBRATED placeholder: the pretrained classifier has no published metrics and has not
# been validated on our footage yet. Tune this on real accident / normal clips.
CLASSIFIER_THRESHOLD = float(os.environ.get("CCTV_CLASSIFIER_THRESHOLD", "0.70"))
SEGMENT_PADDING_SECONDS = 10.0  # reported time range around an event (no clip is cut in this phase)

# Phase 5: how long (seconds) the circle stays on after the impact
HIGHLIGHT_AFTER_SECONDS = 6.0

# Phase 4: optional pose check on flagged person crops only (downloads a ~6 MB model once)
POSE_MODEL = "yolo11n-pose.pt"
POSE_ENABLED = os.environ.get("CCTV_POSE", "1") != "0"

ALLOWED_EXTENSIONS_LABEL = "MP4, AVI, MOV"
