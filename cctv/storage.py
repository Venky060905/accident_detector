"""Stores validated videos on disk. One UUID-named video file plus a small JSON sidecar."""

import json
import re
import uuid
from datetime import datetime, timezone
from pathlib import Path

from werkzeug.datastructures import FileStorage

from cctv.config import TEMP_DIR_NAME
from cctv.validation import ValidationError, extension_of, validate_video_file

_ID_RE = re.compile(r"^[0-9a-f]{32}$")


def _temp_dir(upload_dir: Path) -> Path:
    d = upload_dir / TEMP_DIR_NAME
    d.mkdir(parents=True, exist_ok=True)
    return d


def is_valid_id(video_id: str) -> bool:
    return bool(_ID_RE.match(video_id))


def save_upload(upload_dir: Path, file: FileStorage) -> dict:
    """Stream the upload to disk, validate it, and keep it only if valid.

    The file is never read into memory: FileStorage.save copies in chunks.
    Raises ValidationError (and leaves nothing behind) for a bad upload.
    """
    original_name = (file.filename or "").strip()
    if not original_name:
        raise ValidationError("No file was selected.")
    upload_dir.mkdir(parents=True, exist_ok=True)

    video_id = uuid.uuid4().hex
    ext = extension_of(original_name)
    temp_path = _temp_dir(upload_dir) / f"{video_id}{ext}.part"
    try:
        file.save(temp_path)
        ext, info = validate_video_file(temp_path, original_name)
        final_path = upload_dir / f"{video_id}{ext}"
        temp_path.replace(final_path)
    except BaseException:
        temp_path.unlink(missing_ok=True)
        raise

    record = {
        "id": video_id,
        "original_name": Path(original_name).name,
        "stored_name": final_path.name,
        "extension": ext,
        "size_bytes": final_path.stat().st_size,
        "uploaded_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        **info.as_dict(),
    }
    (upload_dir / f"{video_id}.json").write_text(json.dumps(record, indent=2), encoding="utf-8")
    return record


def get_video(upload_dir: Path, video_id: str) -> dict | None:
    if not is_valid_id(video_id):
        return None
    meta = upload_dir / f"{video_id}.json"
    if not meta.is_file():
        return None
    record = json.loads(meta.read_text(encoding="utf-8"))
    return record if (upload_dir / record["stored_name"]).is_file() else None


def list_videos(upload_dir: Path) -> list[dict]:
    if not upload_dir.is_dir():
        return []
    records = []
    for meta in upload_dir.glob("*.json"):
        if is_valid_id(meta.stem):
            record = get_video(upload_dir, meta.stem)
            if record:
                records.append(record)
    return sorted(records, key=lambda r: r["uploaded_at"], reverse=True)
