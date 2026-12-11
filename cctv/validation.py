"""Upload validation: extension, file signature, then OpenCV readability."""

from pathlib import Path

from cctv.config import ALLOWED_EXTENSIONS
from cctv.video_info import UnreadableVideoError, VideoInfo, read_video_info

# Atom types that may legally open an MP4/MOV file.
_ISO_FIRST_ATOMS = {b"ftyp", b"moov", b"mdat", b"free", b"skip", b"wide", b"pnot"}


class ValidationError(ValueError):
    """The upload is not an acceptable video. Message is safe to show the user."""


def extension_of(filename: str) -> str:
    return Path(filename).suffix.lower()


def check_extension(filename: str) -> str:
    ext = extension_of(filename)
    if ext not in ALLOWED_EXTENSIONS:
        allowed = ", ".join(sorted(e.lstrip(".").upper() for e in ALLOWED_EXTENSIONS))
        raise ValidationError(f"Unsupported file type '{ext or 'none'}'. Allowed: {allowed}.")
    return ext


def check_signature(path: Path, ext: str) -> None:
    """Make sure the content matches the extension (a renamed .txt must fail)."""
    with path.open("rb") as f:
        head = f.read(12)
    if len(head) < 12:
        raise ValidationError("The file is empty or too small to be a video.")
    if ext == ".avi":
        if not (head[:4] == b"RIFF" and head[8:12] == b"AVI "):
            raise ValidationError("The file content is not a valid AVI video.")
    else:  # .mp4 / .mov
        if head[4:8] not in _ISO_FIRST_ATOMS:
            raise ValidationError(f"The file content is not a valid {ext[1:].upper()} video.")


def validate_video_file(path: Path, filename: str) -> tuple[str, VideoInfo]:
    """Return (extension, info) or raise ValidationError."""
    ext = check_extension(filename)
    check_signature(path, ext)
    try:
        info = read_video_info(path)
    except UnreadableVideoError as exc:
        raise ValidationError(str(exc)) from exc
    return ext, info
