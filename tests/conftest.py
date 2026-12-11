import cv2
import numpy as np
import pytest

from app import create_app


def make_video(path, fourcc="mp4v", frames=30, fps=10, size=(160, 120)):
    """Write a small real video so tests exercise OpenCV for real."""
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*fourcc), fps, size)
    assert writer.isOpened(), f"cannot write {path.suffix} with {fourcc} on this machine"
    for i in range(frames):
        frame = np.full((size[1], size[0], 3), (i * 8) % 255, dtype=np.uint8)
        writer.write(frame)
    writer.release()
    return path


@pytest.fixture()
def upload_dir(tmp_path):
    return tmp_path / "uploads"


@pytest.fixture()
def frames_dir(tmp_path):
    return tmp_path / "frames"


@pytest.fixture()
def client(upload_dir, frames_dir):
    app = create_app(upload_dir, frames_dir)
    app.config["TESTING"] = True
    return app.test_client()


@pytest.fixture()
def mp4(tmp_path):
    return make_video(tmp_path / "clip.mp4")


@pytest.fixture()
def avi(tmp_path):
    return make_video(tmp_path / "clip.avi", fourcc="MJPG")
