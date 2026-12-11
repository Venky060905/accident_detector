import json
import re

from cctv import storage


def post(client, path, name=None):
    with open(path, "rb") as f:
        return client.post(
            "/upload",
            data={"video": (f, name or path.name)},
            content_type="multipart/form-data",
            follow_redirects=False,
        )


def stored_files(upload_dir):
    return sorted(p.name for p in upload_dir.iterdir() if p.is_file())


def test_index_loads_empty(client):
    r = client.get("/advanced")  # the technical page (video list) moved off the simple home page
    assert r.status_code == 200
    assert b"No videos uploaded yet" in r.data


def test_upload_mp4_is_stored_with_info(client, mp4, upload_dir):
    r = post(client, mp4)
    assert r.status_code == 302
    video_id = re.search(r"/videos/([0-9a-f]{32})", r.headers["Location"]).group(1)

    files = stored_files(upload_dir)
    assert f"{video_id}.mp4" in files and f"{video_id}.json" in files
    meta = json.loads((upload_dir / f"{video_id}.json").read_text())
    assert (meta["width"], meta["height"]) == (160, 120)
    assert meta["frame_count"] == 30 and meta["fps"] == 10
    assert meta["original_name"] == "clip.mp4"


def test_upload_avi_is_accepted(client, avi, upload_dir):
    assert post(client, avi).status_code == 302
    assert any(n.endswith(".avi") for n in stored_files(upload_dir))


def test_detail_page_shows_info_and_player(client, mp4):
    loc = post(client, mp4).headers["Location"]
    page = client.get(loc).data.decode()
    assert "160 x 120" in page and "<video" in page and "00:00:03" in page


def test_uploaded_file_is_served_with_range_support(client, mp4):
    video_id = re.search(r"([0-9a-f]{32})", post(client, mp4).headers["Location"]).group(1)
    full = client.get(f"/files/{video_id}")
    assert full.status_code == 200 and len(full.data) == mp4.stat().st_size
    part = client.get(f"/files/{video_id}", headers={"Range": "bytes=0-99"})
    assert part.status_code == 206 and len(part.data) == 100


def test_wrong_extension_is_rejected(client, tmp_path, upload_dir):
    bad = tmp_path / "notes.txt"
    bad.write_text("hello")
    r = client.get(post(client, bad).headers["Location"])
    assert b"Unsupported file type" in r.data
    assert stored_files(upload_dir) == []


def test_fake_video_with_valid_extension_is_rejected(client, tmp_path, upload_dir):
    fake = tmp_path / "fake.mp4"
    fake.write_bytes(b"this is definitely not a video file at all")
    page = client.get(post(client, fake).headers["Location"]).data
    assert b"not a valid MP4" in page
    assert not any(p.suffix == ".mp4" for p in upload_dir.rglob("*"))


def test_avi_extension_with_mp4_content_is_rejected(client, mp4, upload_dir):
    page = client.get(post(client, mp4, name="renamed.avi").headers["Location"]).data
    assert b"not a valid AVI" in page
    assert stored_files(upload_dir) == []


def test_truncated_video_is_rejected_and_cleaned_up(client, mp4, tmp_path, upload_dir):
    cut = tmp_path / "cut.mp4"
    cut.write_bytes(mp4.read_bytes()[:40])
    page = client.get(post(client, cut).headers["Location"]).data
    assert b"alert" in page
    assert stored_files(upload_dir) == []
    assert list((upload_dir / ".tmp").glob("*")) == []


def test_empty_file_is_rejected(client, tmp_path):
    empty = tmp_path / "empty.mov"
    empty.write_bytes(b"")
    assert b"empty or too small" in client.get(post(client, empty).headers["Location"]).data


def test_no_file_field_is_handled(client):
    r = client.post("/upload", data={}, content_type="multipart/form-data")
    assert r.status_code == 302


def test_unknown_and_malicious_ids_return_404(client):
    assert client.get("/videos/" + "0" * 32).status_code == 404
    assert client.get("/files/..%2Fapp.py").status_code == 404
    assert client.get("/files/not-an-id").status_code == 404


def test_listing_shows_uploaded_video(client, mp4):
    post(client, mp4)
    assert b"clip.mp4" in client.get("/advanced").data


def test_original_filename_cannot_escape_upload_dir(client, mp4, upload_dir):
    post(client, mp4, name="../../evil.mp4")
    assert not (upload_dir.parent / "evil.mp4").exists()
    assert all(storage.is_valid_id(p.stem) for p in upload_dir.glob("*.mp4"))


def test_too_large_upload_is_rejected(upload_dir, mp4):
    from app import create_app

    app = create_app(upload_dir)
    app.config["MAX_CONTENT_LENGTH"] = 100
    c = app.test_client()
    with open(mp4, "rb") as f:
        r = c.post("/upload", data={"video": (f, "clip.mp4")}, content_type="multipart/form-data")
    assert r.status_code == 302
    assert not list(upload_dir.glob("*.mp4"))
