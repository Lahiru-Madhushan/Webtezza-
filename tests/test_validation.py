"""Tests for src/validation.py (no model needed)."""

import cv2
import numpy as np
import pytest

from src.pipeline import VideoError
from src.validation import check_line, check_upload


def make_video(path, seconds=1, fps=25, size=(320, 240)):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(int(seconds * fps)):
        writer.write(np.full((size[1], size[0], 3), i % 255, np.uint8))
    writer.release()


# ---------------------------------------------------------------- uploads
def test_valid_video_passes(tmp_path):
    path = tmp_path / "ok.mp4"
    make_video(path)
    info, first = check_upload(str(path))
    assert (info.width, info.height) == (320, 240)
    assert first is not None


def test_no_file(tmp_path):
    with pytest.raises(VideoError, match="upload a video"):
        check_upload(None)


def test_wrong_extension(tmp_path):
    path = tmp_path / "notes.txt"
    path.write_text("hello")
    with pytest.raises(VideoError, match="Unsupported file type"):
        check_upload(str(path))


def test_too_big(tmp_path):
    path = tmp_path / "big.mp4"
    path.write_bytes(b"0" * 2_000_000)                   # 2 MB
    with pytest.raises(VideoError, match="limit is 1 MB"):
        check_upload(str(path), max_mb=1)


def test_corrupt_file(tmp_path):
    path = tmp_path / "broken.mp4"
    path.write_bytes(b"definitely not a video")
    with pytest.raises(VideoError):
        check_upload(str(path))


def test_too_long(tmp_path):
    path = tmp_path / "long.mp4"
    make_video(path, seconds=3)
    with pytest.raises(VideoError, match="limit is 2 s"):
        check_upload(str(path), max_seconds=2)


# ---------------------------------------------------------------- line
def test_valid_line():
    assert check_line(0, 430, 1040, 430, 1280, 720) == (0, 430, 1040, 430)


def test_missing_coordinate():
    with pytest.raises(VideoError, match="all four"):
        check_line(0, None, 1040, 430, 1280, 720)


def test_line_outside_the_frame():
    with pytest.raises(VideoError, match="inside the frame"):
        check_line(0, 430, 2000, 430, 1280, 720)


def test_line_too_short():
    with pytest.raises(VideoError, match="too short"):
        check_line(100, 100, 103, 104, 1280, 720)
