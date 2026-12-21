"""Light tests for src/pipeline.py that need no model (no YOLO / torch)."""

import cv2
import numpy as np
import pytest

from src.pipeline import VideoError, probe_video


def make_video(path, frames=10, size=(320, 240), fps=25):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, size)
    for i in range(frames):
        writer.write(np.full((size[1], size[0], 3), i * 20 % 255, np.uint8))
    writer.release()


def test_probe_reads_size_fps_and_first_frame(tmp_path):
    path = tmp_path / "tiny.mp4"
    make_video(path)
    info, first = probe_video(str(path))
    assert (info.width, info.height) == (320, 240)
    assert info.fps == pytest.approx(25)
    assert first.shape == (240, 320, 3)


def test_probe_rejects_a_file_that_is_not_a_video(tmp_path):
    bad = tmp_path / "not_a_video.mp4"
    bad.write_bytes(b"this is not a video")
    with pytest.raises(VideoError):
        probe_video(str(bad))


def test_probe_rejects_a_missing_file(tmp_path):
    with pytest.raises(VideoError):
        probe_video(str(tmp_path / "missing.mp4"))
