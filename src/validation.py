"""
Input checks for the web app (Task 12).

Plain functions that raise VideoError with a message the user can act on, so
they can be unit-tested without Gradio. The app turns VideoError into a
visible error message.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Optional, Tuple

import numpy as np

from .pipeline import VideoError, VideoInfo, probe_video

ALLOWED_EXTENSIONS = {".mp4", ".m4v", ".mov", ".avi", ".mkv", ".webm"}
MAX_UPLOAD_MB = float(os.environ.get("MAX_UPLOAD_MB", "50"))           # brief: at least 25 MB
MAX_VIDEO_SECONDS = float(os.environ.get("MAX_VIDEO_SECONDS", "60"))   # brief: at least 15 s
MIN_LINE_LENGTH = 10.0


def check_upload(path: Optional[str], max_mb: float = MAX_UPLOAD_MB,
                 max_seconds: float = MAX_VIDEO_SECONDS) -> Tuple[VideoInfo, np.ndarray]:
    """Check an uploaded file and return (video info, first frame). Raises VideoError."""
    if not path:
        raise VideoError("Please upload a video first.")
    ext = Path(path).suffix.lower()
    if ext not in ALLOWED_EXTENSIONS:
        raise VideoError(f"Unsupported file type '{ext or 'none'}'. Please upload an MP4 video.")
    size_mb = os.path.getsize(path) / 1e6
    if size_mb > max_mb:
        raise VideoError(f"The file is {size_mb:.1f} MB; the limit is {max_mb:.0f} MB.")
    info, first = probe_video(path)            # raises VideoError for corrupt / unreadable files
    if info.duration_s > max_seconds:
        raise VideoError(f"The video is {info.duration_s:.1f} s long; the limit is {max_seconds:.0f} s. "
                         f"Please trim it.")
    return info, first


def check_line(x1, y1, x2, y2, width: int, height: int) -> Tuple[float, float, float, float]:
    """Check the counting line coordinates against the frame size. Raises VideoError."""
    values = (x1, y1, x2, y2)
    if any(v is None for v in values):
        raise VideoError("Please fill in all four line coordinates (A x, A y, B x, B y).")
    x1, y1, x2, y2 = (float(v) for v in values)
    if not (0 <= x1 <= width and 0 <= x2 <= width and 0 <= y1 <= height and 0 <= y2 <= height):
        raise VideoError(f"The line must lie inside the frame: x from 0 to {width}, y from 0 to {height}.")
    if ((x2 - x1) ** 2 + (y2 - y1) ** 2) ** 0.5 < MIN_LINE_LENGTH:
        raise VideoError(f"The line is too short: A and B must be at least {MIN_LINE_LENGTH:.0f} px apart.")
    return x1, y1, x2, y2
