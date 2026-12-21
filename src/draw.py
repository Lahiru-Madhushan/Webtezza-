"""Drawing helpers for the annotated output video (OpenCV, BGR colours)."""

from __future__ import annotations

from typing import Dict, List, Tuple

import cv2
import numpy as np

from .counter import LineCounter

LINE_COLOR = (0, 215, 255)   # yellow
BAND_COLOR = (0, 140, 170)   # dark yellow
IN_COLOR = (80, 200, 60)     # green
OUT_COLOR = (60, 60, 230)    # red
WHITE = (255, 255, 255)

# colour-blind friendly palette for track IDs (RGB, converted to BGR below)
_PALETTE = [(230, 159, 0), (86, 180, 233), (0, 158, 115), (240, 228, 66),
            (0, 114, 178), (213, 94, 0), (204, 121, 167), (150, 150, 150)]

Box = Tuple[float, float, float, float]


def track_color(tid: int) -> Tuple[int, int, int]:
    r, g, b = _PALETTE[tid % len(_PALETTE)]
    return (b, g, r)


def _pt(p) -> Tuple[int, int]:
    return int(round(p[0])), int(round(p[1]))


def draw_line(frame: np.ndarray, counter: LineCounter) -> None:
    """Counting line A-B, the dead band edges and an arrow pointing to the IN side."""
    line = counter.line
    a, b = line.a, line.b
    nx, ny = line.normal()                       # points to the +1 side
    m = counter.margin
    for s in (+1, -1):                           # thin lines = dead band edges
        cv2.line(frame, _pt((a[0] + s * nx * m, a[1] + s * ny * m)),
                 _pt((b[0] + s * nx * m, b[1] + s * ny * m)), BAND_COLOR, 1, cv2.LINE_AA)
    cv2.line(frame, _pt(a), _pt(b), LINE_COLOR, 3, cv2.LINE_AA)
    cv2.putText(frame, "A", _pt((a[0] + 6, a[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LINE_COLOR, 2, cv2.LINE_AA)
    cv2.putText(frame, "B", _pt((b[0] - 22, b[1] - 10)), cv2.FONT_HERSHEY_SIMPLEX, 0.7, LINE_COLOR, 2, cv2.LINE_AA)
    # arrow from the middle of the line towards the IN side
    mx, my = (a[0] + b[0]) / 2, (a[1] + b[1]) / 2
    ex, ey = mx + counter.in_side * nx * 60, my + counter.in_side * ny * 60
    cv2.arrowedLine(frame, _pt((mx, my)), _pt((ex, ey)), IN_COLOR, 3, cv2.LINE_AA, tipLength=0.35)
    cv2.putText(frame, "IN", _pt((ex + 8, ey + 6)), cv2.FONT_HERSHEY_SIMPLEX, 0.8, IN_COLOR, 2, cv2.LINE_AA)


def draw_tracks(frame: np.ndarray,
                tracks: List[Tuple[int, Box, Tuple[float, float]]],
                trails: Dict[int, List[Tuple[float, float]]],
                flashes: Dict[int, Tuple[str, int]],
                frame_idx: int) -> None:
    """Boxes with track IDs, the reference point and a short trail.

    tracks:  [(track_id, (x1, y1, x2, y2), reference_point), ...]
    flashes: {track_id: (direction, until_frame)} - box turns green/red for a moment after a crossing
    """
    for tid, (x1, y1, x2, y2), ref in tracks:
        color, label = track_color(tid), f"ID {tid}"
        flash = flashes.get(tid)
        if flash and flash[1] >= frame_idx:
            color = IN_COLOR if flash[0] == "IN" else OUT_COLOR
            label += f" {flash[0]}"
        cv2.rectangle(frame, _pt((x1, y1)), _pt((x2, y2)), color, 2)
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.55, 2)
        cv2.rectangle(frame, (int(x1), int(y1) - th - 8), (int(x1) + tw + 6, int(y1)), color, -1)
        cv2.putText(frame, label, (int(x1) + 3, int(y1) - 5), cv2.FONT_HERSHEY_SIMPLEX, 0.55,
                    (0, 0, 0), 2, cv2.LINE_AA)
        trail = trails.get(tid, [])
        for p0, p1 in zip(trail, trail[1:]):
            cv2.line(frame, _pt(p0), _pt(p1), color, 2, cv2.LINE_AA)
        cv2.circle(frame, _pt(ref), 4, color, -1, cv2.LINE_AA)


def draw_counts(frame: np.ndarray, in_count: int, out_count: int, time_s: float) -> None:
    """Live IN / OUT panel in the top-left corner."""
    roi = frame[10:112, 10:250]
    roi[:] = cv2.convertScaleAbs(roi, alpha=0.4)   # darken the panel background
    cv2.putText(frame, f"IN:  {in_count}", (22, 46), cv2.FONT_HERSHEY_SIMPLEX, 1.0, IN_COLOR, 2, cv2.LINE_AA)
    cv2.putText(frame, f"OUT: {out_count}", (22, 84), cv2.FONT_HERSHEY_SIMPLEX, 1.0, OUT_COLOR, 2, cv2.LINE_AA)
    cv2.putText(frame, f"t = {time_s:5.2f} s", (140, 104), cv2.FONT_HERSHEY_SIMPLEX, 0.45, WHITE, 1, cv2.LINE_AA)


def preview_line(frame: np.ndarray, counter: LineCounter) -> np.ndarray:
    """Copy of a frame with the line and IN arrow drawn - for the app's preview before processing."""
    img = frame.copy()
    draw_line(img, counter)
    return img
