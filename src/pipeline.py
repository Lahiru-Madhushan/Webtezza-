"""
Video pipeline (Task 10):

    for every frame:
        YOLO (person class only) + ByteTrack  ->  track IDs and boxes
        reference point per track (feet = bottom-centre of the box)
        LineCounter.update()                   ->  IN / OUT events
        draw line, IN arrow, boxes, trails and the live IN/OUT panel
    re-encode the output to H.264 so browsers (and the web app) can play it

A NEW model, tracker and counter are created for every video, so track IDs and
counts never carry over from one upload to the next.

Command line (from the project root):
    python -m src.pipeline data/videos/clips/cctv_A_04-19s.mp4 --line 0 430 1040 430
"""

from __future__ import annotations

import os
import platform
import shutil
import subprocess
import tempfile
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Callable, Dict, List, Optional, Tuple

import cv2
import numpy as np

from .counter import Line, LineCounter
from .draw import draw_counts, draw_line, draw_tracks

ROOT = Path(__file__).resolve().parent.parent
WEIGHTS = os.environ.get("YOLO_WEIGHTS", str(ROOT / "yolo11n.pt"))   # pretrained COCO; downloaded if missing
TRACKER = str(ROOT / "trackers" / "bytetrack_people.yaml")
IMGSZ = int(os.environ.get("YOLO_IMGSZ", "640"))
PERSON = 0  # COCO class id

LineCoords = Tuple[float, float, float, float]


class VideoError(Exception):
    """A problem with the uploaded file that the user should be told about."""


@dataclass
class VideoInfo:
    width: int
    height: int
    fps: float
    frame_count: int
    duration_s: float


@dataclass
class ProcessResult:
    output_path: str
    in_count: int
    out_count: int
    events: List[dict]
    frames: int
    processing_s: float
    video: VideoInfo
    hardware: str
    notes: List[str] = field(default_factory=list)


# ---------------------------------------------------------------- video input / output
def probe_video(path: str) -> Tuple[VideoInfo, np.ndarray]:
    """Open a video, read its size / fps / length and its first frame. Raises VideoError."""
    if not os.path.isfile(path):
        raise VideoError(f"File not found: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        raise VideoError("Could not open the file as a video. Please upload a valid MP4.")
    try:
        w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
        h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
        fps = cap.get(cv2.CAP_PROP_FPS)
        n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        ok, frame = cap.read()
    finally:
        cap.release()
    if not ok or frame is None or w <= 0 or h <= 0:
        raise VideoError("The video has no readable frames (corrupt file or unsupported codec).")
    if not fps or fps < 1 or fps > 240:
        fps = 25.0  # some files report 0 or nonsense
    return VideoInfo(w, h, float(fps), max(n, 0), n / fps if n > 0 else 0.0), frame


def _ffmpeg() -> Optional[str]:
    exe = shutil.which("ffmpeg")
    if exe:
        return exe
    try:
        import imageio_ffmpeg  # pip package with a bundled ffmpeg (no system install needed)
        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception:
        return None


def to_browser_mp4(src: str, dst: str) -> bool:
    """OpenCV writes MPEG-4 Part 2 ('mp4v'), which browsers will not play. Re-encode to H.264."""
    exe = _ffmpeg()
    if not exe:
        return False
    cmd = [exe, "-y", "-loglevel", "error", "-i", src, "-c:v", "libx264", "-preset", "veryfast",
           "-crf", "23", "-pix_fmt", "yuv420p", "-movflags", "+faststart", dst]
    return subprocess.run(cmd, capture_output=True).returncode == 0


def hardware_summary() -> str:
    """Short description of where the processing ran (shown in the app and README)."""
    try:
        import torch
        gpu = torch.cuda.get_device_name(0) if torch.cuda.is_available() else "none (CPU inference)"
        torch_v = torch.__version__
    except Exception:
        gpu, torch_v = "unknown", "unknown"
    cpu = platform.processor() or platform.machine()
    try:
        with open("/proc/cpuinfo") as f:                      # Linux (e.g. Hugging Face Spaces)
            cpu = next(l.split(":", 1)[1].strip() for l in f if l.startswith("model name"))
    except (OSError, StopIteration):
        pass
    host = (f"Hugging Face Spaces ({os.environ['SPACE_ID']})" if os.environ.get("SPACE_ID")
            else f"{platform.system()} {platform.release()}")
    return f"{host} | CPU: {cpu}, {os.cpu_count()} threads | GPU: {gpu} | torch {torch_v}"


# ---------------------------------------------------------------- main entry point
def process_video(
    input_path: str,
    line: LineCoords,
    in_side: int = +1,
    ref_point: str = "feet",
    output_dir: Optional[str] = None,
    progress: Optional[Callable[[int, int], None]] = None,
    weights: str = WEIGHTS,
    tracker: str = TRACKER,
    **counter_overrides,
) -> ProcessResult:
    """Detect, track and count people crossing `line` = (x1, y1, x2, y2) in a video.

    in_side:   +1 or -1 - the side of the line people are on after entering
               (+1 = the side the arrow points to by default; -1 flips IN/OUT)
    ref_point: "feet" (bottom-centre of the box) or "center" (box centre)
    progress:  optional callback(frames_done, frames_total)
    counter_overrides: passed to LineCounter.for_video, e.g. handoff=False
    """
    from ultralytics import YOLO  # imported here so the counter and tests don't need torch

    info, _ = probe_video(input_path)
    x1, y1, x2, y2 = line
    counter = LineCounter.for_video(Line((x1, y1), (x2, y2)), info.width, info.height, info.fps,
                                    in_side=in_side, **counter_overrides)

    out_dir = Path(output_dir) if output_dir else Path(tempfile.mkdtemp(prefix="people_counter_"))
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = Path(input_path).stem
    raw_path, out_path = out_dir / f"{stem}_raw.mp4", out_dir / f"{stem}_counted.mp4"

    model = YOLO(weights)  # fresh model = fresh tracker state for this video
    cap = cv2.VideoCapture(str(input_path))
    writer = cv2.VideoWriter(str(raw_path), cv2.VideoWriter_fourcc(*"mp4v"), info.fps,
                             (info.width, info.height))
    if not writer.isOpened():
        cap.release()
        raise RuntimeError("Could not create the output video.")

    trails: Dict[int, List[Tuple[float, float]]] = {}
    flashes: Dict[int, Tuple[str, int]] = {}
    flash_frames = round(0.6 * info.fps)
    events: List[dict] = []
    total = info.frame_count or 1
    frame_idx = 0
    t0 = time.perf_counter()

    try:
        while True:
            ok, frame = cap.read()
            if not ok:
                break

            result = model.track(frame, persist=True, classes=[PERSON], imgsz=IMGSZ,
                                 tracker=tracker, verbose=False)[0]

            points: Dict[int, Tuple[float, float]] = {}
            drawn = []
            boxes = result.boxes
            if boxes is not None and boxes.id is not None:  # id is None until a track is confirmed
                for (bx1, by1, bx2, by2), tid in zip(boxes.xyxy.tolist(), boxes.id.int().tolist()):
                    if ref_point == "center":
                        ref = ((bx1 + bx2) / 2, (by1 + by2) / 2)
                    else:
                        ref = ((bx1 + bx2) / 2, by2)           # feet
                    points[tid] = ref
                    drawn.append((tid, (bx1, by1, bx2, by2), ref))
                    trails[tid] = (trails.get(tid, []) + [ref])[-25:]

            for ev in counter.update(frame_idx, points):
                flashes[ev.track_id] = (ev.direction, frame_idx + flash_frames)
                events.append(dict(time_s=round(ev.time_s, 2), frame=ev.frame, track_id=ev.track_id,
                                   direction=ev.direction, in_total=counter.in_count,
                                   out_total=counter.out_count))

            draw_line(frame, counter)
            draw_tracks(frame, drawn, trails, flashes, frame_idx)
            draw_counts(frame, counter.in_count, counter.out_count, frame_idx / info.fps)
            writer.write(frame)

            frame_idx += 1
            if progress and frame_idx % 5 == 0:
                progress(frame_idx, max(total, frame_idx))
    finally:
        cap.release()
        writer.release()

    if frame_idx == 0:
        raise VideoError("No frames could be decoded from this video.")
    processing_s = time.perf_counter() - t0

    notes: List[str] = []
    if to_browser_mp4(str(raw_path), str(out_path)):
        raw_path.unlink(missing_ok=True)
    else:
        out_path = raw_path
        notes.append("ffmpeg not found: the output is MPEG-4 Part 2 and may not play in a browser "
                     "(pip install imageio-ffmpeg).")

    return ProcessResult(str(out_path), counter.in_count, counter.out_count, events, frame_idx,
                         processing_s, info, hardware_summary(), notes)


# ---------------------------------------------------------------- command line
def main() -> None:
    import argparse
    import json

    ap = argparse.ArgumentParser(description="Count people crossing a line in a video.")
    ap.add_argument("video")
    ap.add_argument("--line", nargs=4, type=float, metavar=("X1", "Y1", "X2", "Y2"),
                    help="counting line in pixels (default: horizontal line through the middle)")
    ap.add_argument("--flip", action="store_true", help="swap which side counts as IN")
    ap.add_argument("--ref", choices=["feet", "center"], default="feet")
    ap.add_argument("--out", default=str(ROOT / "outputs"))
    args = ap.parse_args()

    info, _ = probe_video(args.video)
    line = tuple(args.line) if args.line else (0, info.height / 2, info.width, info.height / 2)
    res = process_video(args.video, line, in_side=-1 if args.flip else +1, ref_point=args.ref,
                        output_dir=args.out,
                        progress=lambda i, n: print(f"\rframe {i}/{n}", end="", flush=True))
    print()
    print(json.dumps(dict(IN=res.in_count, OUT=res.out_count, frames=res.frames,
                          seconds=round(res.processing_s, 1),
                          fps=round(res.frames / res.processing_s, 1),
                          output=res.output_path, hardware=res.hardware,
                          notes=res.notes, events=res.events), indent=2))


if __name__ == "__main__":
    main()
