"""
Web app: upload a video, set the counting line and IN direction,
run detection + tracking + counting, and show the annotated video,
the IN / OUT totals and the crossing events.

Task 11: the interface.
Task 12: input checks with clear errors, progress bar, processing time and
         hardware, results cleared on a new upload, one video at a time.
Task 13: runs on a Hugging Face ZeroGPU Space (free shared GPU). Locally it
         runs on the CPU exactly as before.

Run locally:   python app.py     ->  http://127.0.0.1:7860
"""

from __future__ import annotations

import traceback

import cv2
import gradio as gr

from src.counter import Line, LineCounter
from src.draw import preview_line
from src.pipeline import WEIGHTS, VideoError, probe_video, process_video
from src.validation import MAX_UPLOAD_MB, MAX_VIDEO_SECONDS, check_line, check_upload

# Hugging Face ZeroGPU: a GPU is attached only while a function decorated with
# @spaces.GPU runs. Outside a ZeroGPU Space the decorator does nothing, and if the
# `spaces` package is not installed we use a stand-in that does nothing either.
try:
    import spaces
    gpu = spaces.GPU
except ImportError:
    def gpu(*args, **kwargs):
        if len(args) == 1 and callable(args[0]) and not kwargs:
            return args[0]
        return lambda fn: fn

EVENT_COLUMNS = ["time_s", "frame", "track_id", "direction", "in_total", "out_total"]
REF_POINTS = {"Feet (bottom-centre of box)": "feet", "Box centre": "center"}

# Load the model once at start-up so it is downloaded before the first request.
try:
    from ultralytics import YOLO
    YOLO(WEIGHTS)
except Exception as exc:  # the app still starts; the error shows on the first run
    print(f"[startup] could not load {WEIGHTS}: {exc}")


# ---------------------------------------------------------------- helpers
def draw_preview(first_frame, x1, y1, x2, y2, flip):
    """First frame with the counting line and the IN arrow (RGB for Gradio)."""
    if first_frame is None:
        return None
    try:
        h, w = first_frame.shape[:2]
        counter = LineCounter.for_video(Line((x1, y1), (x2, y2)), w, h, 25, in_side=-1 if flip else +1)
        img = preview_line(first_frame, counter)
    except (TypeError, ValueError):   # empty box or A == B: just show the frame
        img = first_frame
    return cv2.cvtColor(img, cv2.COLOR_BGR2RGB)


def cleared_results():
    """Empty outputs: annotated video, IN, OUT, events, status."""
    return None, 0, 0, [], ""


def zero_gpu_note():
    """Short note for visitors of the ZeroGPU Space about the daily GPU quota."""
    import os
    if os.environ.get("SPACES_ZERO_GPU"):
        return ("Running on Hugging Face ZeroGPU: each visitor has a small daily GPU quota "
                "(more when signed in to Hugging Face).")
    return ""


# ---------------------------------------------------------------- callbacks
def on_upload(video_path):
    """New video: check it, show the first frame with a default line, clear old results."""
    if not video_path:
        return (None, None, None, None, None, None, "Upload a video to begin.") + cleared_results()
    try:
        info, first = check_upload(video_path)
    except VideoError as e:
        raise gr.Error(str(e))
    x1, y1, x2, y2 = 0, info.height // 2, info.width, info.height // 2
    msg = (f"**{info.width} x {info.height}**, {info.fps:.1f} fps, {info.duration_s:.1f} s. "
           f"Coordinates are pixels from the top-left corner.")
    return (first, draw_preview(first, x1, y1, x2, y2, False), x1, y1, x2, y2, msg) + cleared_results()


def preset(first_frame, which, flip):
    """Quick buttons: horizontal or vertical line through the middle of the frame."""
    if first_frame is None:
        raise gr.Error("Upload a video first.")
    h, w = first_frame.shape[:2]
    x1, y1, x2, y2 = (0, h // 2, w, h // 2) if which == "horizontal" else (w // 2, 0, w // 2, h)
    return x1, y1, x2, y2, draw_preview(first_frame, x1, y1, x2, y2, flip)


def gpu_seconds(video_path, *args, **kwargs):
    """How much GPU time to reserve on ZeroGPU for this video.

    ~25 s fixed (model load, video encode) + 0.05 s per frame, at most 120 s.
    A 15 s clip at 25 fps reserves ~44 s. Reserving less gives the request a
    better place in the ZeroGPU queue and uses less of the visitor's daily quota.
    """
    try:
        info, _ = probe_video(video_path)
        frames = info.frame_count or info.duration_s * info.fps
    except Exception:
        return 60
    return int(min(120, 25 + 0.05 * frames))


@gpu(duration=gpu_seconds)
def run(video_path, x1, y1, x2, y2, flip, ref_label, progress=gr.Progress()):
    try:
        info, _ = check_upload(video_path)
        line = check_line(x1, y1, x2, y2, info.width, info.height)
        progress(0, desc="Loading model...")
        result = process_video(
            video_path, line, in_side=-1 if flip else +1, ref_point=REF_POINTS[ref_label],
            progress=lambda done, total: progress(min(done / total, 1.0), desc=f"Frame {done} / {total}"),
        )
    except VideoError as e:
        raise gr.Error(str(e))
    except Exception as e:  # unexpected: log the details, show a short message
        traceback.print_exc()
        raise gr.Error(f"Processing failed: {e}")

    v = result.video
    speed = result.frames / result.processing_s if result.processing_s > 0 else 0
    status = (f"**Done: IN {result.in_count} / OUT {result.out_count}**  \n"
              f"Processed {result.frames} frames ({v.width} x {v.height}, {v.fps:.1f} fps, "
              f"{result.frames / v.fps:.1f} s of video) in **{result.processing_s:.1f} s** "
              f"({speed:.1f} frames/s).  \n"
              f"Model: YOLO11n + ByteTrack. Hardware: {result.hardware}")
    if quota_note := zero_gpu_note():
        status += f"  \n{quota_note}"
    for note in result.notes:
        status += f"  \nNote: {note}"
    events = [[e[c] for c in EVENT_COLUMNS] for e in result.events]
    return result.output_path, result.in_count, result.out_count, events, status


# ---------------------------------------------------------------- layout
with gr.Blocks(title="People Counter") as demo:
    gr.Markdown(
        "# People detection, tracking and bidirectional counting\n"
        "1. Upload a video (MP4, up to "
        f"{MAX_UPLOAD_MB:.0f} MB and {MAX_VIDEO_SECONDS:.0f} s).  "
        "2. Set the counting line from **A** to **B** and check the green **IN** arrow.  "
        "3. Click **Process video**."
    )
    first_frame = gr.State(None)   # first frame of the uploaded video (BGR), for the preview

    with gr.Row():
        with gr.Column():
            video_in = gr.Video(label="Input video", sources=["upload"])
            info_md = gr.Markdown("Upload a video to begin.")
            with gr.Row():
                ax = gr.Number(label="A x", precision=0)
                ay = gr.Number(label="A y", precision=0)
                bx = gr.Number(label="B x", precision=0)
                by = gr.Number(label="B y", precision=0)
            with gr.Row():
                btn_h = gr.Button("Horizontal middle", size="sm")
                btn_v = gr.Button("Vertical middle", size="sm")
            flip = gr.Checkbox(label="Flip IN direction", value=False)
            ref_point = gr.Radio(list(REF_POINTS), value="Feet (bottom-centre of box)",
                                 label="Point of the person tested against the line")
            run_btn = gr.Button("Process video", variant="primary")
        with gr.Column():
            preview = gr.Image(label="Line preview (first frame)", interactive=False)

    with gr.Row():
        in_total = gr.Number(label="IN total", value=0, interactive=False)
        out_total = gr.Number(label="OUT total", value=0, interactive=False)
    status_md = gr.Markdown("")
    video_out = gr.Video(label="Annotated result (IN / OUT counts update with the video)", interactive=False)
    events_table = gr.Dataframe(headers=EVENT_COLUMNS, label="Crossing events", interactive=False)

    results = [video_out, in_total, out_total, events_table, status_md]

    # wiring
    video_in.change(on_upload, inputs=video_in,
                    outputs=[first_frame, preview, ax, ay, bx, by, info_md] + results)
    for box in (ax, ay, bx, by, flip):
        box.change(draw_preview, inputs=[first_frame, ax, ay, bx, by, flip], outputs=preview)
    btn_h.click(lambda f, fl: preset(f, "horizontal", fl), inputs=[first_frame, flip],
                outputs=[ax, ay, bx, by, preview])
    btn_v.click(lambda f, fl: preset(f, "vertical", fl), inputs=[first_frame, flip],
                outputs=[ax, ay, bx, by, preview])
    run_btn.click(run, inputs=[video_in, ax, ay, bx, by, flip, ref_point], outputs=results)

demo.queue(default_concurrency_limit=1)   # one video at a time on a small CPU machine

if __name__ == "__main__":
    demo.launch(max_file_size=f"{int(MAX_UPLOAD_MB)}mb")
