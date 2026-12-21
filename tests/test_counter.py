"""Tests for src/counter.py.  Run from the project root:  pytest -q"""

import math

import pytest

from src.counter import Line, LineCounter

# The CCTV counting line from notes.md: horizontal, A on the left, B on the right.
CCTV = Line((0, 430), (1040, 430))


# ---------------------------------------------------------------- Task 6: side of the line
def test_horizontal_line_above_is_negative_below_is_positive():
    assert CCTV.side((500, 300)) == -1   # above (far from the camera)
    assert CCTV.side((500, 600)) == 1    # below (near the camera)


def test_signed_distance_is_pixels_from_the_line():
    assert CCTV.signed_distance((500, 400)) == pytest.approx(-30)
    assert CCTV.signed_distance((500, 450)) == pytest.approx(20)


def test_point_on_the_line_is_zero():
    assert CCTV.signed_distance((200, 430)) == 0
    assert CCTV.side((200, 430)) == 0


def test_dead_band():
    assert CCTV.side((500, 440), margin=14) == 0    # 10 px below: inside the band
    assert CCTV.side((500, 420), margin=14) == 0    # 10 px above: inside the band
    assert CCTV.side((500, 445), margin=14) == 1    # 15 px below: outside
    assert CCTV.side((500, 415), margin=14) == -1   # 15 px above: outside


def test_swapping_a_and_b_swaps_the_sides():
    reverse = Line((1040, 430), (0, 430))
    assert reverse.side((500, 600)) == -1
    assert reverse.side((500, 300)) == 1


def test_vertical_line_top_to_bottom_left_is_positive():
    line = Line((640, 0), (640, 720))
    assert line.side((600, 300)) == 1
    assert line.side((700, 300)) == -1


def test_diagonal_line_distance():
    line = Line((0, 0), (100, 100))
    assert line.signed_distance((0, 100)) == pytest.approx(100 / math.sqrt(2))
    assert line.signed_distance((100, 0)) == pytest.approx(-100 / math.sqrt(2))


def test_normal_points_to_the_positive_side():
    nx, ny = CCTV.normal()
    assert (nx, ny) == pytest.approx((0, 1))    # straight down
    assert CCTV.side((500 + 50 * nx, 430 + 50 * ny)) == 1


def test_zero_length_line_is_rejected():
    with pytest.raises(ValueError):
        Line((10, 10), (10, 10))


# ---------------------------------------------------------------- Task 6: segment checks
def test_position_along_the_segment():
    assert CCTV.position_along((0, 430)) == pytest.approx(0)
    assert CCTV.position_along((520, 500)) == pytest.approx(0.5)
    assert CCTV.position_along((1080, 430)) > 1   # past B (clothes rack)


def test_crossing_point():
    assert CCTV.crossing_point((500, 400), (500, 460)) == pytest.approx((500, 430))
    assert CCTV.crossing_point((500, 400), (500, 420)) is None   # same side


def test_crosses_segment_inside_and_outside():
    assert CCTV.crosses_segment((500, 400), (500, 460))          # through the middle
    assert not CCTV.crosses_segment((1080, 400), (1080, 460))    # past B (shop door)
    assert not CCTV.crosses_segment((500, 400), (500, 420))      # never reaches the line
    assert CCTV.crosses_segment((1060, 400), (1060, 460), tolerance=0.05)  # just past B, with tolerance


def test_fast_jump_still_crosses():
    # a big jump between two frames (choppy video) still crosses the segment
    assert CCTV.crosses_segment((300, 200), (350, 700))


# ================================================================ Task 8: counter edge cases
# Synthetic paths on a simple line: horizontal at y = 100 from x = 0 to x = 200.
# +1 side = below (y > 100). in_side=+1, so walking DOWN = IN, walking UP = OUT.
SMALL = Line((0, 100), (200, 100))


def make_counter(**kw):
    params = dict(in_side=+1, margin=10, confirm_frames=2, cooldown_frames=0, fps=25)
    params.update(kw)
    return LineCounter(SMALL, **params)


def run(counter, frames):
    """frames: list of {track_id: (x, y)} dicts, one per frame (an empty dict = nobody visible)."""
    for i, detections in enumerate(frames):
        counter.update(i, detections)
    return counter.in_count, counter.out_count


def walk(tid, x, ys):
    return [{tid: (x, y)} for y in ys]


DOWN = list(range(40, 170, 10))   # from 60 px above the line to 60 px below
UP = DOWN[::-1]


# ---- basic directions
def test_walking_down_is_one_in():
    assert run(make_counter(), walk(1, 100, DOWN)) == (1, 0)


def test_walking_up_is_one_out():
    assert run(make_counter(), walk(1, 100, UP)) == (0, 1)


def test_flipping_in_side_swaps_directions():
    assert run(make_counter(in_side=-1), walk(1, 100, DOWN)) == (0, 1)


def test_diagonal_line():
    c = LineCounter(Line((0, 0), (200, 200)), margin=8, confirm_frames=2, cooldown_frames=0)
    path = [{1: (150 - 10 * i, 50 + 10 * i)} for i in range(11)]   # upper-right -> lower-left
    assert run(c, path) == (1, 0)


# ---- "do not count" cases from the brief
def test_turning_back_before_the_line_is_not_counted():
    assert run(make_counter(), walk(1, 100, [40, 60, 80, 95, 98, 95, 80, 60, 40])) == (0, 0)


def test_one_frame_glitch_across_the_line_is_not_counted():
    assert run(make_counter(), walk(1, 100, [40, 60, 80, 115, 80, 60])) == (0, 0)


def test_standing_and_jittering_on_the_line_is_not_counted():
    jitter = [95, 105, 93, 107, 96, 104] * 10
    assert run(make_counter(), walk(1, 100, [60, 80] + jitter + [80, 60])) == (0, 0)


def test_already_past_the_line_when_first_seen_is_not_counted():
    # like the two men in suits at the start of clip A
    assert run(make_counter(), walk(1, 100, [130, 150, 170])) == (0, 0)


def test_approaching_but_clip_ends_before_crossing_is_not_counted():
    # like the man with the black umbrella at the end of clip B
    assert run(make_counter(), walk(1, 100, [170, 150, 130, 118])) == (0, 0)


def test_crossing_past_the_end_of_the_line_is_not_counted():
    assert run(make_counter(), walk(1, 300, DOWN)) == (0, 0)   # x = 300 is past B (x = 200)


def test_static_object_next_to_the_line_end_is_not_counted():
    # like the clothes rack at the shop door: sits near the line, never moves
    frames = [{9: (205 + (i % 3), 100 + (i % 5) - 2)} for i in range(200)]
    assert run(make_counter(), frames) == (0, 0)


# ---- "count once" cases
def test_loitering_then_crossing_counts_once():
    jitter = [95, 105, 97, 103] * 10
    assert run(make_counter(), walk(1, 100, [60, 80] + jitter + [120, 140, 160])) == (1, 0)


def test_standing_still_just_past_the_line_counts_once():
    # like the woman with the umbrella in clip B (stands ~3 s just below the line)
    assert run(make_counter(), walk(1, 100, [60, 80, 120] + [118, 122] * 40)) == (1, 0)


def test_fast_jump_over_the_dead_band_is_counted():
    # fast walker / choppy 5 fps video: never seen near the line
    assert run(make_counter(), walk(1, 100, [20, 180, 185])) == (1, 0)


def test_enter_then_exit_gives_one_in_and_one_out():
    assert run(make_counter(), walk(1, 100, DOWN + UP)) == (1, 1)


def test_one_id_carrying_two_people_counts_both_crossings():
    # like ID 68 in clip A: crosses down, leaves, then the same ID crosses up later
    frames = walk(68, 100, DOWN) + walk(68, 60, [190, 190, 190]) + walk(68, 120, UP)
    assert run(make_counter(), frames) == (1, 1)


def test_cooldown_delays_an_instant_second_count():
    c = make_counter(cooldown_frames=6)
    frames = walk(1, 100, [60, 80, 120, 130, 80, 60, 60, 60, 60, 60, 60, 60])
    assert run(c, frames) == (1, 1)
    assert c.events[1].frame - c.events[0].frame >= 6


# ---- several people
def test_two_people_crossing_in_opposite_directions():
    frames = [{1: (50, d), 2: (150, u)} for d, u in zip(DOWN, UP)]
    assert run(make_counter(), frames) == (1, 1)


def test_group_crossing_together_counts_everyone():
    frames = [{tid: (25 * tid, y) for tid in range(1, 8)} for y in DOWN]
    assert run(make_counter(), frames) == (7, 0)


# ---- tracking failures
def test_brief_disappearance_same_side_does_not_double_count():
    frames = walk(1, 100, [40, 70, 130, 150]) + [{}] * 10 + walk(1, 100, [150, 160])
    assert run(make_counter(), frames) == (1, 0)


def test_disappear_on_the_line_and_reappear_across_with_same_id():
    frames = walk(1, 100, [40, 70, 90]) + [{}] * 8 + walk(1, 100, [130, 150])
    assert run(make_counter(), frames) == (1, 0)


def test_id_switch_while_crossing_is_recovered_by_handoff():
    frames = walk(1, 100, [40, 60, 80]) + [{}] * 3 + walk(2, 105, [120, 140])
    assert run(make_counter(handoff=True), frames) == (1, 0)


def test_id_switch_while_crossing_is_missed_without_handoff():
    frames = walk(1, 100, [40, 60, 80]) + [{}] * 3 + walk(2, 105, [120, 140])
    assert run(make_counter(handoff=False), frames) == (0, 0)


def test_handoff_ignores_a_new_id_far_away():
    frames = walk(1, 100, [40, 60, 80]) + [{}] * 3 + walk(2, 190, [400, 420])
    assert run(make_counter(handoff=True, handoff_radius=60), frames) == (0, 0)


def test_handoff_ignores_a_new_id_that_appears_too_late():
    frames = walk(1, 100, [40, 60, 80]) + [{}] * 40 + walk(2, 105, [120, 140])
    assert run(make_counter(handoff=True, handoff_max_gap=25), frames) == (0, 0)


def test_recording_gap_with_a_big_jump_is_a_known_miss():
    # clip B at 5.3 s: person last seen ON the line, reappears 235 px away with a new ID.
    # Too far to link safely, so it is not counted (documented limitation).
    frames = walk(60, 100, [60, 80, 95]) + walk(137, 150, [330, 335])   # ~240 px jump
    assert run(make_counter(handoff=True, handoff_radius=90), frames) == (0, 0)
    # with a (risky) huge radius the two IDs would be linked and the IN counted
    assert run(make_counter(handoff=True, handoff_radius=300), frames) == (1, 0)


# ---- bookkeeping
def test_events_record_id_direction_frame_and_time():
    c = make_counter(fps=25)
    run(c, walk(7, 100, DOWN))
    (ev,) = c.events
    assert (ev.track_id, ev.direction) == (7, "IN")
    assert ev.time_s == pytest.approx(ev.frame / 25)
    assert ev.point == pytest.approx((100, 100))     # crossed the line at x = 100


def test_reset_clears_counts_and_tracks():
    c = make_counter()
    run(c, walk(1, 100, DOWN))
    c.reset()
    assert (c.in_count, c.out_count, c.events, c.tracks) == (0, 0, [], {})


def test_invalid_in_side_is_rejected():
    with pytest.raises(ValueError):
        LineCounter(SMALL, in_side=0)


# ================================================================ Task 9: tuned settings
def test_for_video_scales_settings_to_the_video():
    hd = LineCounter.for_video(CCTV, 1280, 720, 25)
    full_hd = LineCounter.for_video(CCTV, 1920, 1080, 30)
    assert hd.margin == pytest.approx(14.4)              # 2 % of height
    assert full_hd.margin == pytest.approx(21.6)
    assert (hd.cooldown_frames, full_hd.cooldown_frames) == (12, 15)        # 0.5 s
    assert (hd.handoff_max_gap, full_hd.handoff_max_gap) == (38, 45)        # 1.5 s
    assert full_hd.handoff_radius == pytest.approx(1.5 * hd.handoff_radius)  # 7 % of diagonal


def test_for_video_overrides():
    c = LineCounter.for_video(CCTV, 1280, 720, 25, in_side=-1, handoff=False)
    assert (c.in_side, c.handoff) == (-1, False)
