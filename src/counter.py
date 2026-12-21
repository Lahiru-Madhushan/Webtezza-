"""
Line-crossing counter.

Task 6: Line - geometry: which side of the counting line a point is on.
Task 7: LineCounter - counts IN / OUT crossings from tracked points, frame by frame.

Coordinates are image pixels: origin at the top-left, x to the right, y DOWN.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

Point = Tuple[float, float]


class Line:
    """The counting line, from point A to point B.

    For any point P, the signed distance to the line is

        d(P) = cross(B - A, P - A) / |B - A|
             = ((Bx - Ax) * (Py - Ay) - (By - Ay) * (Px - Ax)) / |B - A|

    It is positive on one side of the line and negative on the other, and its
    size is the perpendicular distance in pixels.

    Which side is positive depends on the direction A -> B. Because image y
    points down:
      * A on the left, B on the right  -> positive = BELOW the line
      * A at the top, B at the bottom  -> positive = LEFT of the line
    Swapping A and B swaps the sides.
    """

    def __init__(self, a: Point, b: Point):
        self.a = (float(a[0]), float(a[1]))
        self.b = (float(b[0]), float(b[1]))
        self.dx = self.b[0] - self.a[0]
        self.dy = self.b[1] - self.a[1]
        self.length = math.hypot(self.dx, self.dy)
        if self.length < 1.0:
            raise ValueError("A and B must be different points (line length is 0)")

    def __repr__(self) -> str:
        return f"Line(a={self.a}, b={self.b})"

    # ------------------------------------------------------------------ sides
    def signed_distance(self, p: Point) -> float:
        """Perpendicular distance from p to the (infinite) line, in pixels, with a sign."""
        return (self.dx * (p[1] - self.a[1]) - self.dy * (p[0] - self.a[0])) / self.length

    def side(self, p: Point, margin: float = 0.0) -> int:
        """+1 or -1 for the two sides; 0 if p is within `margin` px of the line.

        The margin is the "dead band" around the line: a point inside it is
        undecided, so a person standing on the line does not flip sides.
        """
        d = self.signed_distance(p)
        if d > margin:
            return 1
        if d < -margin:
            return -1
        return 0

    def normal(self) -> Point:
        """Unit vector perpendicular to the line, pointing to the +1 side."""
        return (-self.dy / self.length, self.dx / self.length)

    # ------------------------------------------------------------------ segment
    def position_along(self, p: Point) -> float:
        """Where p projects onto A-B: 0 at A, 1 at B, <0 before A, >1 after B."""
        return ((p[0] - self.a[0]) * self.dx + (p[1] - self.a[1]) * self.dy) / self.length ** 2

    def crossing_point(self, p0: Point, p1: Point) -> Optional[Point]:
        """Where the path p0 -> p1 meets the infinite line.

        Returns None if p0 and p1 are on the same side (or both exactly on it).
        """
        d0, d1 = self.signed_distance(p0), self.signed_distance(p1)
        if d0 * d1 > 0 or d0 == d1:
            return None
        s = d0 / (d0 - d1)  # fraction of the way from p0 to p1
        return (p0[0] + s * (p1[0] - p0[0]), p0[1] + s * (p1[1] - p0[1]))

    def crosses_segment(self, p0: Point, p1: Point, tolerance: float = 0.0) -> bool:
        """True if the path p0 -> p1 crosses the line BETWEEN A and B.

        `tolerance` extends the segment at both ends, as a fraction of its length.
        Used to ignore people who walk past the end of the line (e.g. at the shop door).
        """
        x = self.crossing_point(p0, p1)
        if x is None:
            return False
        t = self.position_along(x)
        return -tolerance <= t <= 1.0 + tolerance


# =============================================================================
# Task 7: the counter
# =============================================================================
@dataclass
class CrossingEvent:
    """One completed crossing."""
    track_id: int
    direction: str          # "IN" or "OUT"
    frame: int
    time_s: float
    point: Point            # where the path crossed the line


@dataclass
class _TrackState:
    """What the counter remembers about one track ID."""
    confirmed_side: int = 0                     # +1 / -1 once known, 0 = not yet
    last_point_on_side: Optional[Point] = None  # latest position on the confirmed side
    candidate_side: int = 0                     # opposite side we are checking
    candidate_count: int = 0                    # observations on the candidate side so far
    candidate_first_point: Optional[Point] = None
    last_seen: int = -1                         # last frame this ID was seen
    last_point: Optional[Point] = None
    last_count_frame: int = -10 ** 9            # frame of this ID's last counted crossing


class LineCounter:
    """Counts completed crossings of a line in both directions.

    Feed it, for every frame, the reference point (feet) of every tracked
    person: ``counter.update(frame, {track_id: (x, y), ...})``.

    Crossing rule
    -------------
    Each track ID has a CONFIRMED side (+1 or -1). A crossing is counted when:

    1. the person is seen on the OTHER side, outside the dead band
       (``margin`` px), for ``confirm_frames`` observations in a row;
    2. the path from their last position on the old side to their first
       position on the new side goes through the segment A-B
       (``Line.crosses_segment``), not past the end of the line;
    3. at least ``cooldown_frames`` frames have passed since this ID's last count.

    Then the new side becomes the confirmed side. Every confirmed side change
    counts, so one ID that crosses in and later out gives 1 IN + 1 OUT.

    Direction: ``in_side`` is the side a person is on AFTER entering
    (+1 = below the CCTV line = towards the camera). Moving onto it = IN,
    moving off it = OUT.

    Edge cases this handles
    -----------------------
    * standing / jittering on the line   -> stays in the band, never counted
    * walking up to the line, turning back -> never confirmed on the other side
    * a one-frame box glitch across the line -> needs confirm_frames observations
    * fast movement / choppy video (big jump over the band) -> sides are
      compared, not closeness to the line, so it is still counted
    * a person lost for a few frames with the same ID -> state is kept
    * ID switch while crossing -> optional handoff: a NEW ID appearing within
      ``handoff_radius`` px and ``handoff_max_gap`` frames of a just-lost ID
      takes over that ID's state
    """

    def __init__(
        self,
        line: Line,
        in_side: int = +1,
        margin: float = 14.0,
        confirm_frames: int = 2,
        cooldown_frames: int = 12,
        segment_tolerance: float = 0.02,
        handoff: bool = True,
        handoff_max_gap: int = 38,
        handoff_radius: float = 100.0,
        forget_after: int = 150,
        fps: float = 25.0,
    ):
        if in_side not in (1, -1):
            raise ValueError("in_side must be +1 or -1")
        self.line = line
        self.in_side = in_side
        self.margin = float(margin)
        self.confirm_frames = max(1, int(confirm_frames))
        self.cooldown_frames = max(0, int(cooldown_frames))
        self.segment_tolerance = float(segment_tolerance)
        self.handoff = handoff
        self.handoff_max_gap = int(handoff_max_gap)
        self.handoff_radius = float(handoff_radius)
        self.forget_after = int(forget_after)
        self.fps = float(fps) if fps and fps > 0 else 25.0
        self.reset()

    @classmethod
    def for_video(cls, line: Line, width: int, height: int, fps: float,
                  in_side: int = +1, **overrides) -> "LineCounter":
        """A counter with the settings tuned in notebook 02 (Task 9), scaled to the video.

        Pixel settings scale with the frame size and frame counts with the fps, so a
        1080p or 30 fps video behaves like the 720p / 25 fps clips it was tuned on.
        Any setting can still be overridden, e.g. ``for_video(..., handoff=False)``.

        Tuned on cctv_A and cctv_B (15 expected crossings):
          margin        2 % of frame height   (14 px at 720p)  - plateau 6-20 px worked, 30 px failed
          confirm       2 frames                               - 1-4 all worked; 2 rejects one-frame glitches
          cooldown      0.5 s
          handoff gap   1.5 s                                  - 1.0 s missed an ID switch in clip A
          handoff radius 7 % of frame diagonal (~103 px)        - 90-120 px worked, 150 px linked
                                                                 two different people (2 false counts)
        """
        fps = fps if fps and fps > 0 else 25.0
        diagonal = math.hypot(width, height)
        params = dict(
            margin=0.02 * height,
            confirm_frames=2,
            cooldown_frames=round(0.5 * fps),
            segment_tolerance=0.02,
            handoff=True,
            handoff_max_gap=round(1.5 * fps),
            handoff_radius=0.07 * diagonal,
            forget_after=round(6 * fps),
        )
        params.update(overrides)
        return cls(line, in_side=in_side, fps=fps, **params)

    def reset(self) -> None:
        """Forget all tracks and counts (call this for a new video)."""
        self.tracks: Dict[int, _TrackState] = {}
        self.events: List[CrossingEvent] = []
        self.in_count = 0
        self.out_count = 0

    # ------------------------------------------------------------------ handoff
    def _take_over_lost_track(self, p: Point, frame: int, visible: set) -> Optional[_TrackState]:
        """A new ID appeared at p. Return the state of a track lost very recently
        and very close by (probably the same person after an ID switch), or None.

        Inheriting a state can only lead to a count if p is on the OTHER side of
        the line from where the lost track was confirmed - i.e. somebody vanished
        right next to the line and reappeared just across it.
        """
        best_id, best_dist = None, self.handoff_radius
        for tid, st in self.tracks.items():
            if tid in visible or st.last_point is None:
                continue
            gap = frame - st.last_seen
            if not 1 <= gap <= self.handoff_max_gap:
                continue
            dist = math.hypot(p[0] - st.last_point[0], p[1] - st.last_point[1])
            if dist < best_dist:
                best_id, best_dist = tid, dist
        return self.tracks.pop(best_id) if best_id is not None else None

    # ------------------------------------------------------------------ main step
    def update(self, frame: int, detections: Dict[int, Point]) -> List[CrossingEvent]:
        """Process one frame. ``detections`` = {track_id: (x, y)} for every visible track.

        Returns the crossings completed in this frame.
        """
        new_events: List[CrossingEvent] = []
        visible = set(detections)

        for tid, p in detections.items():
            st = self.tracks.get(tid)
            if st is None:
                st = (self._take_over_lost_track(p, frame, visible) if self.handoff else None) or _TrackState()
                self.tracks[tid] = st

            side = self.line.side(p, self.margin)

            if side == 0:
                pass  # inside the dead band: nothing is decided here
            elif st.confirmed_side == 0:
                st.confirmed_side = side          # first clear sighting of this ID
                st.last_point_on_side = p
            elif side == st.confirmed_side:
                st.last_point_on_side = p         # still (or back) on its side
                st.candidate_side, st.candidate_count, st.candidate_first_point = 0, 0, None
            else:
                # on the opposite side: count observations before believing it
                if st.candidate_side != side:
                    st.candidate_side, st.candidate_count, st.candidate_first_point = side, 0, p
                st.candidate_count += 1

                cooled_down = frame - st.last_count_frame >= self.cooldown_frames
                if st.candidate_count >= self.confirm_frames and cooled_down:
                    p0, p1 = st.last_point_on_side, st.candidate_first_point
                    if self.line.crosses_segment(p0, p1, self.segment_tolerance):
                        direction = "IN" if side == self.in_side else "OUT"
                        cross_at = self.line.crossing_point(p0, p1) or p1
                        ev = CrossingEvent(tid, direction, frame, frame / self.fps, cross_at)
                        new_events.append(ev)
                        if direction == "IN":
                            self.in_count += 1
                        else:
                            self.out_count += 1
                        st.last_count_frame = frame
                    # Either way the person is now on the new side. If the path
                    # missed the segment (walked around the end of the line),
                    # they changed side without being counted.
                    st.confirmed_side = side
                    st.last_point_on_side = p
                    st.candidate_side, st.candidate_count, st.candidate_first_point = 0, 0, None

            st.last_seen = frame
            st.last_point = p

        # forget tracks that have been gone for a long time (memory only)
        for tid in [t for t, st in self.tracks.items() if frame - st.last_seen > self.forget_after]:
            del self.tracks[tid]

        self.events.extend(new_events)
        return new_events
