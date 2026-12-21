# Task 2: Test clips and expected counts

## Source videos (`data/videos/`, not committed)

| File | Resolution | fps | Length | Camera | Usable for counting tests? |
|---|---|---|---|---|---|
| `cctv_demo_2.mp4` | 1280x720 | 25 | 77.4 s | Fixed CCTV, street/shopfront, rain | **Yes.** Real footage runs from 4.2 s to 67.2 s (intro and outro title cards outside that) |
| `pedestrian_bottlenecks.mp4` | 1280x720 | 29.3 | 10.6 s | **Handheld, moving** (drifts ~30-40 px) | **No.** The line moves relative to the scene, so crossings aren't meaningful. Use only as a crowded-detection stress test |
| `people_walking_stock.mp4` | 1280x720 | 29.97 | 116.7 s | Tripod, 8 different scenes | Scene 1 (0-15 s) is static, but very dense with people walking towards/away from the camera. **Not hand-counted yet** (optional 3rd test) |

## Test clips (`data/videos/clips/`, not committed)

All are 15 s, 720p, under 25 MB, matching the app's required limits.

| Clip | Cut from | Size |
|---|---|---|
| `cctv_A_04-19s.mp4` | cctv_demo_2, 4.2-19.2 s | 5.5 MB |
| `cctv_B_40-55s.mp4` | cctv_demo_2, 40-55 s | 4.4 MB |
| `stock_scene1_00-15s.mp4` | people_walking_stock, 0-15 s | 5.7 MB |

## Counting line (both CCTV clips)

- **A = (0, 430), B = (1040, 430)**: horizontal line across the pavement, ending before the shopfront (people standing at the shop door, x > 1040, are excluded).
- **IN = walking down the image, towards the camera. OUT = walking up, away from the camera.**
- Point used: bottom-centre of the person (feet).
- See `outputs/previews/cctv_A_line.jpg`.

## Expected counts (frame-by-frame review at 0.25 s steps)

Times are seconds from the start of each clip.

### cctv_A_04-19s: expected IN 6 / OUT 3

| # | Time | Direction | Who |
|---|---|---|---|
| 1 | ~1.8 | IN | Man with grey umbrella, beige trousers |
| 2 | ~2.2 | IN | Man in yellow/green jersey (crosses near the B end, x ≈ 1000) |
| 3 | ~3.5 | IN | Man with umbrella and red lanyard |
| 4 | ~3.6 | IN | Boy in orange vest |
| 5 | ~7.9 | IN | Man in jeans with shoulder bag and umbrella |
| 6 | ~11.0-11.5 | IN | Old man with walking stick (very slow) |
| 7 | ~8.7 | OUT | Old man in brown jacket (walks almost along the line, slowly) |
| 8 | ~14.0 | OUT | Man in green hoodie |
| 9 | ~14.0 | OUT | Bald man in black jacket (side by side with #8) |

Tricky moments:
- 0.0 s: two men in suits are **already past the line** when the clip starts. They should NOT be counted.
- 5.2-7.4 s: the footage is choppy (about 5 real fps), so people jump between frames.
- ~7.1 s: the box of man #3 jumps up and down around the line while he's partly hidden. A simple tracker-based counter gives a false OUT + IN here.
- 8-9 s and 10.5-11.5 s: slow walkers close to the line (#7, #6).
- 14 s: two people crossing together.

### cctv_B_40-55s: expected IN 3 / OUT 3

| # | Time | Direction | Who |
|---|---|---|---|
| 1 | ~0.4 | OUT | Man in dark jacket (right of centre) |
| 2 | ~2.1 | OUT | Man in dark jacket, came from the bottom-left |
| 3 | ~3.7-4.1 | OUT | Bald man in dark coat, came from the left edge |
| 4 | ~5.3 | IN | Woman with umbrella and white bag. **Crosses during a recording gap** (see below), then stands ~100 px below the line until ~8.5 s and leaves to the left |
| 5 | ~10.5-11.5 | IN | Man in suit, walking side by side with #6 |
| 6 | ~10.5-11.5 | IN | Man in suit carrying a blue checked umbrella |

Tricky moments:
- **5.32 s: recording gap.** The CCTV timestamp jumps 18:35:38 → 18:35:40, so ~2 s of footage is missing and everyone jumps position. Woman #4 is at the line before the gap and well below it after. The tracker will probably give her a new ID, so this IN is likely to be missed. Good example for the limitations section.
- 5.5-8.5 s: woman #4 stands still just below the line. She must NOT be counted again.
- 10.5-11.5 s: two men side by side. Their boxes overlap and flicker across the line.
- 13.6-15 s: man with a large black umbrella walks up towards the line from below but **does not reach it before the clip ends**. He must NOT be counted.
- From ~13.4 s the footage is choppy again (about 5 real fps).

## Notes

- These counts come from a frame-by-frame review (not from the detector). Watch each clip once at 0.5× in VLC to confirm them before you use them in the README.
- A tracker run on these clips (yolo11m + BoT-SORT, simple sign-change rule) **missed** OUT #7 in clip A and IN #4 in clip B. It also produced false OUT+IN pairs at 7.1 s (clip A) and around 10.3-10.8 s (clip B). These are the cases your counter's dead band, confirmation frames and ID handling need to deal with.
