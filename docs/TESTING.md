# Testing

## 1. Synthetic clips (known answers)

Two generators draw cartoon overhead clips with exact ground truth:

| script | what it tests |
|---|---|
| `make_synthetic_video.py` | pad, wound and stitch detection (5 stitches, one deliberately uneven) |
| `make_steps_video.py` | the same plus the step machine: instruments act out approach, bite, pull, tie and cut on a fixed schedule |

```powershell
python pipeline\make_steps_video.py --out samples\steps_demo.mp4
python pipeline\extract_state.py --video samples\steps_demo.mp4 --out samples\steps_demo.state.json --pad-short-mm 100
python pipeline\eval_synth.py samples\steps_demo.state.json samples\steps_demo.truth.json
```

`eval_synth.py` prints the endpoint error per stitch and, for the steps clip,
how often the detected step matches the scripted one, with a confusion list.
Both pads are 150 × 100 mm, so pass `--pad-short-mm 100` for exact scale.

Generators need `ffmpeg` on PATH to write browser-playable H.264.

## 2. AIxSuture

AIxSuture (free on Zenodo): 314 five-minute overhead
GoPro clips of students suturing, with skill ratings. Licence CC BY-NC-ND 4.0,
so private testing and evaluation only.

1. Copy **one** clip into `data\` (e.g. `data\aix_001.mp4`).
2. First minute only, with debug images:
   ```powershell
   python pipeline\extract_state.py --video data\aix_001.mp4 --out outputs\aix_001.state.json --end 60 --debug-dir outputs\debug_aix_001
   ```
3. Check `outputs\debug_aix_001\`:
   - `1_background_pad.jpg`: red outline on the pad edges, yellow on the incisions.
   - `2_rectified_wounds.jpg`: the pad flattened to a top-down view.
   - `3_last_quiet_stitches.jpg`: detected thread in magenta, punctures as red
     and blue circles, knots as yellow dots.
4. Pad outline wrong? Open the clip in the replica viewer (Replay), click
   **Set pad corners**, tap the 4 corners, run the command it gives you.
5. Run the whole clip (drop `--end`) and open it in either viewer:
   `http://localhost:8000/viewer/tutor.html?state=/outputs/aix_001.state.json&video=/data/aix_001.mp4`

What to look for: are all finished stitches found, are punctures on the thread
ends, does the step badge follow what the hands are doing, and where do the
instrument tips jump around.

### First results (3 clips, 10 Dec 2026)

Clips A31H, A40E and B12G from Package 01, whole 5-minute runs, no hand
tracking, scale assumed (pad came out about 150 x 113 mm on all three).

| clip | pad | wound | frames with wound fully visible | stitches found |
|---|---|---|---|---|
| A31H | correct | 1, correct | 614 / 2859 | 2 |
| A40E | correct | 1, correct | 268 / 2880 | 1 |
| B12G | correct | 1, correct | 50 / 2873 | 3 |

- Pad and wound are now reliable on these clips.
- Stitches are partial. Students keep a hand on the pad almost all the time,
  so the wound is rarely fully visible. Stitches are measured on whatever
  2 mm stretch of the wound is clear, and a track needs 3 sightings to count.
  Some real stitches are still missed, and B12G has at least one false hit.
- Instrument tips and the step badge are rough on real video.

## 3. Your own recordings

Same as AIxSuture. Phone straight above the pad, about 30 cm up, fixed mount,
bright even light, and a few seconds of the empty pad at the start (the
background is taken from the first part of the clip).

## Headless checks

Both viewers expose a hook for scripted screenshots: the tutor has
`window.__ss.seek(t)`, and the replica viewer accepts `?t=12&paused=1`.
