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

## 4. Training the instrument model

The colour rule in `tools.py` is a placeholder. The learned tracker marks
tip/joint/back on the needle driver and forceps and point/middle/tail on the
needle (see `docs/img/tool-keypoints.png`).

1. Label: `http://localhost:8000/viewer/label.html`, open a clip from
   `data\train\`, click the points, N for the next frame (10 s jump), Export
   into `data\labels\`.
2. Build the sets (train clips and test clips go to different folders):
   ```powershell
   python pipeline\labels_to_dataset.py --labels data\labels\aix_A36O.labels.json --video data\train\aix_A36O.mp4 --out datasets\tools
   python pipeline\labels_to_dataset.py --labels data\labels\aix_A31H.labels.json --video data\aix_A31H.mp4 --out datasets\tools_test
   ```
3. Train (needs `pip install ultralytics`; CPU works, slowly):
   `python pipeline\train_tools.py --data datasets\tools --val datasets\tools_test`
   The best weights go to `pipeline\models\tools.pt`, which `extract_state.py`
   then uses automatically (`--tools-model` to point elsewhere).
4. Speed up labelling with the model's guesses:
   `python pipeline\prefill_labels.py --video data\train\aix_A59Z.mp4 --out data\labels\aix_A59Z.prefill.json`,
   then Import it in the label page and correct each frame.

Split by clip, never by frame: neighbouring frames are near-duplicates.

`build_datasets.py` also **propagates** each training label 0.2, 0.4, 0.6 and
1.0 s before and after with optical flow, keeping a neighbour only if every
tool keeps at least 2 points that track forwards and backwards within 2.5 px
(about 2.3x the frames on C48S). Test clips are never propagated.

**Pseudo-labels and the review queue** (`pseudo_label.py`, step 0 of
`train_gpu.bat`): the current model runs on every unused AIxSuture clip
(extracted to `%USERPROFILE%\SuperSutureData\pool`, outside OneDrive) every
2 s. A frame becomes a training label only if driver and forceps are both found
(box >= 0.25, all points >= 0.5), the tools are straight, the same tips are
found 0.2 s before and after, and nothing half-confident is in the frame; up to
25 per clip go to `datasets\pseudo` (stage 1 only; the close-up stage still
trains on human labels). The 8 frames per clip the model is least sure of go to
`data\labels\<clip>.prefill.json`: open the clip from the pool folder in the
label page, Import, correct, export as usual. Box scores run low with this
model: detections at 0.2 were correct on checks, hence the 0.25 cut.

The learned tracker (`ModelToolTracker`) filters detections by **shape and
time**: tip, joint and back must lie roughly on a line (angle at the joint
>= 135 deg; labels sit at 170+), the tip-to-back length must stay within 40 %
of the tool's running median, a needle can't be longer than its full size,
big jumps need a second frame to agree, and a tool that vanishes coasts for
up to 4 analysis frames (`"coast": true`) instead of disappearing.

**On a PC with an NVIDIA GPU**, `train_gpu.bat` does everything: sets up
`.venv` with CUDA PyTorch, runs `build_datasets.py` (clips in `data\train\` ->
training set, clips directly in `data\` -> test set), trains the medium pose
model at 1280 px, and prints `eval_tools.py` scores for the test clips.

Current split (OSATS.xlsx maps each video to PRE/POST course): train =
A36O, A59Z, C33I (before) + A83X, B36R, C48S, A99X, A41X (after); test = A31H,
A40E, B12G (before) + C56Y (after).

## Headless checks

Both viewers expose a hook for scripted screenshots: the tutor has
`window.__ss.seek(t)`, and the replica viewer accepts `?t=12&paused=1`.

## Needle close-up model (stage 3, heatmaps) and keypoint HOTA

`pipeline/needle_hm.py --build --train` cuts 448 px full-resolution crops
around the labelled driver tip, forceps tip and needle (with the same window
0.1 s earlier for a motion channel) and trains a ResNet34 heatmap model
(`supersuture/needle_hm.py`, own PyTorch code, not AGPL) that outputs point /
middle / tail heatmaps and a "needle in this crop" probability. When
`pipeline/models/needle_hm.pt` exists, the tracker, `eval_tools.py` and
`dump_detections.py` use it whenever stage 1 finds no needle (it replaces the
YOLO-seg needle model). `--eval` scores it alone on the test clips.

`pipeline/hota_kp.py` computes keypoint HOTA as in the EndoVis 2025 OSS Task 3
TrackEval fork (sigma 10 px, mean distance over keypoints, 19 alphas) on
replays of the live tracker over `dump_detections.py` output; it also prints
HOTA at 15 / 20 px, tips-only (`--kps 0`) and per-point errors (px, and pad mm
where `outputs/<clip>.state.json` exists).
