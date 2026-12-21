# SuperSuture

**Practise suturing at home with an AI coach.** Put your phone above a suture
practice pad and SuperSuture turns the video into a live, anime-style replica
of the pad, walks you through the stitch you picked step by step, and scores
every stitch (bite, symmetry, angle, spacing, knot placement).

> MVP stage. Works end to end on recorded clips; live mode shows the camera and
> hands only. Practice pads only, never real wounds.

The repository has two parts. The **SuperSuture app** (`pipeline/`, `viewer/`) turns
overhead video into a replica, a tutor and per-stitch scores. The **research
release** (`osats_gpt63/`) holds everything behind our preprint on scoring
suturing videos with GPT-6.3 Astra; see [Research](#research-gpt-63-astra-as-a-suturing-skill-rater).

![Tutor view](docs/img/tutor.png)

![Replica viewer](docs/img/replica.png)

## How it works

```
overhead video ──► pipeline/extract_state.py ──► <clip>.state.json ──► viewer (replica + tutorial + scores)
```

Everything after the camera is expressed in **millimetres on the pad**, so the
viewer, the metrics and the tutorials never deal with camera pixels. See
[docs/ARCHITECTURE.md](docs/ARCHITECTURE.md).

| Stage | What it finds | How (v0) |
|---|---|---|
| Pad | the pad's 4 corners, px→mm homography | colour clustering + edge refinement, any rectangular pad, no template |
| Wounds | incision centre-lines | black-hat filter on the flattened pad |
| Hands | 21 landmarks per hand | MediaPipe (optional) |
| Instruments | needle driver + forceps tips | steel-coloured elongated blobs (heuristic) |
| Stitches | entry, exit, knot | new thread crossing the wound, measured only on "quiet" frames |
| Steps | approach > bite > pull > tie > done | state machine on the driver tip vs. the wound |
| Scores | bite, asymmetry, angle, spacing, knot offset | geometry in wound coordinates |

## Quick start (Windows)

```powershell
git clone https://github.com/ranbirdaefler/SuperSuture
cd SuperSuture
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
```

Then double-click **`start_viewer.bat`** (or run `python serve.py`) and open:

- **http://localhost:8000/viewer/tutor.html**: the tutor. Pick a stitch, watch
  the tutorial advance by itself, see a "next stitch here" target, coaching per stitch.
  Loads the bundled `samples/steps_demo` clip.
- **http://localhost:8000/viewer/**: the replica viewer with Demo / Replay / Live
  modes, hand skeletons, and pad-corner picking.

The `samples/` folder ships two synthetic clips with their state files and
ground truth, so both pages work straight after cloning.

## Run it on your own video

```powershell
copy path\to\clip.mp4 data\
python pipeline\extract_state.py --video data\clip.mp4 --out outputs\clip.state.json --debug-dir outputs\debug_clip --end 60
```

Open `http://localhost:8000/viewer/tutor.html?state=/outputs/clip.state.json&video=/data/clip.mp4`
(same query string works on `/viewer/`).

Useful flags:

| flag | meaning |
|---|---|
| `--pad-mm 150` | real length of the pad's long side (scale is assumed until you give it) |
| `--pad-short-mm 100` | real short side, if known (otherwise estimated from the video) |
| `--pad-corners "x,y;x,y;x,y;x,y"` | skip auto-detection. The viewer's **Set pad corners** button writes this for you |
| `--start / --end` | analyse a time window (seconds) |
| `--fps 10` | analysis frame rate |
| `--no-hands` | skip MediaPipe (e.g. if it won't install) |
| `--debug-dir DIR` | write debug images: pad outline, flattened pad, detected thread |

Recording tips: phone straight above the pad, about 30 cm up, steady mount,
bright even light, landscape, 1080p or 4K. See [docs/TESTING.md](docs/TESTING.md)
for the AIxSuture workflow.

## Research: GPT-6.3 Astra as a suturing-skill rater

`osats_gpt63/` contains the preprint *Assessing suturing skill from video with
GPT-6.3 Astra: agreement with human raters and evaluation of timestamped
explanations* (Daefler, December 2026;
[PDF](osats_gpt63/paper/Daefler_more_than_counting_stitches.pdf)) and everything
behind it, archived at Zenodo as
[doi:10.5281/zenodo.25466585](https://doi.org/10.5281/zenodo.25466585). It is
the same file set as the Zenodo record: the protocol and later analysis plans,
prompts, parsed model responses, video-tool read logs, analysis code, derived
results, the manuscript with its figures, and a SHA-256 manifest.

On AIxSuture's official test split, a straight-line fit on stitch count and
training status already correlates with the raters' score at r = 0.937, so the
study's main metric is agreement beyond stitch count and training status.
Given only the OSATS rubric, GPT-6.3 Astra reached 0.49 [95% CI 0.21, 0.65] on
the 46 test videos and 0.32 [0.07, 0.54] on 80 further videos, and its
timestamped observations can be checked against the video.

Reproduce the statistics (Python 3.10; no API key, network access or video
needed):

```sh
cd osats_gpt63
python -m pip install -r requirements.txt
python code/reproduce_paper.py /path/to/OSATS.xlsx --out local_results
python code/open_arm.py /path/to/OSATS.xlsx        # open-weights model arm
sha256sum -c MANIFEST.sha256                        # optional, Linux/macOS: check every file
```

`OSATS.xlsx` is AIxSuture's label file, from
[Zenodo record 7940583](https://zenodo.org/records/7940583) (CC BY-NC-ND 4.0);
it is not redistributed here. [osats_gpt63/README.md](osats_gpt63/README.md)
says what each script reproduces, which rows need the frozen V-JEPA features,
and how the model runs were made.

## Detector comparison (instrument keypoints)

`run_all_baselines.bat` trains and runs the comparison detectors one after
another on the same training students and saves their detections on the val
and test students in our format for scoring. It takes many hours on one GPU,
and each step is skipped once its results exist.

| Script | Model |
|---|---|
| `train_dino.bat` | DINOv3 ViT-B heatmap detector (`pipeline/dino_kp.py`, our code) |
| `baseline_jmees.bat` | OSS 2025 Task 3 winner (team Jmees), their code and recipe |
| `train_samedata.bat` | our YOLO detector retrained on exactly the baselines' data |
| `baseline_medisc.bat` | team MediSC_OyeSS (RTMDet + HRNet-W32), in its own Python 3.10 env |

The baselines' code is downloaded at a pinned commit into `third_party/` by
`pipeline/baselines/fetch_repo.py`; nothing from those repositories is
committed here. Run `train_gpu.bat` once first to set up `.venv`.

## Repository layout

```
pipeline/
  extract_state.py          video -> state.json (CLI)
  supersuture/              pad, wounds, stitches, tools, hands, phases, metrics, geometry
  make_synthetic_video.py   synthetic clip: 5 stitches, ground-truth positions
  make_steps_video.py       synthetic clip: 4 stitches + ground-truth step timeline
  eval_synth.py             score a state file against synthetic ground truth
  dino_kp.py                DINOv3 keypoint detector (train / dump)
  baselines/                data converters and runners for the comparison detectors
viewer/
  index.html, js/           replica viewer (Demo / Replay / Live)
  tutor.html, tutor/        tutor (stitch catalogue, auto-advancing tutorial, coaching)
  vendor/                   three.js r170 (bundled, works offline)
samples/                    synthetic clips + their state files + truth
serve.py                    local server with video seeking (HTTP Range)
docs/                       architecture, state format, testing, roadmap
osats_gpt63/                research release for the GPT-6.3 Astra preprint (see its README)
```

## Current accuracy (synthetic clips)

| clip | stitches | endpoint error (median / max) | step agreement |
|---|---|---|---|
| `samples/synthetic` | 5 / 5 | 1.1 / 3.2 mm | n/a |
| `samples/steps_demo` | 4 / 4 | 0.8 / 3.4 mm | 67 % of active frames |

Real-video numbers come next (AIxSuture). Reproduce with
`python pipeline\eval_synth.py samples\steps_demo.state.json samples\steps_demo.truth.json`.

## Docs

- [Architecture](docs/ARCHITECTURE.md): pipeline stages, coordinate frame, viewers
- [State format](docs/STATE_FORMAT.md): every field in `state.json`
- [Testing](docs/TESTING.md): synthetic clips, AIxSuture, debug images
- [Roadmap](docs/ROADMAP.md): what's next and known limits

## Data and licences

- AIxSuture is CC BY-NC-ND 4.0: fine for private testing and evaluation. Don't
  train product models on it or redistribute it. `data/` is git-ignored for this reason.
- three.js is MIT (`viewer/vendor/THREE_LICENSE.txt`). MediaPipe is Apache-2.0.

**Training on practice pads only. SuperSuture does not analyse real wounds and
gives no clinical advice.**
