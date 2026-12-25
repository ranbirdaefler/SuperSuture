# Evaluating video-native frontier models for surgical skill assessment from suturing videos

Florian Daefler, preprint, December 2026.
[Paper (PDF)](paper/Daefler_video_native_models_suturing.pdf) · [Extended analyses (PDF)](paper/Extended_analyses.pdf) · Zenodo [doi:10.5281/zenodo.25544575](https://doi.org/10.5281/zenodo.25544575)

We gave two video-native AI models, GPT-6.3 Astra and Gemini 4 Carbon, a surgical rating scale (OSATS) and 126 videos of students suturing a practice pad, and asked them to score and explain each performance. Their scores followed those of human raters closely, but a linear regression on the number of stitches and whether the student had been trained reached an even higher correlation without seeing a video. After adjusting for these two variables, both models still agreed with the raters (beyond-count correlation 0.38 for both, 0.08 for the linear regression), about as much as a single rater and as models trained on the benchmark, although the intervals are wide. Where the two models commented on the same moment of a video, they tended to give the same verdict.

This repository holds the plans, prompts, code, all parsed model replies, model predictions and results. It does not hold the videos, frames or the table of ratings. They belong to the public dataset [AIxSuture](https://zenodo.org/records/7940583) (licence CC BY-NC-ND 4.0) and can be downloaded there. With its label file you can recompute the statistics.

## What is where

| Folder | Content |
|---|---|
| `paper/` | the paper, its source and figures, and a file with extended analyses |
| `plans/` | the main plan, Addenda A to L, and [every change to them](plans/CHANGES.md) |
| `prompts/` | the prompt of the main study (`prompt.md`), its versions for fixed frames, the questions about the dataset, and the prompts for other recordings (`new_datasets/`) |
| `outputs/` | GPT-6.3 Astra: 390 scoring replies and its answers to the questions about the dataset |
| `outputs_gemini/` | Gemini 4 Carbon: 264 scoring replies and four answers |
| `outputs_open/` | Qwen3-VL 8B: 46 scoring replies |
| `predictions/` | I3D, Video Swin-T, Surg-Pico and X-AQA-9B on the videos they were not trained on |
| `read_logs/` | which stretches of video GPT-6.3 asked to see |
| `blind_maps/` | random file names, frame times and cuts |
| `code/` | the analysis, and in `code/training/` the scripts that ran the trained models |
| `results/` | every number in the paper, with [notes on how to read the files](results/README.md) |
| `reviews/` | three internal reviews of a draft of 19 December 2026 that led to later checks |

## Recomputing the numbers

You need Python 3.10 and `OSATS.xlsx` from [AIxSuture](https://zenodo.org/records/7940583). No video, API key or network access is used.

```sh
python -m pip install -r requirements.txt
python code/reproduce_paper.py /path/to/OSATS.xlsx --out local_results
```

This recomputes the main analysis of GPT-6.3 and the linear regression baseline. The other parts have scripts of their own. Each one uses the same 10,000 resamples of students, checks where it can that it reproduces GPT-6.3's values, and writes one file in `results/`.

| Script | What it computes | In the paper |
|---|---|---|
| `paper_numbers.py` | GPT-6.3, the linear regression baseline and a single rater | Tables 1, S1 to S6, Figures 2, 3 and 5 |
| `gemini_arm.py`, `gemini_same_code.py` | the same for Gemini 4 Carbon | Tables 1, S1 to S4, S6, Figures 2, 3 and 5 |
| `sota_arm.py` | trained models on the 46 official test videos | Tables 1, S1 |
| `sota_126.py`, `matched_126.py` | I3D and Surg-Pico on all 126 videos, every model against two raters | Sections 2.2 and 2.3, Table S2, Figure 2, extended analyses |
| `addendum_k.py` | whether both models give the same verdict on the same moment, and agreement on single strengths and weaknesses | Section 2.5, Figure 4, discussion, extended analyses |
| `trained_extras.py` | single runs, reproduction checks and other planned results of the trained models | Supplementary Methods, extended analyses |
| `ceilings.py` | the highest value a model could reach | Table S2, Figure 2 |
| `gemini_leakage.py`, `recall_check.py`, `near_matches.py` | tests for memorised ratings | Table S5, extended analyses |
| `open_arm.py` | Qwen3-VL 8B | Table S6 |
| `addendum_g.py` | how many rated videos the recalibration needs, items, instrument movement | Figure S1, extended analyses |
| `pause_idle.py` | comments on pauses against instrument speed | extended analyses |
| `paper_figures.py` | the figures | |
| `check_paper.py` | quick checks of the code itself | |
| `check_numbers.py` | compares the numbers printed in the paper and in the extended analyses with `results/` | |

```sh
python code/gemini_arm.py       /path/to/OSATS.xlsx --results outputs_gemini
python code/gemini_leakage.py   /path/to/OSATS.xlsx --results outputs_gemini
python code/gemini_same_code.py /path/to/OSATS.xlsx --gemini outputs_gemini
python code/matched_126.py      /path/to/OSATS.xlsx --gemini outputs_gemini
python code/sota_arm.py         /path/to/OSATS.xlsx      # likewise sota_126, trained_extras, recall_check, near_matches, open_arm, ceilings, addendum_g, addendum_k
python code/paper_figures.py    /path/to/OSATS.xlsx
python code/check_numbers.py
```

On 22 December 2026 every script was run from a clean copy of this folder and gave the distributed results again. Without the video features described in [results/README.md](results/README.md), the rows on video-feature probes are left out. They are not used in the paper.

Some scripts are here as a record and cannot run from this folder alone. `run_pilot.py`, `step1__*`, `step2__*`, `addendum__*` and `run_gemini.py` sent the videos to the models, `comment_distances.py` needs the output of the instrument tracker, and `training/` needs the videos and a GPU.

## Please note

* The replies are model output. No surgeon has checked the comments.
* Do not publish the file that `merge_labels.py` can write or `results/addendum_g_disagreements.md`, which `addendum_g.py` writes. Both contain ratings of single videos.
* The models are commercial products that change. The replies date from 17 to 19 December 2026 (GPT-6.3 Astra) and 22 December 2026 (Gemini 4 Carbon).
* `MANIFEST.sha256` lists the SHA-256 of every file.
* Licence: CC BY-NC 4.0.
