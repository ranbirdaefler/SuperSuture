# Pre-registration: GPT-6.3 Astra as an OSATS rater on AIxSuture

Dec 17, 2026 · @Florian Daefler

## Summary and status

The study asks what a frontier video model measures when it rates surgical skill: real technique, or the suture count that already explains most of the human score. The protocol below is frozen before any run on the official AIxSuture test split.

- **Model:** GPT-6.3 Astra (`gpt-6.3-astra`), zero-shot, native video input.
- **Primary question (H1):** does its global rating score (GRS) carry skill information beyond the number of sutures?
- **Seen so far:** 10 development clips from the train and val splits only (Phase 0+1, disclosed below). No test-split clip has been sent to the model.
- **First run:** the 46-video test split, then a gate decides whether the full dataset is run.

**Gate A passed on Dec 17, 2026** (46 test videos): r = 0.913 \[0.885, 0.944\], H1 partial Spearman = 0.49 \[0.21, 0.65\] vs frozen V-JEPA −0.09. Results file: `step1/GATE_A.md`.

**Step 2 done on Dec 17, 2026** (80 train/val videos): H2 supported, 0.30 \[0.06, 0.52\] on 63 pairs, p = 0.008; H3 supported narrowly, ICC difference −0.012 \[−0.052, 0.025\], non-inferiority p = 0.031 (Holm thresholds 0.025 and 0.05). Results file: `step2/STEP2_RESULTS.md`.

## Background and motivation

On AIxSuture, a regression on suture count and PRE/POST timepoint already reaches r = 0.936 with the human GRS on the test split, close to the reliability ceiling (ICC(3,3) = 0.928, so r cannot exceed about 0.963). Our earlier experiments showed that learned video features do not get past this shortcut.

- **Frozen V-JEPA 2.1 features** (ridge, 5×5 student-grouped CV): r = 0.746. Partial Spearman with GRS controlling sutures and PRE/POST = 0.13. Within-student change, controlling the change in sutures, = −0.01.
- **Motion features from our tracker:** 1 of 10 pre-registered features passed the gate (driver–forceps lead-lag); R² gain over sutures + time = +0.004.
- **PRA** (published state of the art, fine-tuned V-JEPA 2.1 ViT-B, test split): r = 0.908 ± 0.01, macro-F1 = 0.829 ± 0.056.

A [systematic evaluation of earlier vision-language models across surgical tasks](https://arxiv.org/abs/2504.02799) found proprietary models weakest on skill assessment. GPT-6.3 Astra differs in two ways that matter here. It reads video natively, choosing its own time windows, frame rates and crops, and it reasons before scoring. Each choice of window is logged, which makes its attention inspectable.

## Data

AIxSuture (Peters et al., Int J Surg 2023) has 314 overhead videos of about 5 minutes from 157 medical students, each recorded before (PRE) and after (POST) training in one of three arms of a randomized trial: head-mounted display, e-learning, tutor-led.

- **Labels:** three raters (A, B, C) scored every video on 8 OSATS items (1–5). GRS = sum of items (8–40). The target is the mean of the three raters; per-rater scores are kept for H3.
- **Splits:** the official student-grouped split. Train + val = 268 videos, test = 46 videos (23 students, 23 PRE/POST pairs).
- **Classes for macro-F1:** novice / intermediate / proficient, using the same GRS cut points as PRA and our earlier experiments.
- **Exclusions:** none for GPT-6.3. Comparisons with our tracker-based models use their 43-video test subset (E04A, F10I and I33C failed tracking QC), reported alongside the full 46.
- **Input video:** re-encoded to 960×540, 15 fps, no audio (the originals have none), metadata stripped, file names randomised.
- **Licence:** CC BY-NC-ND 4.0. Clips go to the API for non-commercial research evaluation only. Modified clips (masked, mirrored, spliced) are not redistributed.

## Frozen protocol

Every primary score comes from one zero-shot call per video with these settings, unchanged from development run C1.

| Setting | Value |
| --- | --- |
| Model | `gpt-6.3-astra`, Responses API |
| Video access | `video_read` tool, server execution; the model chooses windows, frame rates and crops |
| Reasoning effort | high, with detailed reasoning summary |
| Prompt | `prompt.md`, SHA-256 prefix `7050d0caa97563f9` (545 words): 8 OSATS items with standard anchors, located observations, counts block, coaching, how-I-looked |
| Information withheld | suture count, PRE/POST, group, student, dataset name |
| Output | one JSON object; GRS = sum of item scores (checked: identical in all development runs) |
| Repeats | one run per video for the primary analysis; a second run on a random 10 of the 46 test videos for reliability |
| Failures | retry up to 3 times; a video still without valid JSON is reported as missing, never imputed |

No prompt change, few-shot example or calibration enters the primary analysis. Calibration is a secondary analysis fitted on train-split runs only.

## Hypotheses

H1 is the single primary hypothesis; everything else is secondary (H2–H4, confirmatory with Holm correction) or exploratory (H5–H7, no correction, labelled as such).

| ID | Hypothesis | Status | Data |
| --- | --- | --- | --- |
| H1 | GPT GRS correlates with human GRS after controlling for suture count and PRE/POST (partial Spearman > 0), and more strongly than frozen V-JEPA does (reference 0.13) | Primary | Test split, 46 |
| H1b | GPT matches PRA on the test split: lower 95% bound of r ≥ 0.858 (PRA 0.908 minus a 0.05 margin); macro-F1 reported against 0.829 | Secondary | Test split, 46 |
| H2 | Within a student, the PRE→POST change in GPT GRS tracks the change in human GRS after controlling for the change in sutures (partial Spearman > 0) | Secondary | All 157 pairs |
| H3 | GPT agrees with each human rater at least as well as the raters agree with each other: mean ICC(2,1) GPT–rater ≥ mean rater–rater minus 0.05 | Secondary | All 314 |
| H4 | Re-running the trial’s group comparison with GPT scores in place of human scores gives the same sign for every group contrast, with each GPT estimate inside the human estimate’s 95% CI | Secondary | All 314 |
| H5 | The model reads more densely (frames per second of video) during tracker-defined needle passes and knot tying than during idle periods | Exploratory | Tracked videos |
| H6 | Its explanations are faithful: masking the windows it cited changes GRS more than masking equal-length windows it did not cite | Exploratory | 40 test videos |
| H7 | Process and product items separate: swapping in another video’s final frames moves FINAL\_QUALITY more than MOTION, INSTRUMENT and FLOW | Exploratory | 20 videos |

Expected from development, stated in advance: GPT over-scores RESPECT (about +1 point) and over-scores the weakest performers. These are reported, not corrected, in the primary analysis.

## Analysis plan

All confidence intervals are 95%, from 10,000 bootstrap resamples of students (both videos of a student move together). Tests are one-sided in the stated direction at α = 0.05.

- **H1.** Rank-transform GPT GRS, human GRS, suture count and PRE/POST; residualise each GRS rank on the other two by least squares; Spearman of the residuals. Compare with frozen V-JEPA’s train+val→test predictions on the same videos by a paired bootstrap of the difference. Also reported: the same partial correlation for each human rater against the mean of the other two, as a human reference.
- **H1b.** Pearson r, MAE, bias and macro-F1 on the 46 test videos for GPT, the shortcut (sutures + time), frozen V-JEPA, the glass box and PRA (published figures only). The 43-video subset is reported for the tracker-based models.
- **H2.** For each of 157 students: Δ = POST − PRE for GPT GRS, human GRS and sutures. Partial Spearman of ΔGPT with Δhuman controlling Δsutures. Same for frozen V-JEPA (CV predictions) as a reference.
- **H3.** ICC(2,1), absolute agreement, for every rater pair and for GPT with each rater. Leave-one-rater-out: replace each rater by GPT and compare the panel’s ICC(2,3) with the original. Repeated for each OSATS item.
- **H4.** The trial’s comparison as ANCOVA, POST GRS \~ PRE GRS + group, and the PRE→POST change by group; fitted once on human means and once on GPT scores. Contrasts are compared raw and standardised (in human-score SD units).
- **H5.** Per second of video: frames the model read, against tracker phases (needle pass, knot tying, idle). Mixed model with a random intercept per video.
- **H6.** Client-mode execution serves frames ourselves. Cited windows = observation windows plus evidence timestamps ±2 s. Control = random uncited windows of equal total length. Paired Wilcoxon on |ΔGRS| (masked vs unmasked); the unmasked score is the mean of two runs so retest noise is not counted as an effect.
- **H7.** Replace the last 10 s of video A with the last 10 s of video B (B chosen 10+ GRS points away). Compare the change in FINAL\_QUALITY with the change in MOTION, INSTRUMENT and FLOW.
- **Reliability.** Test–retest ICC and mean absolute difference on the 20% repeat sample.

Multiple comparisons: Holm across H2–H4. Item-level and exploratory results carry no correction and are labelled.

## Gates and decision rules

The test-split run decides how much more is spent. Each outcome leads to a paper; only the framing changes.

1. **Gate A, after the 46 test videos.** Pass = H1 partial Spearman lower CI bound > 0 **and** point estimate above frozen V-JEPA’s on the same videos **and** Pearson r ≥ 0.85.
   - Pass → run the remaining 268 videos (H2–H4), then the faithfulness and splice experiments (H6, H7). Framing: a frontier video model as a valid OSATS rater.
   - Fail on H1 only → run the remaining videos for H2 and H3 but skip H6 and H7. Framing: frontier models also rely on the suture count, an extension of the shortcut audit.
   - Fail on r (< 0.85) → stop. Report the test split, probes and reliability as a short negative result.
2. **Gate B, after the full dataset.** H6 and H7 run only if test–retest mean absolute difference ≤ 1.5 GRS points; otherwise masking effects could not be told apart from noise.
3. **Stop rule for spend.** The runner never starts a job that could push the running total past the budget set for that step.

## Contamination and robustness

The model’s documented knowledge cutoff is May 18, 2026; AIxSuture has been public since 2023, so training exposure cannot be ruled out and is bounded instead.

- **Memorisation probe (done in development).** Text-only: asked for dataset facts and for GRS, suture count and PRE/POST of 30 video IDs. It claimed none and reported no recall.
- **Recognition probe (done).** Shown 2 clips: no dataset, study or institution recognised. It did read the video ID handwritten on the practice card, so randomising file names does not blind the input. Reported as a limitation.
- **Masked-ID arm (new).** The 10 test videos in the repeat sample also get one run with the ID label blurred. The masked-vs-original difference is compared with the repeat-vs-original difference on the same videos; a larger shift is reported as possible leakage. Primary analysis uses unmasked video.
- **Mirror and colour invariance (done on 6 clips).** Mirrored and colour-shifted copies scored +0.9 GRS higher on average and slightly worse against the human scores (MAE 5.33 vs 4.42). No advantage for the original video.
- **Post-cutoff external data (planned).** New practice-pad recordings made after the cutoff and rated blind by surgeons, if raters can be found. Not required for any gate.

## Development data already seen

Ten videos were used to choose the protocol (Dec 17, 2026; 49 model calls; $32 including the pilot). All come from train (9) or val (1, B61D); none is in the test split. They will be scored again in the full run and are flagged in every analysis that includes them.
Release note: human GRS and shortcut values were removed under the dataset licence.


| Video | Split | GPT (C1) |
| --- | --- | --- |
| D44W | train | 11.5 |
| C42I | train | 10.5 |
| B61D | val | 20.5 |
| Q11K | train | 21.5 |
| A88O | train | 21.0 |
| P52T | train | 25.5 |
| O96T | train | 24.5 |
| C46R | train | 28.5 |
| B68G | train | 28.5 |
| F75X | train | 32.0 |

The set was chosen to include the largest shortcut errors, so its accuracy figures are not estimates for the dataset. Arms compared there: high vs medium reasoning effort (MAE 3.77 vs 4.82, cost $0.79 vs $0.36 per video) and with vs without the counts block (3.77 vs 4.42). High effort with the counts block was kept; no prompt wording was changed after any result.

## Run schedule and budget

About $390 in total at the development cost of $0.79 per video, spent in four steps that each depend on the one before.

| Step | Runs | Est. cost | Unlocks |
| --- | --- | --- | --- |
| 1. Test split | 46 primary + 10 repeats + 10 masked-ID | $52 | Gate A |
| 2. Remaining videos | 268 | $212 | H2, H3, H4, H5 |
| 3. Faithfulness masking | 40 videos × (1 extra unmasked + cited-masked + uncited-masked) | $96 | H6 |
| 4. Process–product splice | 20 videos × 2 | $32 | H7 |

Step 3 needs client-mode execution (serving frames ourselves), about two days of engineering, built while step 2 runs. Target: arXiv preprint after step 2 if Gate A passes, with steps 3–4 added for the MIUA 2027 submission (deadline March 24).

## Deviations log

Any change to this plan after the first test-split call is recorded here with its date and reason, and reported in the paper.

| Date | Change | Reason |
| --- | --- | --- |
| 2026-12-17 | Repeat and masked-ID sample drawn only from test videos whose ID card the pad detector located (seeded draw). H50P and O74E replaced by J83Z and A40E; J83Z then replaced by U88X. Final sample: A40E, C33I, C48S, E39Z, J96P, N85I, N99Z, O75S, U88X, X38A. | Blur box placed from the detected card: for H50P and O74E the detector found the whole mat, and in J83Z the card moves during recording, so the ID stayed readable. Fixed before any test-split call; every masked video checked at 5 s, 150 s and the end. |
| 2026-12-17 | Gate A confidence intervals computed with 3,000 bootstrap resamples instead of 10,000. | Runtime on the analysis machine. Reported paper numbers will use 10,000; the gate decision does not depend on it (all bounds far from their thresholds). |
| 2026-12-17 | Background wording: “time” in the shortcut model clarified as the PRE/POST timepoint. | The shortcut regresses on suture count and PRE/POST, not on recording duration. |
| 2026-12-17 | Step 2 reduced from all 268 remaining videos to 40 train/val students (80 videos), drawn at random with a fixed seed, stratified by trial arm, excluding students of the 10 development videos. H2 and H3 are tested on test + these students (63 pairs, 126 videos); calibration is fitted on these 80 and evaluated on test. H4 (trial replication) becomes future work. | Cost ($68 instead of about $230). Decided from power alone after Gate A: H2 on the 23 test pairs gave 0.37 \[−0.15, 0.79\]; 63 pairs give about 80% power at a true partial of 0.3. No result on these 80 videos had been seen. H4 needs most of the 157 students to be meaningful. |
| 2026-12-17 | H5 phases: knot tying = detected wrap throws ±2 s; idle = both tool speeds below 5 mm/s (1 s median); everything else = other active. Needle passes are not a separate phase, and the analysis uses tracker-QC videos with all three phases (51 of 119). Mixed model replaced by per-video paired differences with bootstrap CIs, plus a tool-speed-quintile sensitivity analysis on all 119. | The tracker does not separate needle passes, and throws are detected in only part of the videos. The pre-registration did not fix an idle threshold. |
