# Addendum I: trained models on the 126 videos that GPT-6.3 scored (specified before training)
Written 2026-12-21, 22:20 UTC, before any of the four training runs below was started. Outside the original analysis plan. Addenda F and H stay in force: the 46 official test videos remain the main table and the only place where results are compared with published ones.

## Why
On the official test split (23 students) the beyond-count correlation cannot separate GPT-6.3 from the trained models. The interval for GPT-6.3 minus I3D is about 0.5 wide, and the raters' own leftover scores agree poorly there (mean correlation between raters 0.13, against 0.42 over all 157 students). GPT-6.3 has already scored 126 videos of 63 students: the 46 test videos and the 80 videos of the replication set. This addendum adds trained-model predictions for those 80.

## What was known when this was written
- GPT-6.3's scores and results on all 126 videos (beyond-count correlation 0.49 on the test split, 0.32 on the replication set, 0.38 on both).
- On the 46 test videos: Surg-Pico seeds 0, 1 and 2 (0.09, 0.15, 0.12; mean of the three 0.13), I3D run 1 (0.38) and X-AQA (-0.05). GPT-6.3 minus I3D run 1 was 0.11 [-0.19, 0.35], and minus Surg-Pico 0.36 [-0.03, 0.69].
- The V-JEPA probes' out-of-fold results on the replication set.
- I3D run 3 finished at 22:18 UTC; its result has not been looked at.
- No prediction of I3D or Surg-Pico for any replication video has been looked at, and none exists from a model that had not used that video for training or for choosing its epoch.

## Design
- 46 test videos: the predictions of the official-split runs (Addenda F and H).
- 80 replication videos (40 students): two rounds of 20 students each. The 40 students are sorted and shuffled with Python's random.Random(20261221); the first 20 are held out in round 1 and the other 20 in round 2. In each round the remaining 137 students are sorted and shuffled with random.Random(20261221 + round); the first 24 (48 videos) are the validation set and the other 113 (226 videos) the training set. The official split has 110 training students (220 videos) and 24 validation students (48 videos), so the models see about as much training data as in the published setting.
- Both videos of a student are always in the same part, so no prediction comes from a model that was trained or selected on that student. The official test videos may be training videos in these rounds; the models trained here never predict them.
- The lists are in plans/rounds_addendum_I.json (sha256 4dec74feef303bec02c44ff908a10ec5cfb03904242a0f76bd68e12d18b2a1a1).

## Models
One run per round for each model, with nothing changed except the lists:
- I3D: the recipe of Addendum H.
- Surg-Pico: the recipe of Addendum F (the authors' official-split settings, labels capped at 4, the epoch with the lowest validation expected cost), seed 0.

Video Swin-T and X-AQA are not run here. A run that crashes is started again from the beginning with the same settings, and this is reported. No run is repeated because of its result.

For the 126 videos each model is represented by one run throughout, as GPT-6.3 is: I3D run 1 and Surg-Pico seed 0 on the test videos, chosen now because they were the first, and the round's single run on the replication videos. The average of three runs on the test videos, with the same round predictions, is a secondary analysis.

## Measures
All as in code/paper_numbers.py, over the 126 videos.
- Main: the beyond-count correlation (partial Spearman correlation with the raters' mean GRS after removing ranked stitch count and training status). The paper's term for video set gets three levels instead of two (test split, round 1, round 2), because the three parts are predicted by different trained models. GPT-6.3 is recomputed with the same term, so every difference compares like with like.
- Also: the same after removing stitch count only; the Spearman correlation with the GRS; and the main measure on the 80 replication videos alone.
- Sensitivity: the paper's two-level term, and predictions standardised within each of the three parts before pooling.
- Differences (GPT-6.3 minus the model): paired bootstrap of students within the three parts, 10,000 resamples, seed 20261219, percentile intervals.

## Rule for adding videos
The rule is applied to GPT-6.3 minus I3D on the main measure. The data may be looked at twice, at 63 students and later at 157, so the interval that decides is 97.2% (critical value 2.20) at each look. With these group sizes that keeps the chance of a false difference at either look at about 5%. The usual 95% intervals are reported as well.
- If the 97.2% interval excludes zero, the comparison stops at 63 students.
- If it includes zero, the comparison is reported as unresolved at 63 students, and the plan is to extend it to all 157: GPT-6.3 scores the videos it has not seen, with the same prompt and settings, and I3D and Surg-Pico predict them in further rounds of the same kind. The 10 development videos, which were used to choose the prompt, stay out of the main analysis.
- The extension needs the author's approval of its cost. If it is not carried out, the comparison stays "unresolved" in the paper.
- Both looks are reported, whatever the second one shows.

An interval that includes zero is not evidence that two models are equally good, and it will not be described that way.

## Checks
- Before training: each round's lists are rebuilt through the authors' own data code and compared with the file, and no student may appear in two parts.
- After training: every replication video has exactly one prediction per model, and code/sota_arm.py must still reproduce the released GPT-6.3 values.

## Run log
- 22 December 2026, 05:35 UTC: Surg-Pico round 2 was moved from the first rented server to the second (both Nvidia H100), so that it does not have to share a GPU. The code, the package versions and the decoded clips are checked to be the same on both before the round starts. No round had been scored at that time.
