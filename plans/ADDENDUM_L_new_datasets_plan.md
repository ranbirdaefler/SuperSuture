# Addendum L: JIGSAWS and real prostate operations, with LASANA in reserve (written before any of these recordings was scored or any of their ratings analysed)

Written 24 December 2026, New York time. Outside the original analysis plan and after all results on AIxSuture were known. Changes since the first version are listed near the end. All but the last were made before the first request, and all before any rating was analysed.

**Used for the paper:** JIGSAWS and the 33 operations (decided at 21:24, before any result on either was known). LASANA is not part of it. Its rules stay here in case it is needed later, for example for the reviewers.

**Question.** Do GPT-6.3 Astra and Gemini 4 Carbon also rate skill well in suturing other than AIxSuture's, real operations included, and how do they compare with trained models that were given no, ten or all rated recordings of the exercise?

**Known before.** All results on AIxSuture, and the published results listed below.

- *Operations:* that the scores run from 18 to 28, how well the raters agree, that scores did not differ between seniority groups (p = 0.48), that they fall with the number of errors (r = -0.53), and that recording 44 shows an experienced consultant and 46 a junior registrar. Of the rating file only the names and the column titles were read. When the format of the published four-fold lists was checked at 21:29, the totals of three recordings (video_03, video_04, video_08) were shown by mistake. The prompts, the run scripts and the rules for reading the result had been fixed by then and were not changed afterwards.
- *LASANA:* the published correlations between duration and score, and four rating rows of the balloon-resection training split that were visible in the dataset's web preview on 24 December. Nothing was computed from them. Figure 13 of its paper, which plots the trained model's scores for the test recordings, has not been looked at.
- *JIGSAWS:* the X-AQA benchmark (arXiv:2611.28548) gave excerpts of it, pooled with a rehabilitation dataset, to Claude Sonnet 5.5, Gemini 3.8 Flash and GPT-6.1 Sol, with Spearman correlations of 0.32, 0.30 and 0.19.

## Data

| | Real operations (RARP-skill) | LASANA, official test split | JIGSAWS |
|---|---|---|---|
| Task | suturing of the dorsal venous complex in robot-assisted removal of the prostate | laparoscopic stitch and knot in a box trainer | robotic suturing (39), knot tying (36) and needle passing (28) on a bench |
| Recordings | 33 from 30 operations, left camera, 8 surgeons | 50, left camera, participants not in the training split | all 103 trials with a rating, left camera, 8 surgeons |
| Mean length | 4:16 (1:40 to 10:32) | 4:30 | 1:53, 0:57, 1:48 |
| Rating | six M-GEARS items, 6 to 30. 20 recordings by two surgeons (Spearman 0.73 between their rankings), the others by one and checked by the other | three of four raters, four items, standardised per rater and averaged | one rater who did not know the surgeon, six items, 6 to 30 |
| Source | videos: SAR-RARP50, University College London, doi 10.5522/04/24932529 and 10.5522/04/24932499, CC BY-NC-SA 4.0. Ratings: github.com/HRL-Mike/SurgFusion-Net, commit 2c3c2f9 | huggingface.co/datasets/nct-tso/lasana, CC BY 4.0 | Johns Hopkins, on request |

**Optional:** LASANA's peg transfer (54) and balloon resection (51), which are not suturing. LASANA's circle cutting is left out because its authors advise against using its skill ratings. The other 188 AIxSuture videos are not scored.

## Fair comparison

Pre-training cannot be made equal. The trained models start from weights learned on Kinetics, and GPT and Gemini from far more. The paper says so. What is held equal is the number of rated recordings of the new exercise, because that is what a training programme has to supply. No model is retrained.

| Rated recordings of the exercise | Trained models, published values (Spearman / mean error unless stated) | GPT and Gemini |
|---|---|---|
| None | **Operations**, after training on 110 rated parts of hysterectomies on the same scale: I3D 0.03 / 2.89, Contra-Sformer 0.03 / 2.66, ViSA 0.06 / 3.10, and with all 33 videos seen without ratings MDD 0.15 / 3.02, DARE-GRAM 0.14 / 2.54, RSD 0.07 / 2.42, CO2A 0.13 / 3.60, CoRe-DA 0.41 / 1.93. **JIGSAWS**, after training on AIxSuture: I3D 0.20 / 4.84, Contra-Sformer 0.14 / 7.45, ViSA 0.07 / 6.12, and with all JIGSAWS videos seen without ratings MDD 0.12 / 5.02, DARE-GRAM 0.29 / 4.80, RSD 0.30 / 4.61, CO2A 0.33 / 5.04, CoRe-DA 0.46 / 4.29 (both arXiv:2603.29666, Table 1) | as they are |
| Ten | **JIGSAWS**, the same with ten rated videos: I3D 0.39 / 4.50, Contra-Sformer 0.34 / 5.20, ViSA 0.32 / 4.48, MDD 0.36 / 4.44, DARE-GRAM 0.40 / 4.14, RSD 0.42 / 4.40, CO2A 0.46 / 4.31, CoRe-DA 0.52 / 3.83 (same paper, Table 2) | same scores, rescaled on ten rated recordings |
| Full training set | **Operations**, four-fold cross-validation, correlation inside each fold and then averaged, best value of each scheme as the authors report it, video only: CoRe with GART 0.57 / 2.02, ViSA 0.60 / 2.10, Contra-Sformer 0.61 / 1.63, CoRe with PECoP 0.71 / 2.28. With optical flow and instrument masks: MAQA 0.80 / 1.36, SurgFusion-Net 0.85 / 1.30 (arXiv:2603.00108, Table II). **LASANA**, Lin's concordance: X3D trained on 232 to 243 recordings, video only, three runs averaged, 0.825 (stitch and knot), 0.796 (peg transfer), 0.838 (balloon resection), mean 0.820 (arXiv:2602.09927v2, Table 5). **JIGSAWS**: ViSA, trained per exercise, 0.81 on surgeons left out of training and 0.90 on trials left out; as one model for the three exercises 0.76 / 2.86 and 0.86 / 2.24 (arXiv:2208.02611, Tables 1 and 3). Surg-Pico, mean over the six items, 0.37 and 0.69 (arXiv:2611.38649, Table 1) | as in the first row |

X-AQA's released model was trained on LASANA but not on JIGSAWS. Running it on JIGSAWS needs a rented GPU. It is not part of this plan and would be reported as exploratory.

## Runs

- **Models and settings** as in the main study: `gpt-6.3-astra` at high reasoning effort with OpenAI's video tool, and `gemini-4-carbon` at thinking level high in its agentic video mode. No system prompt. GPT's recordings go through OpenAI's 8-hour queue and Gemini's through Google's batch queue, which run the same models for less. Version, date, tokens and price of every reply are kept. Each runner stops at a limit that the author sets, and anything it did not reach is reported as not run. For both models together JIGSAWS is expected to cost about US$75 to 95 and the operations about US$35 to 45.
- **Clips** at their own resolution, 15 frames per second, without sound or metadata, under random names. A clip above 480 MB is made again with stronger compression (CRF 28 instead of 23), because OpenAI takes files up to 512 MB. No request names the dataset, the recording or the surgeon.
- **Prompts.** One per exercise, built by `build_prompts.py` from the first study's prompt. Only the description of the exercise, the items with their anchors, the events to count and the number of comments change. LASANA's also ask for the error labels and the failure mark that its raters gave. The anchors shorten the raters' own guides (for the operations the M-GEARS form, supplement of doi 10.1007/s11701-024-02062-x, without its two domains that were not rated, autonomy and energy). No prompt was tried on these exercises before it was fixed.
- **Format check.** One recording per dataset that is not scored, sent to both models and not analysed: one from LASANA's training split per exercise, and `video_05` of the operations, the first without a rating. JIGSAWS has none to spare, so its first suturing trial in the run's random order goes ahead of the others, at the normal speed, and its reply counts. After the check, only technical faults may be mended, and every change is listed here. If a model declines to rate real surgery, that is reported and its prompt is not changed.
- **Order.** JIGSAWS first, then the operations. Every set that is run is reported, and the paper says so if one is added after the results on another were known. The prompts and rules for all of them stay as they are fixed here. One run per recording and model. A reply that is not valid JSON is requested again, up to three attempts, and is then reported as missing. Nothing is rerun for any other reason. A dataset's ratings are opened only when all replies of both models for it are in.

## Scores

The total is the sum of the item scores. For LASANA, a model's totals are standardised within each exercise by their own mean and standard deviation over the scored recordings, which is what the authors did with each rater, and an attempt that the model marks as failed gets -2.5, the authors' value. This uses no ratings.

## Main results

1. **Operations:** Spearman correlation between the total and the surgeons' score over the 33 recordings, as in the published studies.
2. **LASANA:** Lin's concordance with the official score for stitch and knot. If the two optional exercises are scored before any LASANA rating is opened, it is the average over the three exercises. If they are added later, each is reported on its own, with a note that LASANA's ratings had been opened by then, also for the separate study of the metrics.
3. **JIGSAWS:** Spearman correlation between the total and the rater's score over the 103 trials, as in the published transfer study.

**Intervals (95%)**, chosen by simulation (`sim/`):

- *Operations:* Fisher's z with the standard error of Bonett and Wright. It covered the true value in 92 to 96% of simulated cases when up to 30% of the spread came from differences between surgeons, and in 81 to 86% when it was 60%. Which surgeon operated is not published, so this cannot be taken into account, and the paper says that the interval may be too narrow.
- *LASANA:* a jackknife over recordings on Fisher's z (93 to 95%, against 77 to 92% for resampling). LASANA does not say which recordings come from the same person, so these intervals are somewhat too narrow.
- *JIGSAWS:* only eight surgeons, so one surgeon at a time is left out (jackknife on Fisher's z, t with 7 degrees of freedom). It covered the true value in 94 to 96% of cases, resampling surgeons in 88 to 93%, and treating trials as independent in 65 to 86%.

**How they will be read.**

- *Operations.* Lower limit above 0.41: better than every published model that had no rated recordings of this operation. With 33 recordings that needs a true correlation of about 0.75 to be likely (two in three, against one in three at 0.63). Lower limit between 0 and 0.41: the scores follow the surgeons' in real operations, and whether they do so better than CoRe-DA stays open. Lower limit below 0: this set does not show that they follow the surgeons' scores.
- *LASANA.* Lower limit above the trained model's value (0.825 for stitch and knot, 0.82 for the average): better. Upper limit below it: worse. Otherwise the two cannot be told apart, and the paper gives the largest deficit that the interval allows. "On a par" is used only if the lower limit is at most 0.10 below that value. With stitch and knot alone that is likely only at a true agreement of about 0.90 (75%, against 40% at 0.85). With all three exercises, 155 recordings, about 0.85 is enough (87%, against 36% at 0.80).
- *JIGSAWS.* Lower limit above 0.46: better than every published model that had no rated JIGSAWS recordings. Estimate above 0.46 but lower limit below it: higher on these trials, which eight surgeons cannot confirm for others. Estimate below 0.46: not better than the best transfer method.
- If the trained model's scores for LASANA's single recordings become available, from its authors or from Figure 13, the same rule is applied to the paired difference (limits 0 and -0.10), which is more precise.

Both models are reported on every dataset whichever way it comes out.

## Further results

- **Does the first study's recalibration carry over?** It was fitted on 80 AIxSuture videos (raters' total = -6.049 + 1.189 x GPT-6.3's total, and -8.478 + 1.858 x Gemini's, on eight items). It is applied unchanged per item, so for n items the first number is multiplied by n/8. The mean absolute error is reported for the raw totals, after this recalibration, and after rescaling on ten recordings of the new exercise, next to the error of always giving the mean score: on the operations and JIGSAWS (6 to 30), and in LASANA on the raters' own totals before standardising (4 to 20, recordings that no rater marked as failed). On JIGSAWS it is also the fair counterpart for the errors of the transfer methods, because they learned AIxSuture's ratings too. Rank correlations do not change.
- **Single items.** The Spearman correlation of every item on every dataset, and their mean.
- **Ten rated recordings:** a linear regression fitted on ten recordings drawn at random and tested on the others, averaged over 1,000 draws. For Lin's concordance the mean and spread of the ten are matched instead, because a regression shrinks the spread and this metric punishes that.
- **Operations:** the correlation of the totals with the number of errors that the raters counted in each recording, which is a different kind of judgement. For the row of fully trained models, the correlation inside each of the four published folds and then averaged, as their authors do. One value per operation (30), because three operations are split into two recordings.
- **JIGSAWS:** each exercise; and, for the row of fully trained models, the correlation computed as their authors do, inside each left-out group and then averaged. ViSA: inside each surgeon (its 0.81) or each trial number (its 0.90) for every exercise, then over the exercises on Fisher's z. Surg-Pico: per item inside each surgeon (its 0.37) or trial number (its 0.69) over all exercises. Groups with a constant score are left out.
- The difference between the two models' correlations, with the same interval. On the operations it gets a jackknife over recordings, because the formula used there has none for a difference.
- **LASANA:** Spearman correlation and Lin's concordance per exercise, and balanced accuracy for the errors that its authors trained a model for, with their values: needle dropped 0.820 and, if the optional exercises are run, object dropped in view 0.815, balloon opened or damaged 0.922. The other labels are listed.
- **Speed.** Faster operators score higher (Spearman between duration and score -0.91, -0.80 and -0.47 in LASANA), and its authors warn that models may use this. Three checks on every dataset: a regression on duration alone; the partial Spearman correlation between model and raters with ranked duration held constant, within each exercise and averaged; and, for LASANA, the same for a single rater against the other two.
- The average of the two models' standardised totals.

## Leakage

The **operations'** videos have been online since January 2024, but their ratings only since 10 November 2026 (first upload to GitHub at 15:21 UTC), after both models' knowledge ends (GPT-6.3 May 2026, Gemini 4 Carbon March 2026). Earlier papers give summary results only. An earlier private copy cannot be excluded. **LASANA** appeared in February 2026, shortly before both models' knowledge ends. **JIGSAWS** has been online since 2014, so both models may know its ratings.

- *In words only:* what each model recalls of the dataset and of 30 recordings (all 33 operations), and forced guesses of every score from the recording's name.
- *From the picture:* eight JIGSAWS suturing trials, one per surgeon, with the question which dataset, surgeon and trial they show. One clip of the operations and one per LASANA exercise.
- *From the scores:* totals that equal the raters' total more often than ordinary scoring error predicts, for JIGSAWS and the operations. For each, also the largest share of exactly recalled ratings that would still give so few near matches in 5% of cases. In the first study it was 1.5% for GPT-6.3 and 13% for Gemini. Tried on made-up JIGSAWS ratings, this test called recall at p < 0.01 in at most 0.7% of runs without any. It noticed 10% recalled ratings in 70% of runs and 20% in 99%. With only 33 operations it is weaker. False alarms stayed at 0.6% or less, but it noticed 10% in 10 to 26% of runs, 20% in 49 to 74% and 30% in 85 to 96%.

Signs of recall, each at p < 0.01: five or more of the eight JIGSAWS surgeons named correctly (p = 0.001); more exact totals than expected; for LASANA and the operations, guesses from the name that follow the scores. JIGSAWS guesses from the name will probably follow the scores, because the experience of its eight surgeons is printed in many papers. That is reported, but it matters only if a model can also tell the surgeon from the picture. A model with a sign of recall is reported with that warning and not called zero-shot on that dataset.

## Not done

No change of prompts after the first reply, no second run, no editing test, no retraining.

## Changes (24 December 2026, New York time)

The first three were made before the first request. The last was made while the format check was running.

- **19:17.** Three analyses that need no further requests: whether the first study's recalibration carries over, single items, and what the recall test can detect. Prompted by an automated review of the preprint (nextrxiv.org, NR-2026.0868, written by gemini-4-helium).
- **19:36.** The 33 real operations were added, for the same review's question about real clinical videos and because their ratings appeared after both models' knowledge ends. LASANA's peg transfer and balloon resection became optional to save cost, so its main result is stitch and knot unless they are scored before its ratings are opened. The questions about memory were extended to the operations, and LASANA's now name 30 recordings of stitch and knot only. Speed is checked on every dataset. The six earlier prompts are unchanged. The earlier version of this plan is kept in `history/`.
- **20:15.** JIGSAWS runs first and alone, because its files are here and the author wants to decide on the other sets afterwards. Its first recording doubles as the format check. The comparison with ViSA and Surg-Pico now follows how both compute their values, inside each left-out group, by surgeon and by trial number. The difference between the two models was added. The scoring script for JIGSAWS was written and tested on made-up data. Of the JIGSAWS download only the file names, the readme and the first column of the rating lists were read: all 103 rated trials are there (39, 36 and 28), with their left-camera videos. In the release, 20 of these videos are 320 x 240 pixels and the others 640 x 480, and the clips keep that. The runs moved from a Windows PC to a Mac, with the same scripts. The version before this change is kept in `history/`.
- **21:24.** The author decided on JIGSAWS and the operations and left LASANA out of this paper. At that time only Gemini's reply to the format check was in, and no rating had been opened. After the format check of both models (valid replies, no fault to mend) JIGSAWS was started at 21:34 with the scripts of 20:15. OpenAI took the 8-hour queue. The operations run in a folder of their own, so that nothing in the running one is touched. Because the Mac has 19 GB of free space, their videos are downloaded one at a time, and each original is deleted once its clip is made. The clips and the job list are made as before. The start script suggests lower spending limits there, and the packing script waits for all replies. The scoring script for the operations was written and tested on made-up data. It adds the average over the published folds, one value per operation, and the interval for the difference between the models, as described above.

## Code

SHA-256, first 16 digits, when the plan was fixed: `get_rarp.py` 56326a96b4343e09, `get_lasana.py` 5a858ff1c4ac9d56, `prepare.py` b04e3480a329f7e1, `run_gpt.py` 4b6505547f0d5b53, `run_gemini.py` 83a8f0e016d0ba02, `common.py` c0faf3c13c7a6390, `pack.py` 7d8b34f966987fc7, `mac.sh` 7d1b49c544dc61d2, `prompts.json` 9b219c56cf630c80, `probes.json` a98acf2f4f083ae7, `build_prompts.py` 68618ed7201f40ee, `score_jigsaws.py` ce7cdbbc2f2b2872. These are the files of the JIGSAWS run. For the operations the runners, `common.py`, `prompts.json` and `probes.json` are the same, and these are new: `get_rarp.py` 99644b9874e52308, `prepare.py` 31e0e0384c8a48d0, `pack.py` 8931cbf6f673db45, `mac.sh` 7628cfb03e72bd7c, `score_operations.py` 4cb516fb792eacc3. The rating file that it accepts has the hash 8ccbe5867dc7ef08. The prompts' own hashes are in `prompts.json`, and the runners refuse a changed prompt. The scripts were tried on stand-ins for all four services with broken, damaged, refused, failing and malformed answers. If LASANA is used later, its scoring script is written and its hash added here before its ratings are opened.
