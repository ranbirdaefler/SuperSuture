# Every change to the plans

The main plan was written on 17 December 2026, before any official test video was scored (`MAIN_PLAN_rev20.md`, with its own log of changes). Later analyses have plans of their own, Addenda A to K, each written before its own runs. This file lists where the study departed from them and when.

**When** tells what was known at the time of the change.

* **before** – no test video had been scored
* **after test** – the 46 test videos had been scored, the 80 replication videos had not
* **after main** – GPT-6.3's main results on all 126 videos were known

## Main plan

| Planned | Done | When |
|---|---|---|
| Agreement beyond the count: rank the leftover scores once more, then correlate them | The leftover ranks are correlated directly, which is the usual partial rank correlation (BCC in the paper). The planned version gives 0.47 on the test videos and 0.34 on the replication videos, against 0.49 and 0.32 | after test |
| Compare this agreement with the earlier predictions of a frozen video encoder (V-JEPA 2.1) | The encoder's predictions were fitted anew with nested cross-validation. They are in the extended analyses, not in the paper | after test |
| Show that the correlation with the raters is not more than 0.05 below that of PRA (lower limit at least 0.858) | The lower limit was 0.885, so the criterion was met. The paper reports both correlations without this test, because PRA's predictions for single videos were not available | after main |
| Score all 314 videos (157 students) once the test videos had passed the first gate | 80 replication videos of 40 students, drawn at random within teaching methods. Improvement within students and agreement as a rater therefore rest on 63 students and 126 videos. The number was chosen for statistical power after the test videos' estimate of improvement had been seen | after test |
| Repeat the trial's comparison of teaching methods with the model's scores | Not run, because it needs most of the 157 students. Holm's correction covers two outcomes instead of three | after test |
| Fit the regression of the scores on training videos only | Fitted on the 80 replication videos, which come from the training and validation parts | after test |
| Score the ten development videos again in the full run | Not scored again. They stay outside the test and replication sets, but are among the 268 videos on which the baseline was fitted | after test |
| Repeat and blur ten test videos drawn at random | Drawn from the test videos whose identifier card the detector had found. Three draws were replaced because the blur would have missed the card | before |
| 10,000 bootstrap resamples | 3,000 at the first gate. Every reported number uses 10,000 | after test |
| Agreement as a rater: one-sided test at 5% with Holm's correction over three outcomes | The test gave p = 0.028. It was first recorded as passed, because the correction counted the two outcomes that were tested (limit 0.05). With all three planned outcomes the limit is 0.025, and it does not pass. The paper reports both and calls the result inconclusive | after main |
| Agreement as a rater for each item, against the raters' panel | Computed. The reliability of the three raters alone was not computed for single items | after main |
| Does the model look more closely at needle passes and knots? A mixed model over needle passes, knots and idle time | Three phases (knots, other activity, idle) in the 51 videos that had all of them, compared within videos. The knot detector was later found to mark needle passes | after test, after main |
| Mask the moments the model cites in 40 test videos | Not run. Replaced by the editing test of Addendum B, in which these moments are cut out of 20 videos. A comparison of absolute changes, close to the planned one, is in the extended analyses | after main |
| Replace the last ten seconds of a video by those of another | Not run | after main |
| Compare with models built on the instrument tracks on 43 test videos | Reported for the 43 videos that were not used to train the instrument detector, and for the 43 planned ones | after main |
| New recordings made after the model's knowledge cutoff, rated by surgeons, if raters can be found | Not done. The paper proposes it as the next study | after main |

## Addenda A to D: comments, editing, viewing conditions, leakage

| Planned | Done | When |
|---|---|---|
| A: distance between cited points and instruments, as a ratio of medians per video | As planned. A ratio per comment and a stricter comparison with the instruments' usual position were added. 10,000 resamples instead of 5,000 | after main |
| A: do comments on knots fall on detected knots? | Replaced by an analysis of needle passes, because the detector turned out to mark needle passes | after main |
| A: agreement on relative item scores (each item minus the mean of the video's items) | As planned. On 22 December a prediction from stitch count and training status was added. It does better than every model and every rater, because the overall level of a performance shifts its items against one another. The paper does not use this measure, and Addendum K has a stricter one | after main |
| B: editing test, Holm's correction over two comparisons | Holm's correction over all three | after main |
| C: an open model on 32 frames, at most two repeats for replies that are not valid | Run with a larger context (49,152 tokens) and a higher output limit (12,288 instead of 6,000 tokens) after replies had been cut off. Seven videos had been completed under the old limit. Frame times were given as one list instead of a label before each frame | after main |
| C, D: intervals for the difference between viewing conditions on every measure | For the open model on every measure, for GPT-6.3's own conditions on BCC only | after main |
| D: forced guesses, accuracy on nine identifiers whose digits reveal the training status | Six such identifiers after the rule had been checked. The planned number was an error | after main |
| D: score the remaining 178 training and validation videos (optional) | Not run | after main |

## Addenda E, F and H: trained models on the 46 test videos

| Planned | Done | When |
|---|---|---|
| E, F: retrain Surg-Pico three times on the author's own computer | Run as written, on a rented Nvidia H100. The reproduction check was passed: rank correlation with the total score 0.744 (published 0.74), mean over items 0.718 (0.71) | after main |
| E: compare Surg-Pico with GPT-6.3 on Surg-Pico's own targets, item by item and for each run | Run on 22 December. Not in the paper: `results/trained_extras.json` | after main |
| F: Video Swin-T "only if run" | Made definite in Addendum H, before training | after main |
| F: PRA, if its authors provide predictions | No predictions were available | after main |
| H: I3D and Video Swin-T, three runs each | Run as written. The reproduction check was passed by both, by Video Swin-T only just (macro-F1 0.632, fixed range 0.630 to 0.802) | after main |
| F, H: F1 per class, error per item, single runs, median over windows for X-AQA-9B | Not in the paper: `results/trained_extras.json` | after main |

## Addendum G: what the agreement reflects

| Planned | Done | When |
|---|---|---|
| Exploratory analyses for GPT-6.3 | Run as written. The paper uses the learning curve of the regression. Everything else is in the extended analyses | after main |
| The same questions for the trained models, "when their predictions exist" | Run on 22 December: `results/trained_extras.json`. The figure of all models on both ways of removing the count was not drawn, because the paper's Supplementary Table S1 holds the numbers | after main |

## Addendum I: trained models on all 126 videos

Run as written. The rule fixed in advance says that GPT-6.3 against I3D is unresolved with 63 students. The planned extension to all 157 students has not been carried out. One run was moved to the second server before it started, so that it did not have to share a GPU. The rank correlation with the raters' total score, which the plan lists among its further measures, was added to the text of the paper on 22 December.

## Addendum J: Gemini 4 Carbon

| Planned | Done | When |
|---|---|---|
| Use Google's cheaper "flex" service | Google's batch queue, which runs the same model at the same price, because the flex service was overloaded. Changed before any reply had arrived | after main |
| How much of the critical comments would fit another student with a similar count (exploratory) | Not run | after main |
| Whole-number item scores counted in the main, blurred and last-frame runs | Counted in all 264 replies, the 120-frame run included: 5 instead of 1. The paper reports 5 | after main |

The two analysis scripts were changed after the results in one respect. They read the file names used in this release. Their output did not change.

## Addendum K: the same moment, and single strengths and weaknesses

Written on 22 December 2026, after the main results of both models and before the comments were compared.

| Planned | Done | When |
|---|---|---|
| Three controls that know only the level of a performance, two of them fitted leaving out one student at a time | Replaced before any result was computed. A test on scrambled data had shown that leaving out a student builds in an opposite error. The plan describes the new version and the reason | after main |
| Pooled correlation over the items as a check | Left out, because it is the same calculation as the main measure once the items are standardised | after main |
| Results reported in the paper or in the extended analyses, whichever way they come out | The verdicts on the same moment are in Section 2.5 and Figure 4. The result on single items, where no model was clearly ahead and the raters hardly agreed, is in one sentence of the discussion, in the Supplementary Methods and in the extended analyses | after main |
| Gemini's comments shifted within the same video, wrapping around | At first a comment that crossed the end of the recording lost the part that belongs to the beginning. Corrected after the results. The average gap is -0.6 points in both versions | after main |

Two checks were added after the results, when a review of the new text by GPT-6.3 Astra had raised the questions. One compares the same moment with other moments of the same step in the same video, the other leaves out one student at a time in both roles that a student can have (`moments.after_review` in `results/addendum_k.json`). Both support the first result. The script also counts the pairs in the two sets of videos and rounds to ten decimals, which changes no value.

## Analyses without a plan

The check for recalled ratings (`code/recall_check.py`) was written for GPT-6.3 on 21 December, after its results. The same check was then planned for Gemini in Addendum J, before any of its replies.

The following were added on 22 December 2026, after the main results of both models, while the paper was being written.

* For Gemini: the other ways of removing the count, the regression of the scores, improvement within students, agreement as a rater and the value added to the baseline (`code/gemini_same_code.py`), the comparison with I3D and Surg-Pico (`code/matched_126.py`), and the comments' distance to the instruments, which Addendum J had named without details (`code/comment_distances.py`)
* For the trained models: the comparison on the usual measure with the three groups of videos treated separately (`code/matched_126.py`)
* For the baseline: a fit without the replication videos (`code/matched_126.py`)
* For the raters: their agreement with one another on improvement within students (`code/matched_126.py`)
* For the tests for memorised ratings: a closer look at the test that came close to its limit for Gemini (`code/near_matches.py`)

On the same day the main script was changed in two small ways, so that ties and undefined correlations come out the same on every computer ([results/README.md](../results/README.md)). No number in the paper changed.

Added on 23 December 2026, when the figure that compares the models with a human rater was extended:

* For the linear regression baseline, I3D and Surg-Pico: BCC with the mean of two raters, as for GPT-6.3, Gemini and the human rater before (`code/matched_126.py`, Figure 2c and Table S2)
* The ranks of the two students of Figure 1 above or below their predicted rank, as an example in Section 2.2 (`code/matched_126.py`)

Added on the same day after a last review of the paper:

* For the tests for memorised ratings: how well a line and a curve fit, and the tests combined with Fisher's method (`code/near_matches.py`, extended analyses and caption of Table S5). Exploratory. Combined, Gemini's results lean towards recall and GPT-6.3's do not
* Wording that named the wrong set of videos or the wrong statistic (Section 2.4, captions of Tables S4 and S6), the 90 values asked for in the question about memory (scores, stitch counts and training status, not only ratings), the cost per video of GPT-6.3 over all 126 videos (US$0.84, before US$0.85 for the 46 test videos) and of Gemini (US$0.66, before US$0.68, because the runner had counted cached input at the normal price). No result changed

## Addendum L: other recordings

Written on 24 December 2026, after the preprint, for a test of both models on JIGSAWS and on 33 real prostate operations. The plan, the prompts (`prompts/new_datasets/`) and the scoring scripts (`code/score_jigsaws.py`, `code/score_operations.py`) were added here while the models were still working on JIGSAWS and before any rating of these recordings was analysed. The addendum lists its own changes, and its earlier versions are in `plans/history/`.
