# Addendum K: strengths and weaknesses, and the same verdict on the same moment

Written on 22 December 2026 and fixed at 15:13 ET, before any of the results below were computed. No new model calls. Both
analyses use answers and predictions that already exist. They are exploratory additions to the paper and are reported whichever
way they come out, in the paper or in the extended analyses. A first draft (15:11 ET) was criticised by GPT-6.3 Astra, which had
no access to the ratings. The changes made in response are listed at the end.

## What was known when this was written

* A simpler item measure had been computed for GPT-6.3 and Gemini (Addendum A, G4): the pooled correlation between a model's
  and the raters' item scores after subtracting each video's mean and each item's mean. GPT-6.3 0.26 [0.19, 0.32], Gemini 0.18
  [0.12, 0.23], one rater 0.23 [0.17, 0.28], each against the mean of two raters. It did not remove stitch count, training
  status or the overall score, so part of it may come from the general level of a performance.
* Beyond-count correlations of single items had been computed for GPT-6.3 (Addendum G). On the official test videos the average
  rank correlation over the eight items was 0.84 for GPT-6.3 and 0.72 for Surg-Pico (Addendum E).
* Not computed: any measure of relative strengths for Surg-Pico or X-AQA-9B, the stricter version below for anyone, and any
  comparison between the comments of GPT-6.3 and Gemini. For planning, only each model's comments on their own had been
  described (numbers, lengths, share of criticism by item).

## K1. Do the models know what was good and what was bad?

**Question.** Among performances with the same stitch count, training status and overall score, do a model and the raters see
the same relative strengths and weaknesses?

**Data.** 126 videos of 63 students, eight items. Raters: mean of three. GPT-6.3 and Gemini 4 Carbon: item scores of the main
runs. Surg-Pico: expected level per item, one run per group of videos exactly as in Addendum I (seed 0 on the official test
videos, round 1 and round 2 on the replication videos). The item files of the two rounds add up to the released totals. I3D
gives no item scores and cannot take part.

**Measure ("profile agreement").** For every source, subtract from each item score the mean of the eight items of that video.
Then, separately for each item, rank these differences over the videos and correlate the model's ranks with the raters' ranks
after removing by least squares: training status, the three groups of videos, and the rank and squared rank (scaled to -1 to 1)
of the stitch count, of the raters' total and of the totals of GPT-6.3, Gemini and Surg-Pico. The adjusting variables are the
same for every source. Average the eight correlations.

**Is the measure clean?** Three controls go through the same analysis. They know the level of a performance but nothing about its
particular strengths: (1) a counting baseline that predicts each item from stitch count and training status, fitted on the 188
training and validation videos outside our sets, and (2 to 4) "total-only" versions of GPT-6.3, Gemini and Surg-Pico. These take
the model's total, brought to the raters' scale by a linear regression, and give each item the score that raters typically
give at this total (cubic regressions fitted on the same 188 videos). If a control lies outside -0.05 to 0.05, cubic terms are added to the adjustment for all sources. If that does
not help, the measure is not used.

**Main comparisons** (all 126 videos)
1. Is each frontier model's profile agreement above zero? One-sided permutation test, exchanging the residual profiles (all
   items, both videos) of students within groups, 10,000 permutations, Holm's correction over the two models.
2. GPT-6.3 minus Surg-Pico and Gemini minus Surg-Pico, with 97.5% intervals (two comparisons).

**What we will say**
* Interval above zero: this frontier model agrees with the raters on relative strengths and weaknesses more closely than the
  trained model does. Interval below zero: less closely.
* Interval within -0.10 to 0.10: the two are similar. Anything else: the comparison is inconclusive.
* Test 1 passed: the item scores say something that the total does not. Not passed: we could not show that they do.
* The measure is agreement with raters. We will not call it understanding, and will not attribute a difference to training.

**Human reference.** Each rater against the mean of the other two, and each model against the same two raters, averaged over
the three choices, with that rater's total added to the adjustment for every source. Difference with a 95% interval, described
without a test.

**Secondary**
* The official test videos and the replication videos separately.
* The simpler measure from Addendum A for every source and for the counting baseline. It shows how much of the simpler measure
  the general level explains.
* "One weakness": for each video, the item in which a source falls furthest below what the variables above predict (values
  instead of ranks, each item divided by its residual standard deviation). How far below expectation do the raters place that
  item, and how often is it one of the raters' two lowest (25% by chance)?

**Robustness.** Values instead of ranks, pooled correlation instead of the average over items, without the items overall
performance and knowledge of the procedure, raters' scores cut at 4 as in Surg-Pico's training, all sources rounded to half
points, Surg-Pico's three-seed mean on the test videos, linear terms only. X-AQA-9B on the 46 test videos.

## K2. Do GPT-6.3 and Gemini give the same verdict on the same moment?

**Question.** Where both models comment on the same few seconds of a video, do they agree more often than their habits explain
on whether it was good or bad? Neither model saw the other's answers.

**Data.** All comments of the main runs on the 126 videos. Each has a start and end time, one rubric item and a sign (criticism
or praise). Comments longer than 30 seconds are left out, because they name no particular moment.

**Pairs.** Time windows on the same video that overlap by at least half of the shorter window. Every comment is used at most
once: pairs are chosen so that the total overlap is as large as possible, without looking at the signs. We report how many
comments find a partner.

**Habits.** A model may always criticise certain things, such as the first knot. For each comment we therefore estimate how
likely that model is to criticise such a comment in other students' videos: a logistic regression (ridge penalty 1) on the item,
the topic (flags for eight groups of neutral words listed in the script: needle loading, needle pass, knot, thread, cutting,
tissue and forceps, pausing, final look), whether it is the model's first, second or later comment with that topic in the video,
the fifth of the recording, training status and stitch count, fitted without the student.

**Measure.** Among pairs, the difference in the share of critical Gemini comments between moments that GPT-6.3 criticised and
moments that it praised, in percentage points, from least squares with one level for every video and both habit estimates.
From this we subtract the same difference for control pairs, in which GPT-6.3's comments are paired with Gemini's comments on
five other students (same training status and group of videos, closest stitch counts, same relative position in the recording).
The difference between real and control pairs decides.

**What we will say.** Interval (95%) above zero: where both comment on the same moment, the two models agree on good or bad more
often than their habits and their view of the student explain. Otherwise: we could not show this. Agreement is not
correctness, since both could share a mistake.

**Checks**
* The plain numbers: share of critical Gemini comments where GPT-6.3 criticised and where it praised, and the difference within
  videos without the habit estimates.
* Gemini's comments shifted in time within the same video (200 random shifts of 20 to 80% of its length, wrapping around).
* Midpoints within 3 seconds in addition, any overlap, comments up to 15 seconds only, all pairs instead of one to one.
* Pairs that name the same item, and pairs that name different items.
* The official test videos and the replication videos separately.

**Secondary.** How often both name the same item in a pair, against the control pairs.

## Statistics for both

Students are resampled within the three groups (10,000 resamples, seed 20261219). In K1 ranks and regressions are computed anew
in every resample. In K2 pairs and habit estimates stay fixed and the regressions are computed anew. Intervals are percentile
intervals. All results go to `results/addendum_k.json`, the script is `code/addendum_k.py`.

## Changes after the critique of the first draft

* K1: squared terms in the adjustment, the same adjusting variables for every source, controls that know only the level, the
  counting baseline fitted without the replication students, "inconclusive" and a margin of 0.10 in the decision rules.
* K2: one-to-one pairs, habit estimates from other students instead of fixed levels for items, and other students' videos as the
  comparison that decides instead of as a check.

## Change after a test on scrambled data

The script was first tested with the raters' item scores exchanged between students and the signs of all comments drawn at
random. The "total-only" controls then gave clearly negative values, because they had been fitted leaving one student out, which
builds in an opposite error. They were replaced by the version above (15:16 ET). With it all controls are within 0.03 of zero on
the scrambled data. No result on the real data had been computed at that point.
