# How to read the result files

Every row gives a value, its 95% interval (`ci_low`, `ci_high`) from 10,000 bootstrap resamples of students (seed 20261219), and `p` where something was tested. Both videos of a student always stay together. The models' predictions stay fixed during resampling. No file contains a rating of a single video.

## Files

| File | Content |
|---|---|
| `paper_numbers.json`, `.md` | GPT-6.3, the linear regression baseline, single raters, video-feature probes |
| `gemini_paper_numbers.json` | the same rows for Gemini 4 Carbon. The keys are unchanged, so `gpt` stands for Gemini here |
| `gemini_arm.json` | GPT-6.3 against Gemini: own viewing (`V`), the same 120 frames (`W`) |
| `gemini_extra.json`, `gemini_comment_distances.csv` | Gemini's comments against the instrument tracks |
| `gemini_leakage.json`, `recall_check.json` | tests for memorised ratings |
| `near_matches.json` | the test that came close to its limit for Gemini, repeated with error models that fit better, and the tests combined (`tests_together`, exploratory, nominal p values) |
| `sota_arm.json` | trained models on the 46 test videos |
| `sota_126.json`, `matched_126.json` | trained models, GPT-6.3 and Gemini on all 126 videos, with a term for three groups of videos. The second file also compares every model with two raters (`matched`) |
| `addendum_k.json` | verdicts of both models on the same moment (`moments`), agreement on single strengths and weaknesses (`items`) |
| `trained_extras.json` | trained models: single runs, reproduction checks, items, pairs, combinations with GPT-6.3 |
| `ceilings.json` | reliability of the raters and the highest value a model could reach |
| `open_arm.json` | Qwen3-VL 8B |
| `addendum_g.json` | learning curve of the recalibration, items, instrument movement, pairs |
| `grounding_observations.csv`, `pause_idle.json` | GPT-6.3's comments against the instrument tracks |
| `editing_*`, `causal_per_video.csv` | the editing test |
| `per_video_126_model_and_tracks.csv` | GPT-6.3's score and summaries of the instrument tracks per video |
| `development_predictions.csv` | GPT-6.3's scores in the 46 runs on development videos |
| `usage.csv`, `gemini_usage.csv` | tokens and estimated cost of every call to GPT-6.3 and Gemini. The column `usd` for Gemini is the estimate of the runner, which counted cached input at US$0.20 instead of the batch price of US$0.10 per million tokens and is about 4% too high |
| `source_numbers.json` | published values of other models and older checks of the tracker, copied by hand |

## Names in the paper and in the files

| Paper | Files |
|---|---|
| test, replication, all videos | `test`, `rep`, `all` (46, 80, 126) |
| linear regression baseline | `status_count` (regression on stitch count and training status), fitted on the 268 training and validation videos |
| linear regression on stitch count alone | `count`, fitted on the same videos |
| BCC | `partial` |
| beyond the count only | `count_adjusted` |
| recalibrated score | `cal`, a linear regression of the raters' scores on the model's, fitted on the 80 replication videos |
| each compared with the mean of two raters | `matched` (for I3D and Surg-Pico in `matched_126.json`) |
| usual metric over 126 videos | `rho`. Averaged over the three groups of videos `rho_within`, standardised within them `rho_scaled` |
| gap on the same moment, for similar students, and their difference | `moments.main.real`, `.control`, `.real_minus_control`. With the habits left out `moments.within_videos_only` |
| single strengths, each compared with the other two raters | `items.like_for_like` |
| improvement within students | `h2` |
| agreement as a rater | `icc`, difference from the raters `icc_gap` |
| 32 frames, 120 frames, last three frames, identifier blurred | `C`, `W`, `F`, `M` |
| flexible curve; separate level for every count, status and set; same count and status only | `flex`, `cells`, `strata.dynamic` |
| curve with the model's own counts; with instrument movement | `counts`, `motion` |
| criticised, praised, random cuts | `edits.NEG`, `edits.POS`, `edits.RAND` |

`residual_spearman` is the statistic of the original plan, which ranks the leftover scores once more. `own` is a prediction from the model's own stitch count and the true training status. `last`, `four` (trained on the total score) and `last_res`, `four_res` (trained on what is left of it after count and status) are linear probes on video features. `cv43` and `qc43` belong to an older model built on the instrument tracks.

## Details

* **p-values.** BCC and improvement: 10,000 permutations of rank residuals between students within each set, one-sided, (exceedances + 1) / 10,001. Editing test: all 2^20 sign changes of the 20 paired differences, one-sided, with Holm's correction over three comparisons (`holm_p`).
* **Agreement as a rater.** `icc.p_one_sided` is the p-value of the planned test, the share of resamples in which the difference in `all.gpt.icc_gap` is -0.05 or less. `icc.lower90` above -0.05 means that it passes at 5%, a lower 95% limit above -0.05 that it passes at 2.5%.
* **Undefined resamples.** `valid_draws` counts the resamples in which a statistic was defined. After removing the stitch count, nothing is left of a prediction from the count alone.
* **Ties.** `paper_numbers.py` rounds changes from before to after training to nine decimals, so that equal changes count as ties on every computer, and it leaves a correlation undefined when nothing but rounding error is left of a variable. Both were added on 22 December 2026. They changed 20 of 8,021 values, none of them in the paper.
* **Addendum K.** Intervals named `ci_low_975` and `ci_high_975` hold 97.5%, as the plan asks for its two comparisons with Surg-Pico. Values are rounded to ten decimals, because the last digits depend on the processor. `controls` are predictions that know only the overall level of a performance and should come out close to zero.
* **Video features.** The probe rows need one file `aix_<VIDEO>.vjepa.npz` per video with an array `feats` of shape (8, 4, 768): eight clips, four layers of a frozen V-JEPA 2.1 ViT-B at 384 x 672 pixels. The features are not in this release. With them, add `--features /path/to/vjepa` to `reproduce_paper.py`, `sota_arm.py`, `sota_126.py` and `addendum_g.py`.
* **Costs.** Estimated from token counts at list prices in December 2026 (per million tokens US$8 for input, 0.40 for cached input, 10 or 20 for cache writes, 40 for output). They were not compared with invoices.
* **What cannot be rebuilt.** The tracker's output, the edited videos and the features come from the videos themselves. The two keyword lists for events and coaching themes were reconstructed for a revision, because the originals were lost. The order of the models' own video requests and the version of the models behind the names cannot be reproduced.
