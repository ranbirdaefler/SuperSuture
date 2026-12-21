# Review 2 (second round). "Rating surgical skill beyond the stitch count: a pre-registered zero-shot evaluation of a frontier video model"

Reviewer stance: adversarial but fair, as for MICCAI / IJCARS / npj Digital Medicine / MedIA. Version reviewed: `manuscript_v2.tex` / `manuscript_v2.pdf` as saved at 19:24:44 on 19 Dec 2026 (21 pages; tex md5 `7a8cb50b…`). An earlier save of the same day differed only in float order. Numbers were checked against `addendum/ADDENDUM_RESULTS.md`, `addendum/ladder_summary.json`, `addendum/causal_per_video.csv`, `figures/forest_beyond_shortcut.csv` and `grounding_summary.json`. Where I computed something myself from these files (causal contrasts against the intact video, inverse-variance pooling, expected residual correlations, power), I say so. Those are simple calculations (bootstrap over the 20 videos, 10,000 resamples, seed 1), not new model runs.

---

## 1. Summary and recommendation

The revision is a large and mostly successful response to the first round. The primary result is now reported honestly: 0.49 [0.22, 0.65] on the test split, 0.32 [0.06, 0.54] on an 80-video extension analysed as a replication, 0.38 over 126 videos. It holds under a flexible adjustment in which the shortcut scores zero, under trial-arm, model-count and kinematic controls, and against a matched human reference with a noise ceiling. H3 is reported with the stricter bound and with the shortcut as a reference, which removes the "fourth rater" overclaim. The leakage question is closed with a full identifier-masked rerun, a forced-guess probe and a text search. The authors also ran three new exploratory studies: grounding of cited evidence against instrument tracks, a causal "cut the cited moments" test, and a viewing ladder (3, 32 and 120 frames against the agentic video tool). These are good ideas and add real value. The problem in this round is different from the last. The core claim is now appropriately sized, but the new exploratory results are interpreted more strongly than the data allow, and they now carry much of the abstract, the Discussion and the Conclusions. Specifically:
- the causal test is presented as showing that the scores "depended on" the cited moments, although removing the blamed moments did not raise the score relative to the intact video;
- the ladder is read as showing that self-directed viewing "turned out not to matter" and that the signal "grew with the amount of the procedure the model could see", on single test-split runs whose ordering is not monotonic;
- the residual-trained V-JEPA comparison rests on a pooled estimate that seems inflated by mixing predictions from differently fitted heads, and the "largely different information" reading of a 0.17 residual correlation is not supported.

There are also about 25 internal inconsistencies, most of them small.

**Recommendation: minor revision, conditional.** The pre-registered core is now convincing. Every remaining required change can be made by rewording and re-analysing existing outputs. If the authors want to keep "self-directed viewing does not matter" or "the cited moments drive the score" as headline claims, those claims need the extra runs listed in Section 6, and the revision would then be major.

---

## 2. Status of the first-round MAJOR issues

| # | Issue (review 1) | Status | What remains |
|---|---|---|---|
| M1 | Primary statistic does not isolate "beyond the stitch count" | **Addressed** | The pre-registered rank-additive specification lets 0.15 of shortcut signal through on the extension (App. C), and the saturated specification gives 0.23 there with no CI. Report the replicated effect as a range (≈0.23–0.37 by specification) with CIs for every cell of App. C. The flexible row is a raw-value partial but is plotted on a "Partial Spearman" axis. |
| M2 | Test-split estimate inflated; replication needed | **Addressed** | No residual scatter (e_y vs e_ŷ) for the primary result. All addenda (masked rerun, ladder, most of the causal test) use the test split, whose estimates run high. This is acknowledged but not reflected in how the ladder is interpreted (N2). |
| M3 | Pre-registration unverifiable; post-interim extension | **Partly** | The pre-registration is still a private document. The extension-only H2 and the hypothesis table are welcome. The remaining 178 videos are still unscored. The power statement uses α = 0.05, but H2 faced Holm α = 0.025, where the power is about 66% (my calculation). The exploratory addenda now dominate the abstract (N5). |
| M4 | Identifier and timepoint leakage | **Addressed** | PRE/POST separation within count strata (AUC) was not reported. The abstract's "changed nothing" overstates the masked rerun. The difference CI allows a drop of 0.16, about a third of the effect, and the mean absolute change (0.72) exceeds repeat-run noise (0.65). |
| M5 | Weak, backwards memorisation probes | **Addressed** | The mirror probe was correctly demoted and the forced-guess probe added. Nothing major remains. |
| M6 | Unfair comparators | **Mostly** | Every comparator is now on every set, and a residual-trained V-JEPA and a model-count shortcut were added. New problems with the V-JEPA analysis follow (N4). There is still no beyond-shortcut number for a fine-tuned model such as PRA. |
| M7 | Fragile H3 | **Addressed** | Nothing major. |
| M8 | Mismatched human reference; blinding | **Addressed** | "Rated the videos blinded" does not say to what (timepoint? arm?). The Discussion says the model "matched a third expert", while the Results correctly say "comparable to, not better than" (0.36 vs 0.42). The model-vs-single-rater comparison was not reported. |
| M9 | Inference at 23 clusters | **Partly** | Permutation p-values, Fisher intervals, recomputation within resamples, gatekeeping and the 90% CI for H3 were added. Two points are still not handled. The first is within-stratum pooling with Spearman ρ = ±1 and strata that change between resamples (Table 2 still says "Fisher z weighted by n_k − 3"). The second is cluster-bootstrap under-coverage (the r interval [0.884, 0.943] is still narrower than the iid Fisher interval). The same statistic is quoted with three different bootstrap CIs (C2). |
| M10 | Nothing isolates what drives performance | **Partly** (superseded) | The ladder replaces the proposed ablations (a) and (b). Not run: no-counts-block, text-only metadata prior, first two minutes, a second VLM (the open-weights arm of Addendum C "was not run"). The new ladder conclusions overreach (N2). |
| M11 | Explanations not evaluated | **Mostly** | Grounding and the causal test are substantial additions. Remaining: no human evaluation; the "98% of windows inside densely read stretches" check is at chance level, because 98% of the video was read densely; knot and dropped-needle counts were not checked against tracks. The causal claim is overstated (N3). |
| M12 | Reproducibility details missing | **Partly** | Still missing: the instrument tracker (model, training data, accuracy), the wrap detector, the card detector, why 51 videos enter the phase analysis, V-JEPA checkpoint size, frames per segment and resolution, the API data-retention setting, and the set-and-n table for every number. The shortcut coefficients given are from a different fit than the one used (C8). |

---

## 3. New major issues raised by the revision

### N1. The abstract and Conclusions overstate the exploratory results

The pre-registered results are stated fairly. Five sentences about the addenda are not.

1. *"editing the videos showed that it drives the scores … the moments it cited as evidence were the ones its scores depended on"* (Results, Conclusions). See N3. The data show a valence-consistent shift relative to a random-cut control. They do not show that the scores depended on those moments in particular.
2. *"Evenly sampled frames worked as well as self-directed viewing at half the cost"*. True for r and for the partial correlation on one test-split run. Not true for calibration: MAE 3.70 vs 3.16, bias +1.95 vs +1.22, macro-F1 0.51 vs 0.65 (ADDENDUM C table). See N2.
3. *"blurring the handwritten video identifiers changed nothing"*. Agreement was unchanged, but the mean absolute change (0.72) exceeds repeat-run noise (0.65), mean bias shifted by +0.24, macro-F1 fell from 0.653 to 0.600, and the difference CI for the partial correlation ([−0.13, 0.16]) is not an equivalence result. Write "did not change agreement or the beyond-shortcut statistic".
4. *"Its cited evidence lay 41% closer to the instruments than chance"*. This uses the lenient time-shifted null (ratio 0.59). Against the stricter constant-location null the ratio is 0.86 [0.76, 0.97], i.e. 14% closer. "Than chance" hides which null was used. Report both, or the stricter one.
5. *"comparable … to frozen video features trained … to predict what the shortcut misses (0.37), with which it shared little"* and *"about as well as a supervised model built for that purpose"*. See N4. The comparator is a ridge probe on segment-averaged frozen features. "Shared little" is not supported, and the pooled 0.37 is probably inflated.

The abstract is also about 316 words (my count), above the ≤250 that IJCARS and MICCAI-style venues expect. Section 5 gives a suggested replacement.

### N2. The viewing ladder does not support "self-directed viewing turned out not to matter" or "the signal grew with the amount of the procedure the model could see"

- **Single runs, test split only, several contrasts.** Each arm is one run on the 46 test videos, the split the paper itself says gives optimistic beyond-shortcut estimates. Of the four contrasts with the main run (ADDENDUM C), only 120-frame vs main excludes zero (−0.197 [−0.401, −0.019], one-sided p ≈ 0.02–0.03), and it would not survive correction for four comparisons. 32 frames vs main is +0.06 [−0.23, 0.32], and last-3-frames vs main is +0.24 [−0.02, 0.52].
- **"The finished closure alone carried little of the signal"** is not supported. The last three frames give a partial of 0.22 [−0.04, 0.46], about 45% of the main run's 0.49, and the difference is not significant. The 0.22 is also close to the extension estimate under the saturated specification (0.23). The honest reading is that the final product carries a non-trivial share of the beyond-shortcut signal, and the test cannot say how much. This bears directly on review-1 M10 (process vs final product).
- **"The signal grew with the amount of the procedure the model could see"** is contradicted by the ladder itself. The video-tool arm sees the most (98% of the recording at ≥1 fps, i.e. several hundred frames) and scores 0.49, below the 120-frame arm (0.69). The ordering is 3 < 32 ≈ main < 120, which is not monotonic in the amount seen.
- **The 120-frame arm differs in more than self-direction.** It had no video tool, a crop to the work area chosen by the authors' pipeline (a human-provided region of interest that the agentic run had to find itself), half the tokens, and possibly a modified prompt. The prompt in App. A tells the model to "watch whatever parts of the video you need… You choose where to look", which cannot apply to a frame list. "Same prompt, only the input changed" (Fig. 6 caption) therefore needs the exact prompt used, the reasoning effort, whether frame timestamps were given, and how the crop was computed.
- **Inconsistent description.** App. B calls it the "120-frame budget-matched arm", but §6.9 says it used half the input tokens.

**Fix.** Reword §6.9, the Discussion's third paragraph and the abstract. A defensible version: "On the test split, 120 evenly spaced cropped frames gave overall agreement similar to the agentic video tool and a beyond-shortcut correlation at least as high, at half the cost; the last three frames alone gave less, though the test could not distinguish them from the main run." Either drop "self-directed viewing turned out not to matter" and "the signal grew…", or replicate the 120-frame and last-3-frames arms on the 80 extension videos (about US$37 + US$11 at the paper's per-video costs) before making them headline claims.

### N3. The causal test shows valence consistency against a random-cut control, not that the scores "depended on" the cited moments

The design is good (pre-specified, blinded, equal durations, final closure kept). The reported contrasts reproduce exactly from `causal_per_video.csv`: blamed − random +1.12, praised − random −1.30, blamed − praised +2.42, 17/20 in the predicted direction with one tie. Four problems limit the interpretation.

1. **The asymmetry against the intact video is not reported.** From the CSV (my bootstrap over the 20 videos): blamed − full **+0.38 [−0.30, +1.10]** (8 up, 6 unchanged, 6 down); praised − full **−2.05 [−2.77, −1.35]**; random − full **−0.75 [−1.40, −0.12]**. Removing the moments the model blamed did not detectably raise its score. The blamed-vs-random effect comes about two-thirds from the random cut lowering the score. Nearly all of the effect is "removing praised moments lowers the score". The Discussion's "cutting what it had blamed raised the score" is true only relative to random cuts, and readers will not take it that way.
2. **Throughput confound.** Praised windows plausibly contain productive work (needle passes, completed throws and knots), and blamed windows plausibly contain regrasps, hesitation and idle time. Removing praised windows removes visible throughput, and removing blamed windows makes the performance look more efficient. A model scoring purely on visible throughput and efficiency would pass this test. That matters for a paper whose thesis is "beyond throughput". The model's own `sutures_completed`, `knots_tied` and `needle_regrasps_estimate` for each edited run are in the existing outputs. Report them by arm, and report whether blamed − praised survives adjustment for the change in the model's own counts.
3. **The control is not neutral, and specificity is untested.** Random windows were placed "outside both" cited sets, i.e. in moments the model chose not to cite, which are plausibly less informative. The test therefore compares cited with uncited moments, not cited with arbitrary ones. Nothing shows that the effect is specific to the model's own choices rather than to any principled selection of inefficient or productive moments. A kinematics-matched control would answer this (new runs, about US$15–20 per arm of 20 videos): remove the 20% of each video with the lowest instrument speed, or the 20% with the most driver events, and compare with the blamed and praised arms.
4. **Under-specified methods.** The text does not say which set the 20 videos came from (Fig. 1 shows 11 test and 9 extension). It does not say how windows were chosen when the cited windows of one valence summed to more or less than 61 s, or how overlapping positive and negative windows were handled. It does not say whether the model mentioned cuts or discontinuities in its outputs (a text search of existing outputs answers this), or whether "FULL" is the original main run or a re-encoded re-score.

**Fix.** Report the three contrasts against the intact video with CIs, the model's counts by arm, and the cut-mention search, all from existing outputs. Rename Fig. 5a ("Cited moments drive the score") and §6.8 ("Do the cited moments drive the score?" / "They did"). Use wording such as "removing the moments the model cited shifted its score in the direction of their valence, relative to removing uncited moments of the same length". Add the kinematics-matched arm if the causal claim stays in the abstract.

### N4. The residual-trained V-JEPA comparison needs re-analysis before it can support "level with the model" or "captured largely different information"

1. **Protocol contradiction.** §3.3 says test-split V-JEPA predictions "come from the model fitted on all 268". The Table 4 caption says "V-JEPA test-split values in this table use cross-validated predictions". Cross-validated predictions for test videos imply folds that include test videos, i.e. a head trained partly on test labels. Then "trained on 268 labelled videos" would be wrong for every 126-video V-JEPA number in Table 4, Fig. 3b and the abstract. State exactly which predictions feed each number.
2. **The pooled estimate is likely inflated by mixing differently fitted heads.** Combining the set-wise values by inverse variance (Fisher z, weights n − 5; my calculation) reproduces the model's pooled value (0.381 vs reported 0.38). It does not reproduce V-JEPA's: residual-trained **0.30** vs reported 0.37, GRS-trained **0.16** vs reported 0.22. The third rater shows a smaller excess (0.39 vs 0.42). This pattern fits set-level offsets in the predictions (full-fit head for test videos, CV heads for extension videos) lining up with set-level offsets in the expert residual when both sets are residualised together. Add a set indicator to the residualisation, or report the inverse-variance combination, for every row of Table 4 and Fig. 3b. On these numbers the residual-trained probe would sit at about 0.30, the model at 0.38 and the third rater at about 0.39.
3. **Opposite results by set.** The residual-trained probe is far below the model on the test split (0.14 vs 0.49) and above it on the replication set (0.38 vs 0.32). "Level with the model (difference +0.02 [−0.20, 0.24])" averages two discrepancies of opposite sign. Report both, and do not describe a ±0.2 interval as "level".
4. **"Captured largely different information" is not supported.** If both predictors tracked only the reliable part of the expert residual (ceiling 0.78), each partial of about 0.37 implies a correlation of about 0.47 with that part. Their residuals would then correlate at about 0.47 × 0.47 ≈ **0.23** even if they captured exactly the same signal (my calculation). The observed 0.17 [−0.01, 0.34] (Fisher, n = 126) is consistent with that. The averaging gain (+0.07 [−0.12, 0.25]) is not significant either. Drop "shared little" (abstract) and "largely different information" (§6.2, Discussion), or test them properly, for example by asking whether each predictor adds to the other in a joint regression on the expert residual.
5. **Wording.** A ridge probe on segment-averaged frozen features is the weakest reasonable supervised reference, not "a supervised model built for that purpose" (Conclusions). Say "a linear probe on frozen V-JEPA 2.1 features trained on the shortcut residual". An attentive probe or a fine-tuned head trained on the residual (on the author's GPU, no API cost) would make the comparison meaningful.

### N5. The paper's weight has moved onto exploratory work while the pre-registration is still unverifiable

The title says "pre-registered". The pre-registration is a private document. All model calls were made on 16–19 December 2026. Four of the abstract's seven Results sentences now report or rest on exploratory addenda (alternative adjustments, matched human and residual-trained references, grounding, causal test, ladder, identifier blur) that were specified after an AI-assisted review of the first draft. §3.3, §5 and App. B call that review "independent", while the Declarations say it was an instance of the same AI assistant that wrote the analysis code and drafts. None of this is misconduct, and the Declarations are candid. A reader of the abstract and Methods would still overestimate how much of the evidence is confirmatory.

**Fix.** Post the pre-registration, its revision history and the deviations log now, with hashes (a public commit is enough). Mark exploratory results as such in the abstract. In the main text, call the review "an internal, AI-assisted adversarial review (see Declarations)". Fill the `[repository]` placeholder.

### N6. The replicated effect depends more on the adjustment than "robust to alternative adjustments" suggests

On the extension the model scores 0.32 (pre-registered rank-additive), 0.37 (flexible) and 0.23 (saturated cells), and the shortcut itself scores 0.15 under the pre-registered specification (App. C). No CIs are given for the extension under the flexible or saturated specifications, and the saturated one is likely to include zero with 80 videos spread over many cells. "Robust" is fair for the 126-video pooled estimates (0.38, 0.39, 0.31). For the independent replication, the abstract and §6.2 should give the range (≈0.23–0.37) and the CIs.

---

## 4. Minor issues and internal-consistency errors

### 4a. Internal-consistency errors (quote, correct value where determinable)

| # | Where | Text | Should be / note |
|---|---|---|---|
| C1 | Abstract; §6.2; Table 4 | model vs two-rater mean "0.37 [0.19, 0.51]"; "(0.37 vs 0.42)" | `forest_beyond_shortcut.csv`: 0.3648 → **0.36** (Fig. 3b already prints 0.36). |
| C2 | Abstract, §6.2, Table 3 caption, Table 7 vs Table 4 vs Fig. 6 | test-split H1 "0.49 [0.22, 0.65]" vs "0.49 [0.21, 0.65]" vs Fig. 6 bar ≈ [0.23, 0.65] | Files give [0.210, 0.648] (forest) and [0.229, 0.648] (ladder). Quote one interval everywhere (the pre-registered 10,000-resample one). |
| C3 | §6.9 | 120 frames "0.69 [0.41, 0.79]" | `ladder_summary.json`: [0.434, 0.795] → **[0.43, 0.79]** (or 0.80). |
| C4 | §6.6 | masked rerun "difference from the unmasked runs −0.01 [−0.16, 0.13]" | ADDENDUM gives main − masked = −0.005 [−0.163, +0.128]. Masked − unmasked is **+0.005 [−0.13, +0.16]**, so the sign is reversed. |
| C5 | §6.9 vs Fig. 6 | "US$0.46 against 0.89 per video" | Fig. 6 tick for the video tool says **$0.84** (masked $0.85). One is wrong. |
| C6 | App. B (Addendum D) vs §6.9 | "120-frame budget-matched arm" | §6.9: "half the input tokens (about 34,000 against 71,000)". It is not budget-matched. |
| C7 | §6.7 | "3,330 observations in 119 videos" | `grounding_summary.json` G1_n = **3,331**. |
| C8 | §3.3 | shortcut "fitted on the 268 train and validation videos (GRS = 9.66 + 2.00 × sutures + 7.89 × POST when fitted on the extension set)" | The equation belongs to a different fit than the one used. Give the 268-video coefficients. Note also that the shortcut is in-sample for the 80 extension videos. |
| C9 | §4 vs App. C | flexible spec "under which the shortcut scores exactly zero" | App. C: "0.00 \| 0.00 \| −0.01". The shortcut's residual has zero variance, so its correlation is undefined. Report "0 (by construction)". |
| C10 | Discussion | "The two-variable shortcut beats every video model on correlation and classification except the best published model's macro-F1" | False for Spearman (model 0.922 > shortcut 0.918; the 120-frame arm 0.932), and accuracy ties PRA-item (0.848). |
| C11 | §2.1 | "No character is associated with the trial arm (permutation tests, p ≥ 0.035 for digits…)" | p = 0.035 is below 0.05. State the multiplicity correction, or write "no association survived correction for N tests". |
| C12 | Table 1 | caption: development videos "used only to choose between pre-written protocol variants"; Use column: "Choosing the protocol; memorisation probes" | Make them consistent (the Fig. 1 caption has it right). |
| C13 | §6.1 | shortcut MAE "2.31 to 2.18" when the model's score is added | Table 3 gives the shortcut's test-split MAE as 2.15. State the set and whether the 2.31 is cross-validated. |
| C14 | §6.1, App. C | model count "r = 0.96, MAE 0.44" | v1 reported r = 0.93, MAE 0.48. State the set and why it changed. |
| C15 | §3.4, §6.8 | causal test "20 scored videos" | The set is not given in the text. Fig. 1 shows 11 test and 9 extension. Say so. |
| C16 | Fig. 3b x-axis and caption | "Partial Spearman correlation…" for all rows | The flexible row is a raw-value partial (§4) and the within-stratum row is a pooled stratum ρ. Relabel the axis ("beyond-shortcut correlation") or note it per row. |
| C17 | §6.7 | "98% of its observation windows, and 98.5% of the timestamps … fell inside these densely read stretches" | The model read 98% of the recording densely, so this is the chance rate and uninformative. Compare with chance or drop it. |
| C18 | Discussion | "matched a third expert judged on the same footing" | §6.2 says "comparable to, not better than" (0.36 vs 0.42). Use the same wording. |
| C19 | Discussion | "the two models captured largely different information" | See N4.4. |
| C20 | §5 | "The 63 pairs give about 77% power … at one-sided α = 0.05" | Correct at 0.05 (my calculation 0.77). H2 was tested at Holm α = 0.025, where power is about 0.66. Give both. |
| C21 | §3.3, §5, App. B vs Declarations | "independent review", "independent adversarial review" | The Declarations say it was an instance of the same AI assistant. See N5. |
| C22 | Fig. 5a title | "Cited moments drive the score" | Overclaims (N3). |
| C23 | Bibliography | `kiyasseh2023expl`, `nosek2018` | Listed but never cited. Cite or remove. |
| C24 | Declarations | `[repository]` in red | Placeholder still present. |
| C25 | Abstract | "comparable to a third expert (0.37 vs 0.42)" follows "0.38" for the model | The abstract switches from the model-vs-expert-mean value (0.38) to the matched value (0.36) without saying so. Say "judged on the same footing, 0.36 vs 0.42". |
| C26 | File names vs printed numbering | `fig1_scores.png` is printed as Figure 2, `fig5_ladder.png` as Figure 6, etc. | Rename the files for submission to avoid mix-ups. |

Checked and consistent: causal contrasts (+1.12, −1.30, +2.42, 17/20 with one tie, random − full −0.75, all reproduced from the CSV); ladder r and partial point estimates; masked r (0.911), partial (0.49 [0.20, 0.67]), mean |Δ| 0.72, residual correlation 0.88; forced-guess numbers (Spearman −0.06, 43%, 2/6); grounding ratio, constant null, pause ratio, item-profile r, needle and knot ratios; every forest-plot row except C1; the Fisher intervals in App. C; the noise ceiling (√(3·0.34/1.68) = 0.78) and its consistency with the third-rater value (0.34/√0.67 = 0.42); both confusion matrices against the per-class F1s and macro-F1s; the Gate A difference (0.49 − (−0.09) = 0.58); H3 p = 0.031 against its 90% and 95% bounds; the run count of the addenda (60 + 4 × 46 + 1 = 245).

### 4b. Other minor issues

1. **Frame-arm methods.** Give the exact prompt for the frame arms, the reasoning effort, whether frame timestamps were supplied, and how the work-area crop was computed (and whether it excluded the ID card).
2. **Instrument tracker.** Name the model and its training data, give its accuracy, and describe the wrap and card detectors. Explain why only 51 videos enter the phase analysis. The grounding and kinematic-control results depend on these tracks.
3. **V-JEPA details.** Give the checkpoint size, frames per segment, resolution and ridge grid.
4. **Rater blinding.** State to what the raters were blinded (timepoint, arm).
5. **Within-stratum pooling** (M9) is still unexplained for strata with ρ = ±1 and strata that vary between resamples.
6. **Resolution.** Downsampling to 960×540 at 15 fps is still not listed as a possible handicap.
7. **API configuration.** The data-retention and training-use setting is still not stated (review 1, minor 24).
8. **Counts block.** Its effect on H1 is untested (stated in the Limitations). A no-counts arm on the 120-frame protocol would cost about US$21.
9. **Item profiles.** Respect for tissue has the model's highest item-profile agreement (Fig. 4c, ≈0.5) yet its worst absolute agreement (r = 0.58, bias +0.95). This is worth one sentence.
10. **Introduction.** Q3 still combines rater interchangeability with memorisation. The third paragraph still motivates the study by the model's ability to "decide for themselves which segments to inspect", which the ladder now undercuts. Rewrite it so the Introduction does not set up a premise the Results reject.
11. **Table 3** is still `\scriptsize` with wrapped model names. Drop the F1-per-class column to the supplement.
12. **Float placement.** Figures 5 and 6 print after the Discussion has begun (pp. 15–16).
13. **Style** (setup-then-colon constructions, as flagged in review 1, minor 25). These new sentences use the pattern:
    - "editing the videos showed that it drives the scores: removing…" (abstract);
    - "reveals the timepoint only through one regularity…: a 0 never occurs…" (§2.1);
    - "it measures how reproducible the beyond-shortcut signal is: the two runs' residuals…" (§6.6);
    - "The effect was global rather than item-specific: removing…" (§6.8);
    - "The finished closure alone carried little of the signal: from the last three frames…" (§6.9);
    - "The causal test also marks a limit: the attribution…" (Discussion).

    Rewrite them as plain statements.
14. **Confidence field.** Only 7 videos were "high confidence" (MAE 1.50 vs 3.56). That is too few to say the field predicts error, so say so.
15. **Residual-target leakage.** The residual target for the V-JEPA probe is defined by a shortcut fitted on all 268 videos, including the extension videos that later receive CV predictions. The effect is probably negligible with three parameters, but state it.

---

## 5. Presentation

**Length and display items.** The PDF is 21 pages: main text pp. 1–16, references pp. 17–18, appendix pp. 19–21. The main text is about 5,400 words (rough count, excluding floats). It has 6 figures, 6 tables and a box, 13 display items in all. npj Digital Medicine allows about 4,000 words and 8 display items. MedIA and IJCARS would accept the length but not this many display items. A MICCAI version would need a different paper built around H1 and the ladder.

**What to move to the supplement:**
- Table 2 (metric definitions). Keep two sentences in §4.
- Table 5 (per-item agreement) and the item paragraph. Keep one sentence and Fig. 4c.
- Table 6 (memorisation probes). Keep the three-route paragraph in §6.6.
- The first paragraph of §6.7 (read density, the wrap detector that marked needle passes, H5). Once the ladder shows that self-directed viewing is not needed, the account of where the agent chose to look is a curiosity.
- The coaching keyword analysis (inconclusive).
- The published-model rows of Table 3 beyond PRA-item and the original TSN. Or merge Table 3 with Fig. 2.
- Possibly Box 1. It is vivid, but it is the first thing to go if space is short.

**Main story.** The revision now tells three stories: (1) skill information beyond throughput (pre-registered, the title); (2) explanations that are grounded and causally relevant (exploratory); (3) agentic viewing is unnecessary (exploratory, test split only). The Discussion gives roughly equal weight to all three, and the Introduction still sets up (3) as a premise. I recommend (1) as the spine, (2) as a clearly labelled secondary analysis, and (3) as a short practical note ("a fixed 120-frame protocol performed similarly at half the cost"). The Discussion's third paragraph should be cut to two sentences unless the ladder is replicated.

**Abstract.** It is about 316 words, has nine numeric claims, and makes the overclaims in N1. A version of about 230 words that keeps what is supported:

> **Background.** On AIxSuture, the main public benchmark for video-based assessment of open suturing, a regression on suture count and training timepoint predicts the expert global rating score (GRS) at r = 0.94, so agreement with experts cannot show that a model assesses technique.
> **Methods.** We evaluated GPT-6.3 Astra, a general-purpose video-reading model, as a zero-shot OSATS rater. The protocol was fixed on 10 development videos and pre-registered before the 46-video official test split was scored; 80 further videos served as a replication. The primary outcome was the partial Spearman correlation with the expert GRS controlling for suture count and timepoint.
> **Results.** The model correlated with experts at r = 0.913 on the test split (best published trained model 0.908; shortcut 0.937). Its partial correlation was 0.49 [0.22, 0.65] on the test split and 0.32 [0.06, 0.54] on the replication set (0.38 over 126 videos), similar to a single expert judged on the same footing (0.42). It tracked within-student improvement beyond the change in suture count (ρ = 0.30 [0.06, 0.52]). In exploratory analyses, removing segments the model had cited as negative rather than positive evidence changed its score by 2.4 points [1.7, 3.2], and 120 evenly spaced frames gave similar agreement to self-directed viewing at half the cost. Scores were compressed (macro-F1 0.65).
> **Conclusions.** Without task-specific training, a frontier video model captured expert-rated variation that throughput does not explain, at about the level of a single expert. Replication on new tasks and expert review of its explanations are needed.

---

## 6. The five highest-value remaining changes (ranked)

1. **Bring the abstract, Introduction and Discussion in line with the evidence.** Rewrite the sentences in N1 and the Discussion's second and third paragraphs. Fix C1–C26. Label exploratory results in the abstract. Report the replicated effect as a range across specifications (N6). *No new model runs.*
2. **Re-analyse the V-JEPA comparator (N4).** Clarify which predictions (full-fit vs CV, and whether test labels entered any fold) feed each number. Add a set indicator, or use inverse-variance pooling, for every row of Table 4 and Fig. 3b. Report set-wise results side by side. Replace "shared little" and "largely different information" with a test against the expected ≈0.23, and call the comparator a linear probe. Optionally, train an attentive probe or fine-tuned head on the residual on the author's GPU. *No API runs; optional local GPU.*
3. **Report the causal test fully and test its specificity (N3).** From existing outputs: contrasts against the intact video with CIs, the model's own counts by arm and adjustment for their change, a search for mentions of cuts, the window-selection rule, and the source set. With new runs: one kinematics-matched control arm (remove the 20% of lowest instrument speed or highest driver-event density) on the same 20 videos, about US$15–20 at the paper's ≈US$0.85 per run. *Partly new runs.*
4. **Replicate the ladder before it carries the Discussion (N2).** Run the 120-frame and last-3-frames arms on the 80 extension videos (≈US$37 + ≈US$11). A better option for little more is to score the 178 unscored train/validation videos with the 120-frame protocol (≈US$82). That restores the pre-registered sample size (as a clearly labelled post-hoc extension), adds power to H1 and H2, and allows H4. Since the fixed-frame protocol is model-agnostic, also run one open-weights VLM on the same frames; locally this costs no API fees, and it answers the single-proprietary-model limitation. *New runs.*
5. **Make the pre-registration verifiable and tighten the paper to one story (N5, Section 5).** Post the pre-registration, revision history and deviations log with hashes. Describe the review consistently with the Declarations. Fill `[repository]`. Add the set-and-n table and the tracker, detector and V-JEPA methods (M12). Move Tables 2, 5 and 6, the read-density and wrap analysis and the coaching keyword analysis to the supplement, aiming for at most 8 display items and a ≤250-word abstract. *No new model runs.*
