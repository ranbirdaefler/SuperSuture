# Review 3 (third round). "Rating surgical skill beyond the stitch count: a pre-registered zero-shot evaluation of a frontier video model"

**Version reviewed.** `manuscript_v3.tex` / `manuscript_v3.pdf` (24 pages). Line numbers (l.) refer to the .tex file.

**Checked against.** `stats/review2_stats.csv`, `review2_stats_b.csv`, `review2_robustness.csv`, `causal_review2.json`, the older addendum files (`ADDENDUM_RESULTS.md`, `ladder_summary.json`, `grounding_summary.json`, `forest_beyond_shortcut.csv`), `preregistration_rev20.md`, the author's facts for this round, the six figure PNGs and the compiled PDF. I also read the release folder (`release/README.md`, `release/code/review2_analysis.py`).

**Verified.** The SHA-256 of `preregistration_rev20.md` starts with `f57d90cc61e0b052`, which matches the Declarations. I computed nothing new. Every "correct value" below comes from the files or the author's facts.

---

## 1. Numbers

### 1a. Mismatches with the result files

| # | Location | Manuscript text | Correct value (source) |
|---|---|---|---|
| 1 | §6.2 ¶1 (l.184); Table 2, All 126, H1 | "0.38 [0.19, 0.54]" | **0.38 [0.18, 0.54]**. `gpt_all` lo = 0.1849. The printed 0.19 is the lower bound *without* the set indicator (`gpt_all_noset` 0.1896), but the caption says All-126 values adjust for set. Fig. 3b plots the correct value. |
| 2 | §6.2 ¶4 (l.190); Table 2, residual-trained probe, All 126 | "0.36 [0.15, 0.53]" | **[0.14, 0.53]** (`vjR_all` lo = 0.1445) |
| 3 | §6.2 ¶2 (l.186); Table 2, saturated, All 126 | "0.33 [0.06, 0.54]" | **[0.05, 0.54]** (`cells_gpt_all` lo = 0.0549) |
| 4 | §6.2 ¶3 (l.188) | model vs single rater "0.31 [0.17, 0.42]" | **[0.16, 0.42]** (`single_gpt_all` lo = 0.1648) |
| 5 | §6.2 ¶4 (l.190) | model minus probe on the test split "+0.34 [−0.04, 0.71]" | **[−0.03, 0.71]** (`diff_gpt_vjR_test` lo = −0.0346) |
| 6 | §6.9 (l.279) | 32 frames, difference "−0.08 [−0.33, 0.24]" | **[−0.33, 0.23]** (`lad_hdiff_c32` hi = 0.2348) |
| 7 | §6.2 ¶2 (l.186) | within-stratum "ρ = 0.30 [0.03, 0.62]" | **[0.02, 0.61]** (`review2_robustness.csv` strata). The printed interval is the old `forest_beyond_shortcut.csv` value. Fig. 3b plots the new one. |
| 8 | §6.6 (l.241); Table S4 | masked rerun partial "0.49 [0.20, 0.67]" | **[0.20, 0.68]** (`lad_h_mk` hi = 0.683). Fig. 6 shows ≈0.68, and its caption says it uses the shared resamples. |
| 9 | §6.6 (l.241); Table S4 | "masked minus unmasked +0.005 [−0.13, 0.16]" | **+0.003 [−0.13, 0.17]** (`lad_hdiff_mk`). The printed value is from the old ADDENDUM file. |
| 10 | §6.8 ¶1 (l.264) | blamed − random "1.12 [0.47, 1.85]" | **[0.48, 1.85]** (`causal_review2.json` NEG-RAND) |
| 11 | §6.8 ¶1 (l.264) | praised vs intact "2.05 [1.35, 2.77]" | **[1.35, 2.78]** (POS-FULL) |
| 12 | §6.8 ¶1 (l.264) | blamed vs intact "+0.38 [−0.30, 1.07]" | **[−0.30, 1.08]** (NEG-FULL) |

Items 1–6 share one pattern. Each bound has a third decimal of 4 (0.1849, 0.1445, 0.0549, 0.1648, −0.0346, 0.2348) and was rounded away from zero. This looks like double rounding (first to 3 dp, then to 2 dp). Re-round every printed value directly from full precision. Items 7–12 are old-file values left in places where the figures already use the new shared-resample files.

### 1b. Values I could not verify, and small inconsistencies

- **Which shortcut fit gives the test-split partial of 0.06?** It appears in Table 1 and §4 (l.121). `review2_stats.csv` has `sc_*` rows (0.057 / 0.149 / 0.070). The 268-video fit plotted in Fig. 3b scores 0.085 over 126 (`review2_robustness.csv` `sc268`), while `sc_all` is 0.070. So the `sc` rows seem to come from a different fit. Confirm that Table 1 and §4 use the 268-video fit (GRS = 9.84 + 2.30 × sutures + 6.18 × POST). Fig. 2b is consistent with that fit (PRE predictions at 11.0 and 12.1, POST at 24.1).
- **Cost.** The author's fact gives US$0.845 per main-run video. The text and Fig. 6 print $0.84, while the masked run prints $0.85. Either print 0.845 or round half-up to 0.85.
- **LOSO MAE.** "2.54 to 2.35, difference 0.18" (l.151) looks like an arithmetic slip, since 2.54 − 2.35 = 0.19. Give three decimals or add "(rounded)".
- **Effect size.** §6.2 ¶1 says "we take about 0.3–0.4 as the size of the effect". The replication set gives 0.23–0.37 across specifications (abstract, §6.2 ¶2, Discussion). Use one range.
- **Saturated specification.** It is described two ways. §4 says "one indicator per count-by-timepoint cell". The Table 2 and Fig. 3 captions say it "ranks within count-by-timepoint cells". The code demeans global ranks within cells. Use one description.
- **Not verifiable from the files.** H1 permutation p (0.0006, 0.004); LOO range 0.44–0.54; H2 extension 0.32 [0.02, 0.58] and the 0.29 RTM-adjusted value; per-set H2 V-JEPA values; per-set ICCs; slope 0.62 [0.52, 0.71]; calibration MAE 2.68; macro-F1 CI; Partial-S column; model-count shortcut r = 0.908; 120-frame slope 0.54, the residual correlation of 0.74 and the average of 0.61; item correlations in §6.8; "0.16 to 0.27" item-profile range; "70%" and "3,169"; H5 +0.64; the 120-frame cost of $0.46; the pre-specified probe's −0.09 and the difference 0.58 [0.15, 0.98] (these agree with the pre-registration's Gate A note, but no result file gives the CI).
- **Checked and consistent.** All other values in Table 2, §6.2–6.3 and Figs. 3b, 5 and 6. Both confusion matrices against their per-class F1, macro-F1 and accuracy. Published-row F1 means. Grounding (0.59 [0.57, 0.62], 0.86 [0.76, 0.97], 22/37 mm, 3,331, 0.75 [0.67, 0.84], n = 94, item profile 0.30 [0.21, 0.37], 1.70 and 0.26). Masked r and mean |Δ| (0.72, +0.24, 0.88). Forced-guess values. Noise ceiling (√(3·0.333/1.667) = 0.77) and its consistency with the third rater (0.41). H3 arithmetic. Editing-test counts (appendix means agree with the JSON differences). The flagged-version contrasts, cut mentions, tracker accuracy, V-JEPA settings, model-count r/MAE, identifier permutation p-values, panel ICCs, the H6-style +0.41, the run count (126 + 20 + 245 = 391), and the abstract length (≈250 words).

---

## 2. Is each claim supported at the strength stated?

1. **Abstract.**
   - Two exploratory results are presented before the sentence "In exploratory analyses". These are the specification range "(0.23–0.37 across adjustment specifications)" and the matched human reference ("Judged on the same footing … 0.37 and a single expert 0.41"). Both come from Addendum D or the review rounds. Move them after that sentence or label them.
   - "120 evenly spaced frames gave agreement similar to self-directed viewing" leaves out two things. The frames were cropped to the pad by the authors' pipeline, and calibration was worse (MAE 3.70 vs 3.16, macro-F1 0.51 vs 0.65). Write "120 evenly spaced frames cropped to the practice pad gave a similar correlation with experts".
2. **"At about the level of a single expert"** (Conclusions) and "comparable to … a single expert" (Discussion). These rest on 0.37 vs 0.41, a difference of −0.05 [−0.24, 0.13]. That interval does not establish equivalence. On the independent replication set the expert was clearly higher (0.31 vs 0.47; `diff_matched_ext` −0.17 [−0.41, 0.07]). The pooled comparison relies on the test split, where the paper itself says the model's estimate is optimistic and the rater's (0.23) is unusually low. Write: "not detectably different from a single expert (0.37 vs 0.41; difference −0.05 [−0.24, 0.13]), though below one on the replication set alone".
3. **Editing test.** Reporting against the intact video, the cut mentions and the counts by arm is a real improvement. Four sentences still go further than the data.
   - "Two features of the edits could produce such a pattern without the cited content mattering, and neither did" (l.266). The cut analysis conditions on a post-treatment variable: which versions the model flagged. It shows that the effect persists among flagged versions (n = 10 and 16). It does not show that visibility contributed nothing. Write "neither explains the pattern on its own", and define the n's as videos in which both versions were flagged.
   - "Nor did they follow throughput as the model counted it." This is true for sutures and knots. But the model's own efficiency counts did change when blamed moments were removed. Needle regrasps fell by 1.55 [0.50, 2.55] relative to intact, and dropped needle/thread by 0.25 [0.10, 0.45] (JSON). The next paragraph raises exactly this efficiency reading, so report these two numbers there. Also say that the 2.16 [1.57, 2.81] adjustment covers sutures completed, knots and regrasps.
   - "The test therefore shows that the moments the model cites carry information that its score depends on, in the direction it claims" (l.268). For blamed moments the direction holds only relative to random cuts, not against the intact video. Add "relative to removing uncited moments". Add the same qualifier to the Introduction's contribution sentence (l.69: "shifted its score in the direction of their valence") and to the Discussion (l.294: "in the direction it claimed").
4. **Viewing conditions.** "Self-directed viewing was not necessary for the model's performance, since a fixed, dense sample of the work area served as well" (l.279) is stated as a fact. It rests on one unreplicated run per arm on the test split, the crop was chosen by the authors, and calibration was worse. The Discussion's "suggest" is the right strength, so use it in §6.9 as well. The Fig. 6 caption's "Only the input changed" contradicts l.279 ("The prompt's paragraph describing the input was adapted"). Write "Only the input, and the prompt paragraph describing it, changed".
5. **V-JEPA probe comparison.** This is now appropriately sized: set adjustment, set-wise results, the expected-overlap benchmark of ≈0.23, mutual partials, and "linear probe". Three smaller points remain.
   - The text reports the average of the two (0.47 [0.25, 0.63]) but not its gain over the model alone, +0.09 [−0.11, 0.28] (`avg_gain_all`). Readers will infer a gain that is not significant, so add it.
   - "Neither made the other redundant" can be misread. Two noisy measures of one common signal would also each keep a partial correlation. That is consistent with the preceding sentence but worth one clause.
   - The ridge penalty was chosen by CV error over all 268 videos, including the 80 extension videos whose labels the out-of-fold predictions then score (`review2_analysis.py`). This involves one scalar and is negligible, but "no probe saw the label of a video it scored" should mention it.
6. **Matched human reference.** It is supported as stated in §6.2 ("comparable to, not better than"). The per-set reversal is reported, which is good.
7. **H3.** "H3 shows that the model's scale is interchangeable with an expert's" (l.234) is too strong. The result fails the 95% bound, and under the planned Holm family it fails at one-sided 0.05 as well (see §3, item 1). Write "was non-inferior at the pre-registered margin (90% interval)".
8. **Robustness rows.** The Fig. 3 caption says "Unless stated, the statistic is the pre-registered partial Spearman correlation". According to `review2_analysis.py` (`flexP`), the "+ trial arm", "+ model's own counts" and "+ instrument kinematics" rows add covariates to the *flexible raw-value* specification, not to the rank specification. State this in the caption and in §4, and say that each is compared with the flexible row (0.38).
9. **"Every residualisation".** §4 says pooled statistics add a set indicator to every residualisation. The H2 code (`h2()`) has no set indicator, which is correct because it matches the pre-registered H2. State the exception.

---

## 3. Fidelity to the pre-registration (Table S1, deviations list)

Most of it is faithful: H1, H1b, Gate A, Gate B, H4 not tested, H5 with its logged phase change, H7 not run, the reduced extension with its interim look, 3,000 vs 10,000 resamples, and the repeat-sample replacements (three replacements, as in the log). The following are missing or misdescribed.

1. **Holm family changed without being reported. This matters for H3.**
   - The pre-registration says "Holm across H2–H4". With H4 dropped, the manuscript applies Holm over {H2, H3} (thresholds 0.025 and 0.05; Table S1 "Holm (0.05)").
   - Under the planned three-hypothesis family, H2 (p = 0.008) passes at 0.0167, but H3 (p = 0.031) would face 0.025 and **would not be met**.
   - Dropping an untested hypothesis from the family can be defended. It was decided for cost reasons before the extension was scored. But it is a deviation, it is absent from both the log and the deviations list, and it decides H3's outcome.
   - Report it, and give H3's outcome under both families.
2. **Pre-registered masked-ID arm: the result is not reported.** The pre-registration specifies 10 repeat-sample videos re-scored with the ID blurred, and the masked-vs-original shift compared with the repeat-vs-original shift. The manuscript mentions only "(and, pre-registered, 10 of them earlier)" (Table S4), and Fig. 1 shows "10 masked". Give the comparison and its result, and add a row to Table S1.
3. **H6 outcome is framed on the exploratory tests.**
   - Table S1's H6 row leads with "valence tests supported". Those are Addendum B's tests, specified on 19 Dec after the internal review.
   - The pre-registered H6 contrast (|ΔGRS| cited vs uncited) gave +0.41, p = 0.06, so it was **not supported** at the pre-registered α.
   - Lead with that, give the praised (+0.90, p = 0.006) and blamed (−0.07) components, and mark the valence tests "exploratory (Addendum B)".
   - Also state the other design changes: cited windows were defined without the pre-registered "evidence timestamps ±2 s", and the pre-registered test was a paired Wilcoxon (say which test gave p = 0.06).
4. **H3 by item was not reported.** The pre-registration says "Repeated for each OSATS item" for H3. Neither the item-level ICCs nor the item-level panel replacement appears anywhere, and the omission is not listed as a deviation.
5. **The human reference was pre-registered but is described as added.** The H1 plan says "Also reported: the same partial correlation for each human rater against the mean of the other two, as a human reference". Appendix B lists the "matched human reference" among the analyses requested by the internal review. Only putting the *model* on the same footing was new. Say so in Table S1 (H1 row) and in Appendix B.
6. **Deviation 4 is not in the deviations log.** The list says each deviation was "logged before the affected data were scored or analysed". Deviation 4 (H6 modified, H7 not run, glass box only in the appendix) is not in the rev20 deviations log. Say where it was recorded (Addendum B plan, date) or soften the claim for that item.
7. **H2 comparator.** The plan names frozen V-JEPA CV predictions (the pre-specified probe) as the H2 reference. Table 2 reports only the refitted four-layer probes. Add the pre-specified probe's H2 value, or note the substitution.
8. **Glass box.** H1b's plan asks for its r, MAE, bias and macro-F1. Appendix C gives r and macro-F1 on 43 videos only.
9. **Exclusion reason for three test videos is inconsistent.**
   - The pre-registration says E04A, F10I and I33C "failed tracking QC".
   - Appendix C says the 43 are the test videos "whose frames had not been used to train the tip detector", and §3.4 says the detector was trained on "three AIxSuture videos".
   - Say which is true, and whether tip-detector training used test-split frames. That would matter for the glass box and for grounding on those videos.
10. **Development calls.** The pre-registration says "49 model calls; $32 including the pilot", while §5 and Fig. 1 say "44 model calls". Reconcile the two (for example, "44 plus 5 pilot calls").
11. **Smaller omissions.**
    - The pre-registered failure rule ("retry up to 3 times … reported as missing") has no outcome. State the number of retries or invalid outputs, even if zero.
    - Q1 in the Introduction is called "descriptive, with a pre-registered gate". It is H1b, a pre-registered secondary hypothesis with a 0.05 margin.
    - §5 says Gate A required "the H1 lower bound … to exceed zero and the frozen V-JEPA baseline". The gate compares the *point estimate* with the probe (Table S1 has this right).
    - The trivial log entry on "time" wording and the optional post-cutoff data plan are omitted. Either is acceptable, but one line would make the list complete.
12. **Exploratory results that read as confirmatory.** The abstract's specification range and matched reference (§2 item 1). The Conclusions' "at about the level of a single expert". The H6 row (item 3 above).

---

## 4. Review 2's required changes

**Done.**
- N4 (V-JEPA).
- N6 (range with CIs).
- C1–C3, C5–C8, C10–C15, C18–C23, C25.
- Most of N1.
- From N3: contrasts against the intact video, counts by arm, cut mentions, window-selection rule, source set, renamed section and figure.
- From N5: "internal, AI-assisted".
- 4b.1, 4b.4–6, 4b.8, 4b.10–15.
- The six flagged colon sentences.
- Display items reduced to 8, and the abstract to about 250 words.

**Partly done or not done.**
1. **C24 / N5.** The `[repository]` placeholder is still in red (l.308).
   - `release/README.md` lists `plans/`, `prompts/` (including the frame-arm input paragraphs), `outputs/`, `read_logs/`, `results/` and `MANIFEST.sha256`. None of these exists in the release folder yet, and `code/` has only two scripts.
   - The exported pre-registration contains later status notes ("Gate A passed", "Step 2 done"). So only the document host's revision history can show that the hypotheses came before the test-split calls. Export that history, with timestamps, into the release.
2. **Release script does not reproduce the cited files.** `review2_analysis.py` says it produces `review2_stats.csv`, `_b` and `_robustness`, but it writes `review2_stats_rerun.csv` with different row names (`sc268_*`, `rob_*`). It also has no code for the viewing-condition (`lad_*`) or editing-test statistics, although its docstring claims both. Make it reproduce the files the paper cites.
3. **C4.** The sign is fixed, but the values should be the shared-resample ones (§1a, item 9).
4. **C9.** §4 (l.121) still says the shortcut "scores exactly zero" under the flexible specification. Its residual has zero variance, so the correlation is undefined. Use "0 by construction", as §6.2 already does.
5. **C16.** Fixed for the axis label. The caption still mislabels the covariate rows (§2, item 8).
6. **C17.** Not done. Appendix C still says "98% of its observation windows … fell inside these densely read stretches" (l.559), with no comparison with chance, although 98% of the recording was read densely. Drop it or compare it with chance.
7. **C26.** Not done. File names do not match the printed numbers (for example, `fig1_scores.png` is Figure 2). Rename before submission.
8. **N2.**
   - The replication of the 120-frame and last-3-frames arms was not run. This is acknowledged, which is acceptable for a preprint, but then §6.9's "was not necessary" must be hedged (§2, item 4).
   - The adapted frame-arm prompt paragraph is not given anywhere (the README places it in `prompts/`, which is absent).
9. **N3.**
   - The kinematics-matched control was not run. This is acknowledged. Fine for a preprint, provided the wording in §2 item 3 is fixed.
10. **4b.2.**
    - The keypoint detector's architecture is not named.
    - The "brief driver event" (wrap) detector is not described.
    - The text does not explain why 51 videos enter the phase analysis. The deviations log explains it ("tracker-QC videos with all three phases, 51 of 119"); copy that.
    - The text does not say whether the 30 validation videos are disjoint from the three training videos.
11. **4b.3.** Frames per clip and the ridge grid are not given. The code uses 10^−1 to 10^7 in half-decade steps.
12. **4b.7.**
    - "with the API's default response storage" should say `store: true` for all 391 runs, as the README does.
    - The training-use setting is still not stated.
13. **4b.9.** Not done. Respect for tissue has the highest item-profile agreement (Fig. 4c, ≈0.5) but the worst absolute agreement (r = 0.58).
14. **Carried over from review 2's status table.**
    - M2: no residual scatter (e_y vs e_ŷ) for the primary result.
    - M4: no PRE/POST AUC within count strata.
    - M11: knot and dropped-needle counts are not checked against the tracks.
    - All three are optional for a preprint.
15. **Section 6, item 4.** The 178 unscored videos and an open-weights model were not run. This is acknowledged in Next steps.

---

## 5. Style: remaining "setup-then-colon" constructions in prose

**Clear instances.**
- §6.4 (l.237): "Respect for tissue was the exception (r = 0.58, bias +0.95; …): the model defaulted to 'gentle handling' …". Suggested: "Respect for tissue was the exception (…). The model defaulted to …"
- Appendix C, coaching themes (l.561): "The coaching did shift with skill: trimming and stitch spacing were raised for 86% …". Suggested: "The coaching did shift with skill. Trimming and stitch spacing were raised …"

**Borderline (an elaborating colon, not a list).**
- §1 ¶2 (l.59): "AIxSuture … is the main public benchmark for open suturing: 314 five-minute videos …"
- §3.4 (l.101): "we used instrument tracks computed for every video: the image positions of …"
- §6.3 (l.234): "(expert pairs 0.67–0.82; mean 0.741): difference −0.012 …"

The other colons introduce lists or equations, or are captions' panel descriptions. The review-2 fix in §6.8 ("The effect was also global rather than item-specific. Removing …") keeps the setup-reveal rhythm with a full stop. That is acceptable.

---

## 6. Verdict and remaining fixes

**Verdict: minor fixes needed.** The science and the sizing of the core claims are now sound. The paper should not be posted until three things are done: the release placeholder and missing release contents are fixed, the pre-registration reporting gaps (Holm family, masked-ID arm, H6 framing) are closed, and the twelve number mismatches are corrected. All of these are text, table or release changes, and none needs new model runs.

**Ranked fixes (at most 10).**

1. **Pre-registration reporting.**
   - Disclose the change of the Holm family from {H2, H3, H4} to {H2, H3}, give H3's outcome under the planned family (not met: p = 0.031 > 0.025), and reword "meets the pre-registered criterion" and "interchangeable" accordingly.
   - Report the pre-registered 10-video masked-vs-repeat comparison.
   - Rewrite Table S1's H6 row to lead with "pre-registered contrast not supported (+0.41, p = 0.06)", and label the valence tests exploratory.
2. **Correct the twelve values in §1a.** Re-round all statistics directly from full precision (the double-rounding pattern), and use the shared-resample files everywhere, including the masked-rerun and editing-test intervals.
3. **Complete Table S1 and the deviations list.**
   - H3 item-level analysis (report it or log it as a deviation).
   - Pre-registered human reference under H1.
   - Where deviation 4 was logged.
   - The pre-specified probe's H2 value.
   - The glass box's MAE and bias.
   - Retries or failures.
   - Reconcile 44 vs 49 development calls, and QC failure vs tracker training for E04A, F10I and I33C.
   - Q1 is H1b, and fix the §5 Gate A wording.
4. **Abstract and Conclusions.**
   - Move or label the exploratory specification range and matched reference.
   - Replace "at about the level of a single expert" with the difference and its CI, and note the replication-set reversal.
   - Say the 120 frames were cropped.
5. **Editing-test wording.**
   - "neither did" → "neither explains the pattern on its own".
   - Report the regrasp (−1.55 [−2.55, −0.50]) and dropped-needle changes next to the efficiency caveat.
   - Name the covariates in the 2.16 adjustment.
   - Add "relative to removing uncited moments" in the Introduction, §6.8 and the Discussion.
6. **Viewing conditions.** Hedge §6.9's "Self-directed viewing was not necessary …" to match the Discussion, and correct the Fig. 6 caption ("Only the input changed").
7. **Release.**
   - Fill `[repository]`.
   - Add the folders the README promises (plans, prompts including the frame-arm paragraphs, outputs, read logs, results, manifest) and the pre-registration's revision history with timestamps.
   - Make `review2_analysis.py` regenerate the exact files and rows the paper cites, including the viewing-condition and editing-test statistics.
8. **Methods clarity.**
   - The Fig. 3b and §4 covariate rows use the flexible specification.
   - H2 has no set indicator.
   - Confirm that the shortcut's 0.06 and 0.08 come from the 268-video fit.
   - One saturated-specification description.
   - Ridge α selection used extension labels.
   - Add the gain of the model–probe average (+0.09 [−0.11, 0.28]).
   - Say `store: true`.
   - "about 0.3–0.4" vs "0.23–0.37".
9. **Leftovers from review 2.**
   - C17: drop or benchmark the 98%.
   - C9: "exactly zero".
   - 4b.2: detector architecture, wrap detector, 51 videos, disjointness of the validation videos.
   - 4b.3: ridge grid, frames per clip.
   - 4b.9: one sentence on respect for tissue.
   - C26: file names.
10. **Style and figures.**
    - Rewrite the two clear colon reveals (l.237, l.561), and optionally the three borderline ones.
    - The Fig. 3b x-axis label is clipped ("…with expert").
    - In Fig. 4c the legend text overlaps the respect-for-tissue bar.
