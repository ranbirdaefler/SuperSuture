# Review 1. "Rating surgical skill beyond the stitch count: a pre-registered zero-shot evaluation of a frontier video model"

Reviewer stance: adversarial but fair, as for MICCAI / IJCARS / npj Digital Medicine / MedIA. Judged only from the manuscript (`manuscript.tex`, `manuscript.pdf`, Figures 1–3).

---

## 1. Summary of the paper

The author evaluates a proprietary reasoning model with an agentic video-reading tool (GPT-6.3 Astra) as a zero-shot OSATS rater on AIxSuture (open suturing on practice pads, 157 students × PRE/POST). The paper's starting observation is that a two-variable regression on suture count and PRE/POST timepoint (the "shortcut") reaches r = 0.937 with the three-rater mean GRS on the 46-video official test split, so high agreement with experts is weak evidence of technique assessment. The protocol was chosen on 10 development videos and pre-registered. On the test split the model reaches r = 0.913 (published best, PRA, 0.908). The primary hypothesis (H1) is a rank-residualised partial Spearman correlation between model and expert scores controlling for suture count and timepoint: 0.49 [0.22, 0.65] on the test split and 0.38 on 126 videos, against −0.09 for a frozen V-JEPA + ridge baseline. Secondary results are a within-student PRE→POST change correlation beyond change in suture count (H2, ρ = 0.30, 63 students), ICC non-inferiority against individual raters (H3, 0.729 vs 0.741, margin 0.05), item-level agreement, memorisation probes, and a descriptive analysis of where the model chose to read. Thresholded classification is poor (macro-F1 0.65; 0.72 after linear calibration), which the author attributes to range compression.

The study is unusually careful for an LLM-evaluation paper (pre-specified gates, a deviations log, a shortcut baseline, a memorisation section, honest limitations). The core idea, a beyond-throughput metric for skill benchmarks, is valuable. The problem is that the headline claim ("recovers skill beyond the stitch count", "measures technique") currently rests on (a) one 46-video estimate that shrinks substantially on the extension set, (b) a residualisation that does not fully remove the shortcut (the shortcut itself scores 0.06, not the "zero by construction" claimed), (c) a weak, self-built comparator, (d) a pre-registration the reader cannot verify, plus a mid-study design change made after an interim look, and (e) an unclosed leakage route through the handwritten ID card the model is known to read. Several internal inconsistencies and overclaims also need fixing.

## 2. Overall recommendation

**Major revision.** The question and design are good and most fixes need only existing model outputs or about US$200 of new runs. As written, though, the primary claim is overstated relative to its replicated effect size, and the comparisons that would make it convincing are missing.

---

## 3. MAJOR issues

### M1. The "beyond the stitch count" construct is not cleanly isolated by the primary statistic

**Problem.**
- The manuscript says three times that the shortcut "scores zero by construction" (Methods l.125, Abstract l.49, Discussion l.264), yet Table 2 reports the shortcut's partial S+T as **0.06**. The reason is that ranking is non-linear. A linear function of raw (s, t) is not a linear function of (rank s, t), so regressing ranks on ranks leaves part of the shortcut in the residual. This shows that the H1 residual still contains throughput information.
- The residualisation is additive in rank(s) and t. Figure 2a shows a strongly non-linear count–score relation (steep between about 2 and 3.5 sutures, flat above) and a PRE/POST difference that varies with count, i.e. an s×t interaction. Any model whose output tracks a non-linear or interacting function of count and timepoint will score a positive H1 without any technique information.
- "Completed suture count" is a coarse throughput proxy. A video model also sees sutures started but not finished, knots, needle passes, idle time and speed, all of which are throughput and all of which experts' GRS may reflect. The model's own JSON includes `sutures_started`, `knots_tied` and `needle_regrasps_estimate`, and the author has instrument tracks (Section 6.7). A positive residual correlation could therefore reflect finer-grained throughput rather than technique. The title and abstract ("measuring technique") go further than the evidence.
- Figure 2a suggests the dataset's suture count takes half-integer values (clusters at 0.5, 1.5, 2.5, …). The variable is never defined. Who counted, was it completed or started sutures, and is it an average of rater counts? If it is rater-derived, the shortcut is not "two facts that need no video analysis" (Abstract l.45).

**Why it matters.** H1 is the paper's primary hypothesis and the basis of the title.

**Fix.**
1. Replace "zero by construction" with the actual value, or residualise in a way that gives exactly zero for the shortcut. Options are a saturated count×timepoint cell-mean model (dummies for every cell), or including s, s², and s×t terms. Report H1 under (i) the current specification, (ii) a saturated/flexible specification, and (iii) Pearson partial on raw scores.
2. Add a **throughput+kinematics control**. Partial out suture count, sutures started, knots and timepoint, plus instrument-track features (path length, idle fraction, mean speed, number of movements). Report the model's partial correlation after these controls. If it survives, the paper becomes much stronger. All of this can be done with existing outputs.
3. Define the suture-count variable precisely in Section 2.1.
4. Reword the claim to what is measured, e.g. "captures expert-rated variation not explained by suture count and training timepoint". Keep "technique" for the Discussion, hedged.

### M2. The primary effect is likely inflated on the test split, and the honest replicated estimate is around 0.3

**Problem.** H1 is 0.49 on the 46 test videos and 0.38 on all 126. A back-of-envelope Fisher decomposition of those two numbers puts the 80-video extension alone at roughly 0.3. The within count+timepoint stratum analysis gives 0.30 [0.03, 0.62], and H2 gives 0.30. Scoring of the extension was conditional on Gate A passing on the test split, so the pooled 126-video estimate is also biased upward (it includes the data that had to pass a threshold). The abstract leads with 0.49 only.

**Why it matters.** Reviewers will recognise the winner's-curse pattern. The replicated effect (~0.3) is about the same as the human-rater reference values (0.19–0.30), which changes the story from "better than individual raters at beyond-shortcut information" to "comparable to them".

**Fix.** Report H1 on the **extension set alone** as an independent replication, with its CI. Lead the abstract with test and replication side by side. Add a leave-one-student-out influence analysis for the test-split H1, and a residual scatter plot (e_y vs e_ŷ). The primary result currently has no figure.

### M3. The pre-registration is unverifiable, and the extension was a post-interim design change

**Problem.**
- No registry link, DOI or timestamp is given. The pre-registration "will be released at [repository]". A self-held document provides no protection against post-hoc choices in the eyes of a reviewer. The title says "pre-registered".
- The extension decision (Section 5, item 3) was made **after** observing the test-split H2 estimate (0.37 [−0.15, 0.79], non-significant). Data were then added and H2 was tested on the pooled 63 students including the 23 already seen. This is optional stopping. Logging the change before scoring the extension does not remove the problem, because the decision depended on the interim result.
- The deviation reduced the pre-registered extension from 268 to 80 videos, justified "on power grounds" (Appendix B, deviation 2). Fewer videos cannot be justified by power. The whole study cost about US$155, and the remaining ~178 train/validation videos would cost about US$150. A reviewer will ask why the pre-registered plan was not simply run.
- Several analyses look exploratory but are not labelled: within-stratum correlations with their thresholds (≥8 / ≥6 per stratum), the partial-S comparison with Surg-Pico, item analyses, the read-density analysis (idle < 5 mm/s, speed quintiles, 51/119 videos), and the "below 17 / 30 or more" cut-offs in Section 6.1.
- The power claim ("about 80% power for a true partial correlation of 0.3" with 63 pairs) is optimistic. A Fisher-z calculation gives about 77% at one-sided α = 0.05 and about 66% at the Holm-adjusted 0.025 that H2 would face. Spearman's lower efficiency reduces both further.

**Fix.**
1. Post the pre-registration and deviations log with a verifiable timestamp (OSF registration, or at least a public git commit or hash posted before test scoring), and cite it in the abstract.
2. Score the remaining videos as originally pre-registered (~US$150). This restores the plan, gives H1/H2/H3 real power, and enables the trial-arm comparison. If that is impossible, report H2 on the 40 extension students alone, which is free of the optional-stopping problem.
3. Add a table listing each pre-registered hypothesis, its test, set, α, outcome and any deviation. Label every other analysis "exploratory".
4. Restate the power calculation with its α, test and method.
5. State explicitly that every reported model score is the first and only run per video (no selection among runs), and give the dates of pre-registration and of each scoring stage.

### M4. Leakage via the handwritten ID card and other PRE/POST cues is not closed

**Problem.** The paper says the model **reads** the four-character ID on the practice card (Section 6.6, Table 4). Figure 3 shows an ID of the form "H13A". If the ID encodes timepoint (e.g., A/B), trial arm (e.g., H = head-mounted display) or student, the model receives exactly the metadata the prompt claims to withhold (Section 3.2). Other plausible cues are sutures from the PRE session still on the pad, different lighting or setup between sessions, and clothing. The only control is a masked-ID rerun on **10** test videos with no CI or equivalence test. Its mean |Δ| (0.85) is 30% *larger* than run-to-run variation (0.65), and the text describes it as "no more than ordinary run-to-run variation".

Timepoint leakage cannot inflate the S+T partial, because true timepoint is partialled out. It **can** inflate the overall r = 0.913, the S-only partial (0.65, the number compared with Surg-Pico), and the within-count result (0.47), where the text claims "the model has to infer this from the video". If the ID or rater knowledge encodes trial arm, it could also leak into the S+T residual. Trial arm is not a covariate.

**Fix.**
1. State the ID format and whether any character encodes arm, timepoint or session.
2. **Rerun all 46 test videos with the ID masked** (~US$40). Report all primary metrics on the masked runs, or make masked runs primary.
3. Add trial arm as a covariate in H1 and H2 (existing data).
4. Search all rationales and `how_i_looked` fields for mentions of the card, ID, "before/after training", "second attempt", etc., and report the counts (existing outputs).
5. Within suture-count strata, report how well the model's score separates PRE from POST (AUC), and whether that separation persists on masked runs.

### M5. The memorisation probes are weak, and one is interpreted backwards

**Problem.**
- *Mirror/colour.* Memorisation predicts that perturbation **degrades** agreement (recognition breaks). The observed result (MAE 5.33 vs 4.42, "slightly worse… not better") is therefore at best uninformative and at worst mildly consistent with memorisation. Mirroring also turns right-handed into left-handed technique, which could legitimately change ratings, so the probe is confounded either way.
- *Label recall.* The model "claimed none of the 90 values". Self-report of not knowing is weak evidence, because models are trained to decline.
- *Recognition.* n = 2.
- *Masked ID.* See M4. n = 10 and no interval. Calling it "decisive" (l.231) is an overclaim. Memorisation could also key on visual content rather than the ID.
- "Bounded by the probes above" (Limitations) overstates what the probes do. They do not bound anything.

**Fix.** Drop or reframe the mirror probe; if kept, use colour/brightness shifts only. Replace the label-recall probe with a forced-guess probe (the model must guess GRS and PRE/POST for N IDs; compare with chance and with the shortcut). The full-test masked rerun (M4) becomes the main probe. Report masked-vs-unmasked agreement metrics with CIs, and a paired per-video comparison of |Δ_masked| vs |Δ_repeat| (the same 10 videos were used, per deviation 1). Rewrite the Limitations sentence.

### M6. Comparators are not fair enough to support the comparative claims

**Problem.**
- **Frozen V-JEPA is a weak, self-built baseline.** Its overall r is 0.768 against 0.882 for the published fine-tuned V-JEPA, using temporal mean-pooling of 8 segments and a ridge head. It is the only trained comparator for H1 and the only bar in Gate A. A model trained to predict the GRS will learn the shortcut, so its residual signal is small by design. Comparing partial correlations between models of very different overall accuracy is also confounded.
- **Selective reporting of the comparator.** The abstract reports V-JEPA's test-split −0.09. On 126 videos the within count+timepoint value is +0.24 [−0.05, 0.54], "not significantly different" from the model. V-JEPA's H1 on 126 videos and its H2 on 63 students are not reported, even though cross-validated predictions exist for all 126 (Figure 2 caption). Section 6.3 says the 23 test students are "where every comparator could be computed", which contradicts this.
- **Published models.** The comparisons are unpaired and reported without the published models' uncertainty. Published values may be seed averages while the model gives a single run. Identity of split, label definition (three-rater mean), and class thresholds for each published row is asserted but not demonstrated.
- **"Matching PRA".** The argument that PRA's 0.908 "lies inside [the model's] confidence interval" is not an equivalence test. The shortcut's 0.937 lies inside the same interval [0.884, 0.943], yet the text says the shortcut "correlated more strongly still". The two framings cannot both hold.
- **Surg-Pico** (0.47, cross-validated over 314 videos, partial on count only) is compared with the model's 0.65 on 46 test videos. Different estimand, sample and estimation, and possibly Pearson vs Spearman. Note also that the shortcut itself scores 0.54 on partial-S, which already exceeds Surg-Pico on this metric. Partial-S is dominated by timepoint inference and is a poor yardstick.
- **The shortcut uses ground-truth counts.** A deployable version would use the model's own counts (r = 0.93 with the dataset's).

**Fix.**
1. Report every comparator on every set (V-JEPA H1 on 126, H2 on 63), with CIs of the model−comparator differences.
2. Add a stronger trained comparator. Options are a V-JEPA ridge trained directly on the **shortcut residual** (the fair test of whether frozen features carry beyond-throughput information), a fine-tuned V-JEPA regression model trained on the author's GPU, or per-video predictions requested from the PRA authors. The PRA route would also answer the paper's own open question of whether fine-tuned models capture skill beyond the count.
3. Replace "matching/level with" with "comparable point estimates; the test split cannot distinguish them".
4. Move the Surg-Pico comparison to the Discussion, compute the model's partial-S on all 126 videos, and state the estimand differences.
5. Add a "model-count shortcut" row.

### M7. The H3 "fourth rater" claim is fragile and lacks the reference that would make it meaningful

**Problem.**
- The 95% CI of the difference, [−0.052, 0.025], **crosses** the −0.05 margin; the text says it "touches" it. Non-inferiority passes only at one-sided α = 0.05 (a 90% two-sided interval). CONSORT non-inferiority practice uses the 95% two-sided lower bound (one-sided 0.025), under which H3 fails. The abstract reports "non-inferior within a 0.05 margin" with no caveat.
- The margin is justified by the observed spread of expert-pair ICCs (0.67–0.82 "across the 126 videos"). That is a post-hoc justification and is reported in Methods.
- **Missing reference.** ICC(2,1) on these 126 videos is driven mostly by the large PRE/POST spread. The shortcut (r = 0.937 with the mean) would probably also pass as a "fourth rater". Without the shortcut's and V-JEPA's ICC with each expert, H3 says little about technique.
- Only the mean of three model–expert ICCs is given; per-rater values are not. The abstract's "agreed with each expert" is therefore unsupported. H3 on the test split alone is not reported, and the panel-replacement analysis does not say whether ICC(2,1) or ICC(2,3) is used.

**Fix.** Report per-rater ICCs, the shortcut's and V-JEPA's ICCs, H3 by set (test, extension), and the 90% CI matching the one-sided test. Justify the margin a priori, or cite the pre-registration text that does. Soften the abstract.

### M8. The human reference for H1 is mismatched, and rater blinding is not addressed

**Problem.** The model is compared against the three-rater mean, while each rater is compared against the mean of the other two (0.19, 0.21, 0.30). The text calls this "conservative for the raters". In fact it makes the comparison uninterpretable, and readers will take 0.49 vs 0.19–0.30 as "the model beats individual experts on beyond-shortcut information". The set used for the rater values (test or 126) is not stated. There is no noise ceiling. Rater-rater residual agreement of ~0.2–0.3 implies that the expert-mean residual is largely rater idiosyncrasy, which caps any achievable partial correlation. The paper also never says whether raters were blind to timepoint and trial arm. If they were not, part of the shortcut's r = 0.94, and of the expert "change" in H2, reflects rater expectation rather than performance.

**Fix.** Compute the model's partial correlation against each leave-one-rater-out pair mean and average it. That is the matched comparison to the raters' 0.19–0.30. Also report model vs each single rater against rater vs rater. Estimate a noise ceiling from split-rater reliability of the residuals. State rater blinding, citing the dataset paper.

### M9. Inference details are under-specified, and some choices are fragile at n = 23 clusters

**Problem.**
- Percentile bootstrap with 23 clusters under-covers. The test-split r interval [0.884, 0.943] is *narrower* than the iid Fisher interval for n = 46 ([0.85, 0.95]), even though clustering should widen it. This needs checking.
- p-values defined as "share of bootstrap resamples on the wrong side of the null" are CI inversions, not tests under the null.
- It is not stated whether ranks and residualisation are recomputed within each resample.
- Within-stratum pooling uses Pearson-style Fisher weights (n_k − 3) for Spearman ρ in strata as small as 6, where ρ = ±1 is possible (artanh undefined). Which strata qualify can also change between resamples.
- Two-sided 95% CIs sit beside one-sided α = 0.05 tests, which produces the H3 confusion.
- H1 lies outside the Holm family. That is fine if it is a gatekeeper, but it should be stated as a hierarchical procedure.

**Fix.** Use a permutation test for H1 (permute model residuals across students, keeping PRE/POST pairs) and for H2. Use BCa intervals or report Fisher intervals alongside. State whether residualisation is redone per resample. Explain how ρ = ±1 and varying strata are handled, or use a stratified rank statistic (e.g. a stratified Kendall's τ, or a mixed model with stratum fixed effects). Report 90% CIs for one-sided tests. Describe the multiplicity strategy as gatekeeping.

### M10. Nothing isolates what drives the model's performance, and the "active reading" story is not tested

**Problem.** The paper emphasises that the model "chooses which segments, frame rates and image regions to inspect". Yet it inspected **98% of every recording at ≥ 1 fps**, almost always cropped, and density varied only about 30% between phases (2.56 vs 1.92 fps). That looks close to dense uniform sampling. No ablation shows that the choices matter. Section 6.7 is descriptive and supports no claim. The model also "close-reads the final seconds" in 99% of runs, so the beyond-shortcut signal may come largely from the appearance of the **finished closure** (quality of final product) rather than from technique during the procedure. Finally, the counts block, which asks the model to count sutures, was chosen on 10 development videos (MAE 3.77 vs 4.42, within noise at n = 10) and may anchor the GRS on throughput.

**Fix.** Run cheap ablations on the 46 test videos and report r, MAE and H1 for each:
- (a) a fixed uniform 1–2 fps cropped sampling with no read tool (same token budget);
- (b) the final frame(s) only;
- (c) the first two minutes only;
- (d) the prompt without the counts block;
- (e) a text-only prompt given suture count and timepoint, which tests the model's prior.

If budget allows, also run one other VLM (open-weights or another frontier model) with the same prompt to show the result is not model-idiosyncratic. Each arm costs roughly US$10–40.

### M11. The explanations are presented as the main value but are not evaluated at all

**Problem.** The Abstract/Conclusions say the model's "value lies… in measuring technique without labelled data and explaining its ratings", and the Discussion says "it explained each score with timestamped observations". No observation, timestamp, count or coaching point is checked. The Limitations admit this, but the claim stays in the abstract.

**Fix.** Several faithfulness checks need only existing outputs:
- the share of `evidence_t` and observation windows that fall inside windows the model actually read at ≥ 1 fps (citing times it never inspected would indicate confabulation);
- alignment of knot-related observations with tracked knot-tying periods;
- accuracy of `dropped_needle_or_thread` and `knots_tied` against tracking or manual spot checks;
- whether the `confidence` field predicts absolute error.

Show 2–3 annotated example outputs in the supplement. Ideally add a small blinded surgeon/educator rating of 15–20 videos' observations and coaching. Otherwise remove "explaining its ratings" from the value claim.

### M12. Methods needed for reproducibility are missing

**Problem.**
- Instrument tracks (source, tracker, calibration to mm/s), the knot-tying detector ("instrument wraps"), and the "card detector" (deviation 1) appear in Results/Appendix with no method.
- Why only 51 videos have all three phases, and 119 have speed data, is not explained.
- Frozen V-JEPA details are missing (checkpoint/size, frames per segment, resolution, pooling, ridge grid).
- The shortcut's fitted coefficients are not given, whereas the calibration equation is.
- Many numbers lack a stated set: the rater partials (0.19–0.30), "GRS correlated with suture count at r = 0.88 vs 0.90", the model count accuracy (r = 0.93, MAE 0.48), and which run (uncalibrated?) the ICCs use.
- The model's GRS bias is never reported, although "bias" is defined. The item biases sum to about +1.2 GRS points on the test split.
- No model snapshot identifier, call dates, server-side tool version, or data-retention setting is given.
- Whether the model's own `grs` field equalled the item sum is not reported.
- Section 3.1 says the model "first receives only the video's duration", while Appendix A says the prompt is "sent after the video". The actual message order needs clarifying.

**Fix.** Add a short "Auxiliary signals" methods subsection, a supplementary table stating the set and n for every reported number, and a full API configuration statement.

---

## 4. MINOR issues

1. **Abstract.** It runs about 350 words; IJCARS and MICCAI expect ≤ 250. "Without training" and "no training and no examples" should acknowledge that 10 labelled development videos were used for protocol selection. "Pre-registered before scoring… 80 further videos" is inaccurate (the extension was a deviation). The H3 sentence needs the fragility caveat. The Conclusions first assert "measuring technique" and then say "both claims now need testing"; pick one framing.
2. **Respect for tissue** (Section 6.5, Discussion). The explanation that "an overhead camera cannot show the force applied" applies equally to the expert raters, who scored the same overhead videos. Their lower scores imply cues the model misses or a halo from overall skill. Rephrase, and remove "and the model said so" as support.
3. **Item-level halo.** Item r values of 0.80–0.89 across all items suggest a single factor. Report the model's and experts' inter-item correlation matrices and item partial correlations (each item controlling for the sum of the others) to show whether the model discriminates between items. Use all 126 videos rather than 46 for items.
4. **Within-timepoint agreement.** Most of the overall r comes from PRE/POST separation, which makes the score distribution bimodal. Report r and ρ within PRE and within POST for the model, the shortcut and V-JEPA (existing outputs).
5. **Confusion matrices.** The reported per-class F1 values imply that the uncalibrated model classified all 21 proficient videos correctly, put 9/14 novices and 0 proficient into intermediate, and moved 4/11 intermediates up to proficient. After calibration it gets 9/14 novices, 9/11 intermediates and 15/21 proficient (6 proficient drop to intermediate). Calibration therefore trades novice errors for proficient errors at unchanged accuracy (33/46). Show both confusion matrices; this explains the identical 0.717 accuracies.
6. **Post-hoc thresholds** in Section 6.1 ("all 16 below 17", "all 6 at 30 or more"). Replace them with the regression slope of model on expert (≈ 1/1.19 ≈ 0.84) and its CI.
7. **H2 regression to the mean / ceiling.** Add a sensitivity analysis controlling for PRE suture count or PRE expert score. Students with low PRE scores have more room to improve, under both the model and the experts.
8. **Test–retest** used only 10 videos and total GRS. What matters for H1 is the run-to-run reliability of the residual. A second full test-split run (~US$40) would give residual test–retest, and averaging two runs might raise H1.
9. **"Every run followed the same strategy… (99% of runs)"** contradicts itself. "Complete record of what the model looked at" should be "complete record of the frames delivered to the model". The provider's tool internals are not observable.
10. **Figure 3a title** ("denser reads around knot tying") is only clearly true near 250 s in the example. Use a neutral title or a more representative video. **Figure 3b** has a truncated y-axis starting at 1.6; acceptable for a dot plot, but say so or start at 0.
11. **Figure 2b.** In the within-count condition the "Shortcut" open marker is really "timepoint only". Label it as such.
12. **Figure 1b** lacks a PRE/POST legend. PRE/POST colour encoding differs across figures (pink/red in Fig. 1a, grey in 1b, grey/blue in 2a); unify it.
13. **Table 2.** The model's Pearson r is in bold although the shortcut's is higher (0.937). Either bold the column maximum or define bold as "best among video models". The calibrated row duplicates rank metrics that cannot change; use "=" or drop them. The table is unreadable at `\scriptsize`; split it into "agreement" and "beyond-shortcut" tables or move the F1-per-class column to the supplement.
14. **Float placement.** Table 4 appears after the Discussion starts (p. 9) and Figure 3 appears inside the reference list (p. 10). Use `[!t]`/`\FloatBarrier` per section. Table 1's "Use" column is cramped (three underfull-hbox warnings); widen it or shorten the text.
15. **Terminology.** "Experts" means raters, but the Discussion's "conservative toward experts" means high-scoring students. Use "high scorers". "Trainees" and "students" are used interchangeably; choose one. "Other manipulation" (text) vs "other motion" (Fig. 3b). "Frozen V-JEPA, trained on this dataset" should say only the ridge head was trained.
16. **Duration.** Videos are "about five minutes" and suture count depends on duration. Confirm all durations are equal, or add duration as a covariate.
17. **Resolution change.** Videos were downsampled to 960×540 at 15 fps while experts rated the originals. State this as a possible handicap, or test a higher resolution on a few videos.
18. **Gate A** is jargon. Explain it in one clause, and state that the V-JEPA baseline and its hyperparameters were fixed before the test split was scored.
19. **Introduction.** The three questions are not mapped to H1–H3. Q3 combines rater reliability with memorisation, which are unrelated. There is no related-work paragraph (video-based OSATS prediction, kinematics-based skill assessment, VLM evaluations in surgery, LLM-as-rater reliability, shortcut learning).
20. **References.** Seven references are far too few for a journal (expect 25–40). The `vlmsurg` entry has "[Authors]". Claims such as "two decades of work", "standard frozen-features baseline" and inter-rater variability need citations. Cite the ICC and non-inferiority methodology (Shrout & Fleiss; McGraw & Wong; Koo & Li; CONSORT NI extension) and partial Spearman. Give the dataset's Zenodo DOI.
21. **Placeholders** in red: ethics registration/committee, repository URL, AI-tools statement, vlmsurg authors. All must be completed.
22. **Development set.** Table 1 says development videos "are excluded from every reported result", but Table 4 (mirror/colour) and Section 5/Appendix B report development results. Say "excluded from all test and extension analyses". Also explain that development videos were deliberately chosen for large shortcut errors and that selection was made on MAE. This is a legitimate design choice but should be framed as protocol selection toward H1.
23. **"No prompt wording changed after any result"** sits awkwardly next to choosing between the with- and without-counts-block prompts based on development MAE. Say "no new wording was written after any result; we selected between two pre-written variants".
24. **Ethics.** State the API data-retention/training-use setting, whether the original consent and the CC BY-NC-ND licence permit processing by a commercial third party, and whether a local exemption determination was sought.
25. **Style.** Three sentences use a setup-then-colon reveal that reads as rhetorical: l.45 ("two facts that need no video analysis: how many sutures…"), l.49 ("Its main weakness was calibration: it compressed…"), l.231 ("The decisive one is the masked identifier: every video shows…"). Rewrite them as plain statements.
26. **Methods section length.** The didactic definitions of Pearson, Spearman, MAE, accuracy and F1 (Section 4, first two paragraphs) are unnecessary for this audience. Move them to the supplement and keep the partial, within-stratum, H2 and ICC definitions.
27. **Study flow.** Add a CONSORT-style flow diagram (videos and runs per stage, with replaced draws) in place of the prose in Section 5.

---

## 5. Internal-consistency errors found

1. **Shortcut partial correlation.** "The shortcut scores zero by construction" (l.125); "zero, by construction, for the shortcut" (Abstract, l.49); "the shortcut zero" (Discussion, l.264). Table 2 gives the shortcut's Partial S+T as **0.06**.
2. **Sign of frozen V-JEPA's beyond-shortcut signal.** Abstract: "against −0.09 for frozen V-JEPA video features". Discussion: "a frozen video model trained on the dataset positive but weaker". The paper presents different analyses as if they were the same quantity.
3. **"The shortcut beats every model on correlation and classification"** (Discussion, l.264). Table 2 has PRA-item macro-F1 0.829 > shortcut 0.812, accuracy tied at 0.848, and the model's Spearman 0.922 > shortcut 0.918.
4. **TSN, I3D macro-F1.** Table 2 lists 0.692, but the mean of its per-class F1s (0.86 / 0.40 / 0.75) is **0.670**. Every other row matches its per-class mean to within rounding. Check against the source.
5. **Equivalence logic for r.** "level with the best published model, PRA (r = 0.908), which lies inside its confidence interval" vs "The two-variable shortcut correlated more strongly still". The shortcut's 0.937 is also inside [0.884, 0.943].
6. **H3 interval vs margin.** "the two-sided interval touches the margin". The reported 95% interval is [−0.052, 0.025], whose lower bound lies **beyond** −0.05.
7. **Comparators on the extension.** Section 6.3: "On the 23 test students alone, where every comparator could be computed". Figure 2 caption: "Frozen V-JEPA values are cross-validated predictions" for all 126 videos.
8. **Scope of the pre-registration.** Abstract: "pre-registered before scoring the 46-video official test split and 80 further videos". Section 5 / Appendix B: the 80-video extension "replaced the pre-registered plan to score all 268 remaining videos". Limitations: "enough for the pre-registered tests".
9. **Deviation rationale.** "Extension reduced from all 268 remaining videos to 40 students (80 videos) on power grounds". A smaller sample cannot be justified by power.
10. **Duplicate value 4.42.** Section 5 / Appendix B: development MAE "without counts block: 4.42" (10 videos). Table 4: mirror/colour "MAE 5.33 vs 4.42" (6 development videos). The same value appears for two different quantities on different video sets. Verify which arm and which videos the mirror comparator uses.
11. **Development exclusion.** Table 1 caption: development videos "are excluded from every reported result". Table 4 reports the mirror/colour probe on 6 development videos.
12. **Uses of train/validation videos.** Section 2.2: "'training' videos served only to fit a post-hoc calibration and to enlarge the within-student analysis". They are also used for development, pooled H1 (126), H3, and the within-stratum analyses.
13. **Run strategy.** "Every run followed the same strategy … and a close read of the final seconds … (99% of runs)".
14. **Message order.** Section 3.1: "The model first receives only the video's duration". Appendix A: "The full prompt, sent after the video".
15. **ICC scope.** Abstract: "agreed with each expert about as well as the experts agreed with each other". Results report only the **mean** ICC over the three model–expert pairs.
16. **Phase labels.** Text: "knot tying, other manipulation or idle". Figure 3b: "Knot tying / Other motion / Idle".
17. **Possible coincidence to verify.** The shortcut's test-split Partial S (Table 2) is 0.54, and the within-count "timepoint only" pooled ρ on 126 videos (Fig. 2b, text l.191) is also 0.54. These are different analyses on different sets. A coincidence is plausible, but confirm it is not a copied value.

Checked and consistent: test class counts (14/11/21 = 46); macro-F1 equals the mean of per-class F1 for all rows except TSN-I3D; the model's uncalibrated F1s (0.53/0.52/0.91) and accuracy reproduce exactly from "9 of 14 novices → intermediate" plus Figure 1a; the calibrated F1s are reproduced by a consistent confusion matrix; the calibration line in Fig. 1a matches expert = 1.19·model − 6.05; item MAE mean 0.524 (0.457 without respect); max |bias| 0.33 for seven items; Holm thresholds (0.025, 0.05); 0.729 − 0.741 = −0.012; 2.56 − 1.92 = 0.64; Fig. 3a shows 21 read calls; Fisher-approximate CIs for H1 (126), H2 (63) and the test-split H1 agree with the bootstrap intervals; costs are roughly consistent with call counts.

---

## 6. Missing experiments and analyses (ranked by importance × feasibility)

**With existing outputs (no new model calls):**
1. H1 on the extension alone; H2 on the 40 extension students alone (M2, M3).
2. Flexible/saturated count×timepoint residualisation; added throughput and kinematic controls (sutures started, knots, path length, idle fraction, speed); trial arm as covariate (M1, M4).
3. Matched human reference (leave-one-rater-out target), per-rater values, noise ceiling (M8).
4. Every comparator on every set (V-JEPA H1 on 126, H2 on 63), with CIs of differences; shortcut and V-JEPA ICC with each expert; a model-count shortcut (M6, M7).
5. Permutation tests and BCa/Fisher intervals; leave-one-student-out influence; residual scatter figure (M2, M9).
6. Text search of outputs for ID/timepoint mentions; PRE vs POST AUC within count strata (M4).
7. Timestamp faithfulness and count/event accuracy against tracks; confidence vs error (M11).
8. Within-timepoint correlations; item halo analysis; confusion matrices; GRS bias (minor 3–5).
9. V-JEPA ridge trained on the shortcut residual (CPU or GPU, minutes) (M6).

**Cheap new model runs (≈ US$10–40 each):**
10. Full test-split rerun with the ID masked, ideally as the primary run (M4, M5).
11. A second full unmasked test-split run (residual test–retest, run averaging) (minor 8).
12. Ablations: uniform sampling without the read tool; final frame(s) only; no counts block; text-only metadata prompt (M10).
13. Forced-guess label-recall probe, text only (M5).

**Larger but still feasible:**
14. Score the remaining ~178 train/validation videos as pre-registered (~US$150). Restores the plan, adds power, and enables the trial-arm comparison (M3).
15. Fine-tuned V-JEPA on the author's GPU, or PRA per-video predictions from its authors, to compute a trained model's beyond-shortcut score (M6).
16. A second VLM with the same prompt (M10).
17. Blinded surgeon/educator evaluation of observations and coaching on 15–20 videos; masking cited moments as a causal faithfulness test (M11).

---

## 7. The five changes that would most improve the paper

1. **Make the primary claim robust and honest in size.** Report the extension-only replication. Use a saturated or flexible count×timepoint residualisation (so the shortcut is exactly zero) plus throughput/kinematic and trial-arm controls. Use a matched leave-one-rater-out human reference with a noise ceiling. Rewrite the title, abstract and conclusions around the replicated effect (likely about 0.3–0.4) and the wording "variation not explained by count and timepoint" in place of "measures technique". All of this needs only existing outputs.
2. **Close the leakage and memorisation gap.** Rerun the full test split with the ID masked (and once more unmasked). State the ID format. Search outputs for ID or timepoint mentions. Fix the backwards mirror/colour argument and use a forced-guess recall probe. About US$80.
3. **Restore credibility of the pre-registration.** Publish the timestamped pre-registration and deviations log. Score the remaining videos as originally planned (about US$150) or, at minimum, analyse the extension separately. Add a confirmatory-vs-exploratory hypothesis table, and correct the power and deviation rationale.
4. **Fair and stronger comparisons.** Report every comparator on every set. Add a residual-trained V-JEPA and a fine-tuned trained model (or PRA predictions). Add the shortcut's ICC as the H3 reference. Replace "matching PRA" with an uncertainty-aware statement. Add ablations that test whether active reading and the final-frame read drive the result.
5. **Fix inconsistencies and tighten presentation.** Correct the 17 consistency items above. Cut the abstract to ≤ 250 words and move basic metric definitions to the supplement. Add a flow diagram, a residual scatter for H1 and an H2 figure, a related-work paragraph and adequate references. Fill all placeholders, fix float placement, and either validate the explanations with the cheap faithfulness checks or drop "explaining its ratings" from the claimed value.
