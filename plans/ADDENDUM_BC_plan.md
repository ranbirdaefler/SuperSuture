# Addendum B: does the model's cited evidence drive its score? (specified before any data)
Written 2026-12-19 before building clips or running the model. Exploratory, outside the original pre-registration.

Design. 20 videos from the 126 already scored (one per student, 10 PRE / 10 POST, seed 20261219), eligible if expert GRS 14-30, duration >= 250 s, and the main run gave >= 3 negative and >= 3 positive observation windows. From each video three edited versions are cut, each removing the same total duration R = min(20% of duration, available negative time, available positive time), never touching the first 3 s or the last 10 s (the finished closure stays visible):
- NEG: windows the model itself cited as negative evidence (minus any overlap with positive windows), taken in random order until R is reached.
- POS: the same for windows cited as positive evidence.
- RAND: windows with the same count and lengths as NEG, placed at random outside the NEG and POS windows.
Each version is re-encoded identically, blinded and scored once with the frozen prompt, high effort, video tool (60 runs).
Hypotheses (one-sided, alpha 0.05): primary BH1: GRS(NEG) - GRS(POS) > 0. Secondary BH2: GRS(NEG) - GRS(RAND) > 0; BH3: GRS(POS) - GRS(RAND) < 0. Paired over videos; CIs by bootstrap over videos (10,000); Holm across BH2, BH3. Interpretation: if removing the moments the model blamed raises its score and removing the moments it praised lowers it, relative to removing random moments of equal length, its cited evidence is causally used, not post-hoc decoration. Run-to-run noise (mean |diff| 0.65 GRS points) is part of the residual.

# Addendum C: is self-directed viewing needed, and is the frontier model needed? (specified before any data)
Arms on the 46 official test videos, same frozen prompt except the paragraph describing the input:
- C-GPT: GPT-6.3 Astra, high effort, no video tool; 32 frames at equal intervals (640x360 JPEG), each labelled with its timestamp.
- C-OPEN: an open-weights vision-language model run locally (Qwen3-VL 8B via Ollama, temperature 0) on the same 32 frames and prompt.
Compared with the main run (video tool) on: Pearson r, MAE, macro-F1 and the H1 partial Spearman controlling for sutures and timepoint, with student-bootstrap CIs (10,000) for the paired differences. Expectation (not a hypothesis test): fixed sparse frames lose skill information beyond the stitch count; the open 8B model scores worse than GPT on the same frames. Invalid JSON is retried twice, then counted as missing and reported.
