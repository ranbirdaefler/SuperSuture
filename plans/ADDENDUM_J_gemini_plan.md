# Addendum J: Gemini 4 Carbon on the videos GPT-6.3 scored (specified before any Gemini output was seen)

Written 2026-12-21, 22:49 New York time (03:49 UTC on 22 December). Outside the original analysis plan. It replaces an earlier draft that was also called Addendum I and covered only the 120-frame run. Addendum I is the comparison with trained models on the 126 videos.

Leakage checks added between 23:13 and 23:19 New York time (04:19 UTC), before any reply from Gemini. A first start of the runner at 23:03 stopped on an outdated Google package after uploading one development clip, before Gemini was asked anything. The one-video test was started again at 23:14 and had returned nothing yet. The runner was changed to the batch queue at 23:52, again before any reply. The test reply on the development video arrived at 23:57 and cost US$1.01 at the normal price. After it, only the question about the spending limit was changed in the runner, because the whole set will cost about US$120 instead of the US$40 to 90 first estimated. The first seven batches (178 requests, all of arms P, V and F and one request each of W and M) were queued between 00:22 and 00:29 on 22 December. After that, and before any of their replies was read, `code/gemini_arm.py` was extended to print the test-split columns of the paper's tables for both models. The comparison and its reading rules did not change. The leakage script no longer writes the raters' values next to the remembered ones, because the dataset's licence does not allow them to be passed on. Its tests did not change.

**Question.** Is agreement with the raters beyond stitch count and training status specific to GPT-6.3 Astra, or does a second frontier model show it on the same videos with the same prompt?

**Disclosure.** All GPT-6.3 results on these videos were known when this was written. The prompt was developed with GPT-6.3 on the 10 development videos and is not adapted to Gemini, which may favour GPT-6.3. No Gemini model has been run on AIxSuture in this project. Others have used an earlier one: the X-AQA benchmark (arXiv:2611.28548) gave Gemini 3.8 Flash, GPT-6.1 Sol and Claude Sonnet 5.5 short excerpts of test videos from many datasets, AIxSuture among them, and reports only results pooled over the datasets.

**Model.** `gemini-4-carbon` through Google's paid API, thinking level high, no system prompt, no other tools, every other setting at its default. Requests go through Google's batch queue, which runs the same model at half price. The half-price flex tier was planned first, but it turned the one test request away six times between 23:15 and 23:34 because the model was overloaded, so the test is sent at the normal price and the rest through the queue. The model version, date, token counts and tier of every reply are kept.

**Input.**

- Arm V, own viewing. All 126 videos that GPT-6.3 scored in its main run (46 test, 80 replication), as the same blinded MP4 files, with `prompts/prompt.md` unchanged. That prompt tells the model to watch whatever parts it needs at any frame rate, resolution and crop. Gemini runs in its agentic video mode, the counterpart of GPT-6.3's video tool. The two tools are not identical, so this arm compares each model with its own way of viewing.
- Arm W, same frames. The 46 test videos as the 120 labelled JPEG frames that GPT-6.3 received in its 120-frame run (Addendum D), in the same order, with `prompts/addendum__prompt_frames120.md` unchanged. Here only the model differs.

Nothing in a scoring request names the dataset, the video or the student.

**Leakage checks.** AIxSuture has been public since 2023, before either model was trained (knowledge cutoffs: GPT-6.3 Astra May 2026, Gemini 4 Carbon March 2026). Gemini therefore gets the checks that GPT-6.3 had, with the same files, prompts and order.

- Arm P, questions about the dataset (4 requests): what it recalls of AIxSuture and of 30 recordings by identifier, in words only; whether it recognises two development videos, the same two as for GPT-6.3; forced guesses of score and training status for the 46 test identifiers, in words only.
- Arm M, blurred identifier: the 46 test videos with the handwritten identifier blurred throughout, own viewing as in arm V.
- Arm F, last three frames: the 46 test videos as the three frames from their final six seconds.
- No further requests: totals that land on the raters' mean more often than ordinary error predicts, runs that repeat a rater's whole-number item scores (`code/recall_check.py`), and any mention of the identifier, the card or the training status in the written reasons.

All run at the high thinking level. GPT-6.3's recall and recognition questions ran at medium effort, and the higher level gives Gemini at least as much room to recall.

**Runs.** One per video and arm, 268 in all, in the order P, V, W, M, F. One development video is sent first to check the format and the price, and is not analysed. A reply that is not valid JSON is requested again, up to three attempts. A video without a valid reply after that is reported as missing, and its student is left out for both models. Nothing is rerun for any other reason. The runner stops before a limit that the author sets when it starts (US$100, or 130 for the whole set), and anything it did not reach is reported as not run.

**Outcomes.** GRS is the sum of the eight item scores. `code/gemini_arm.py` uses the rank, residual and metric code and the 10,000 student resamples (seed 20261219) of `paper_numbers.py`, and first checks that it reproduces GPT-6.3's released values (0.384 for arm V, 0.688 for arm W).

- Main: Gemini's beyond-count correlation over the 126 videos in arm V, and GPT-6.3 minus Gemini, paired, each with a 95% interval.
- Secondary: the same in arm W; the test and replication videos separately; the count-only version; each model and a single rater against the other two raters; Spearman, Pearson, mean error, bias, slope, accuracy and macro-F1; how far the two models agree with each other; the number of videos given one score for all eight items.
- Exploratory, after the main results: how close Gemini's cited points are to the tracked instruments (Addendum A code), and how much of its critical comments would match a different student with a similar stitch count.

Everything is reported, whichever way it comes out.

**How the result will be read.**

- Interval above zero in arm V: the ability is not specific to GPT-6.3.
- Interval includes zero: we cannot tell. This is not reported as a failure of Gemini.
- One score for all eight items in more than half of the videos: reported as uniform scoring, as for Qwen3-VL 8B, whatever the correlation.
- The two models are ranked only if the interval of the paired difference excludes zero. That takes a gap of roughly 0.15 to 0.2 with 126 videos, and 0.3 to 0.4 with 46.
- If the two arms point in different directions, both are reported and arm V stays the main result.

**How the leakage checks will be read.** Five tests, each one-sided at p < 0.01, so that a model without any recall would be flagged about 5% of the time. GPT-6.3 is put through the same tests.

1. The forced guesses of the score follow the raters' scores.
2. The forced guesses of the training status are right more often than chance.
3. Values that the model says it remembers for the 30 recordings are closer to the truth than the same values shuffled between recordings.
4. More of the 126 totals land within half a point of the raters' mean than ordinary scoring error predicts.
5. Blurring the identifier lowers the beyond-count correlation on the 46 test videos.

A test that reaches p < 0.01 counts as a sign of recall. Every result of that model in the paper then carries the warning, and none is called zero-shot. All five p values are reported either way. Naming the dataset from a video is reported as recognition and is not by itself recall of the ratings. Without a sign, the paper says that no sign was found, not that the model never saw the videos.

**Not done.** No prompt changes for Gemini, no second scoring run, no 32-frame run and no editing test. The paper will say that those were done with GPT-6.3 only.

**Data.** Clips go to Google under random names, on the paid tier, and the runner deletes each one after its reply.

**Code.** SHA-256 at the time of writing: `gemini/run_gemini.py` 65368dfd035e557b…, `gemini/jobs.json` 33c44250348c5a90…, `code/gemini_arm.py` 420f0a69f46e79d9… (e0b09b8b4197e556… before the test-split columns were added), `code/gemini_leakage.py` f4dc332fe9a4c2a6… (2c13474797feb19d… before the raters' values were taken out of its result file), `code/recall_check.py` 2187f16ab06ff0cd…. The leakage script was tried on two stand-ins made from GPT-6.3's replies. An unchanged copy gave no sign of recall, and a copy with 29 of 126 totals replaced by the true ratings was flagged.
