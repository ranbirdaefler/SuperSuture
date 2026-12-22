# Addendum H: the AIxSuture authors' TSN baselines (I3D and Video Swin-T) on the official test split (specified before training)
Written 2026-12-21, before any I3D or Video Swin-T model was trained or produced a prediction for any video. Outside the original analysis plan. Extends Addendum F, which stays in force; this addendum adds I3D, replaces F's "only if run" condition for Video Swin-T, and fixes the details below.

Disclosure. Before this addendum, GPT-6.3's test-split accuracy, macro-F1 and Pearson r with the GRS were read from the interim results/sota_arm.json (0.717, 0.653, 0.913) to compare with the published table of Cheng et al. (arXiv:2611.15125, Table II). No I3D or Video Swin-T prediction exists for any video.

Source. Hoffmann et al., Int J Comput Assist Radiol Surg 19:1045-1052 (2024), doi:10.1007/s11548-024-03093-3, Table 2; code gitlab.com/nct_tso_public/aixsuture at commit 521a6db5ac737a85213a626ba9a0d72d6db93038. Published test results (mean +/- SD over three runs): I3D, 64-frame snippets, 12 segments: accuracy 0.746 +/- 0.063, macro-F1 0.692 +/- 0.029; Video Swin-T, 64-frame snippets, 12 segments: accuracy 0.732 +/- 0.033, macro-F1 0.716 +/- 0.043.

Split. The repository's train.py draws a student-level 70/15/15 split with seed 42. Run on the AIxSuture label file (torch 2.7), it gives exactly the official split: all 220 training, 48 validation and 46 test videos match (checked 2026-12-21). The repository's split is therefore used as is.

Recipe. The paper where it states a value, the repository's defaults where it does not:
- Frames extracted at 5 fps (paper; the README's example uses 1 fps) and resized to 270 x 480 with the repository's preprocessing.py, one process per video.
- TSN with average consensus, 12 segments of 64-frame snippets, both backbones pretrained on Kinetics-400: I3D from pytorch-i3d's rgb_imagenet.pt (the file the README names), with Mixed_5b, Mixed_5c and the logits layer trained; Video Swin-T from torchvision's swin3d_t KINETICS400_V1, with the last stage and the head trained.
- 400 epochs (paper; the repository's default is 1,200), batch size 2, Adam, learning rate 1e-5, dropout 0.7, evaluation every 10 epochs, the checkpoint with the best validation macro-F1, tested with train.py's own test pass (24 evenly spaced snippets, logits averaged, softmax).
- Three runs per backbone, unseeded as in the repository. Every run is reported; none is selected.

Changes to the repository's code, made by a wrapper (run_tsn.py) that leaves train.py unchanged:
1. train.py runs a validation pass after every epoch but reads it only on evaluation epochs. The discarded passes are skipped. This does not change the trained weights or the checkpoint chosen. It changes how much of the random number stream is consumed, which, like any rerun of this unseeded code, changes which frames are sampled.
2. On the test pass, each video's softmax probabilities are saved beside the predicted class that train.py logs.
Data loading (number of worker processes, preloading frames into memory) may be changed only for speed, and is recorded. The environment differs from the authors' (Python 3.12, PyTorch 2.7 instead of Python 3.8 and CUDA 11.8) and is recorded with pip freeze.

Outcomes.
- Reproduction check, stated before training: for each backbone, accuracy and macro-F1 on the 46 test videos per run, then mean +/- SD over the three runs. The reproduction is called consistent with the published result if the mean macro-F1 lies within two published standard deviations of the published mean (I3D 0.634 to 0.750; Video Swin-T 0.630 to 0.802). Class-wise F1 is reported as well. If a backbone falls outside, that is reported and its rows stay in the paper with that note.
- Continuous score for the rank statistics: the expected class index (0 x p_novice + 1 x p_intermediate + 2 x p_proficient), averaged over the three runs. That average is the primary predictor (never the best run); each run is also reported. Three classes carry less information than a GRS, which the paper states beside these rows.
- Everything else as in Addendum F: beyond-count correlation (main), count-only partial Spearman, Spearman and Pearson with the GRS, accuracy and macro-F1 with the thresholds of Table 1, paired student-level bootstrap with GPT-6.3 (seed 20261219, 10,000 resamples). MAE does not apply.
- Added for every model: class-wise F1 (novice, intermediate, proficient), so that the paper can report the columns of Cheng et al.'s Table II; item MAE for models that score the eight items.
- Added for every model, including Surg-Pico and X-AQA: improvement within students on the 23 test students, the paper's within-student statistic (paper_numbers.series() 'h2': partial Spearman of each student's before-to-after change in the prediction against the change in the raters' GRS, controlling for the change in stitch count), with GPT-6.3 minus each model on the same resamples. Trained models cannot be scored on the replication students, so this rests on 23 students and is reported with its interval only. Added on 2026-12-21 at Florian's request, before this statistic was computed for any trained model (X-AQA's predictions had been scored for Addendum F's outcomes only; Surg-Pico had produced none).

Not done. No change to model, frozen layers, sampling, loss, optimiser, epochs, checkpoint rule or test procedure; no test-set tuning; no run chosen after seeing test results.
