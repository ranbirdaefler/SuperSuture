# How the trained models were run

These are the scripts as they ran on two rented servers (one Nvidia H100 each) on 21 and 22 December 2026. They need the videos of [AIxSuture](https://zenodo.org/records/7940583), which `setup.sh` downloads, and they contain the servers' folder names. No author's training code was changed. The wrappers only save predictions that the authors' code does not save, or hand it other lists of students.

| Model | Code | Wrapper | Runs | Time |
|---|---|---|---|---|
| Surg-Pico | [JK-rez/Surg-Pico](https://github.com/JK-rez/Surg-Pico), commit `1bbbcefb` | `surgpico_xaqa/save_test_predictions.py` | seeds 0, 1, 2 | about 3 hours each |
| X-AQA-9B | [Kelly510/X-AQA](https://github.com/Kelly510/X-AQA), commit `631ac986`, released weights | `surgpico_xaqa/xaqa_run.py` | all 460 windows of 32 s | 26 minutes |
| I3D, Video Swin-T | [nct_tso_public/aixsuture](https://gitlab.com/nct_tso_public/aixsuture), commit `521a6db5` | `tsn/run_tsn.py` | three each | about 6 and 11 hours each |
| I3D, Surg-Pico with the replication students held out | the same | `rounds/run_tsn_round.py`, `rounds/run_surgpico_round.py` | two each | about 6 to 8 hours each |

**Order.** `surgpico_xaqa/`: `setup.sh`, `autostart.sh`, `restart_xaqa.sh` (the first start of X-AQA failed because the vLLM server needed one more flag), `chain_seeds.sh`. `tsn/`: `setup.sh`, then `lane.sh`, which calls `run_one.sh`. `rounds/`: `check_rounds.py`, then `rounds_lane.sh`. On the servers the files in `rounds/` lay in one folder with `tsn/run_tsn.py`, `tsn/stubs/` and `plans/rounds_addendum_I.json`. Package versions are in the `environment*.txt` files.

**From the output to `predictions/`.**

* `surgpico_items.csv`: expected level (1 to 4) of each item at the epoch chosen on the validation videos. `surgpico.csv`: their sum. `surgpico_train_metrics.json`: what the authors' code printed for the test videos.
* `xaqa_items.csv`, `xaqa.csv`: item scores and total, averaged over the windows of a video. `xaqa_median.csv`: median of the windows' totals.
* `tsn/*_runs.csv`: class probabilities and expected class (0 novice, 1 intermediate, 2 proficient) of each run. `i3d.csv`, `swin.csv`: mean of the three runs.
* `rounds.csv`: the runs that held out the replication students. Surg-Pico's score is the sum of its items, I3D's is the expected class.

The raters' classes that the authors' code writes beside its predictions were removed.
