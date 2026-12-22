"""Run Surg-Pico's unchanged train.py and save its official-split test predictions
at the epoch that its own protocol selects (lowest validation expected cost).

    python save_test_predictions.py <the same arguments as train.py>

train.py is imported, not edited. The only addition is a wrapper around its
`predict` function that keeps each returned array in memory; the wrapper returns
the array unchanged, so training and evaluation are exactly those of train.py.
After train.main() finishes, the test predictions of the selected epoch are saved
as <tag>_test_predictions.npz and .csv beside train.py's own results JSON, after
checking that train.py's metrics() on them reproduces the logged test metrics.
"""
import csv
import json
import os
import sys

REPO = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "repo")


def main():
    sys.path.insert(0, REPO)
    import numpy as np
    import train  # the repository's file, unchanged

    calls = []
    original = train.predict

    def predict(enc, pico, dl, a):
        P = original(enc, pico, dl, a)
        calls.append(([v["name"] for v in dl.dataset.videos], P))
        return P

    train.predict = predict
    sys.argv = [os.path.join(REPO, "train.py")] + sys.argv[1:]
    a = train.get_args()
    assert a.dataset == "aixsuture" and a.protocol == "official", "official split only"
    train.main()

    # The labelled videos and the split, rebuilt exactly as train.main() builds them.
    K = a.level_cap
    videos, names = train.read_aixsuture(a.labels, K)
    videos = [v for v in videos if os.path.exists(os.path.join(a.clips, v["name"] + ".npy"))]
    train.attach_labels(videos, K, a.candidates)
    (_, _, va, te), = train.folds(videos, a.protocol, a.seed)
    val_v, test_v = [videos[i] for i in va], [videos[i] for i in te]
    vn, tn = [v["name"] for v in val_v], [v["name"] for v in test_v]
    val_P = [P for n, P in calls if n == vn]
    test_P = [P for n, P in calls if n == tn]
    assert len(val_P) == len(test_P) == a.epochs, (len(val_P), len(test_P))
    ec = [train.metrics(P, val_v, names, False)["ec"] for P in val_P]
    chosen = int(np.argmin(ec))          # first minimum, as min() in train.run_fold
    P = test_P[chosen]

    tag = f"{a.dataset}_{a.protocol}_{a.candidates}_{a.readout}_{a.pll}_seed{a.seed}"
    logged = json.load(open(os.path.join(a.out, tag + ".json")))["folds"]["official"]
    again = train.metrics(P, test_v, names, False)
    assert all(np.isclose(logged[k], again[k], rtol=0, atol=1e-12, equal_nan=True)
               for k in logged), (logged, again)

    expected = (P * np.arange(K)).sum(-1) + 1          # expected level, 1..K
    argmax = P.argmax(-1) + 1
    np.savez(os.path.join(a.out, tag + "_test_predictions.npz"), videos=np.array(tn),
             criteria=np.array(names), P=P, expected_level=expected, argmax_level=argmax,
             chosen_epoch=chosen)
    with open(os.path.join(a.out, tag + "_test_predictions.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["video", "criterion", "expected_level", "argmax_level"]
                   + [f"p_level{k + 1}" for k in range(K)])
        for i, v in enumerate(tn):
            for e, c in enumerate(names):
                w.writerow([v, c, f"{expected[i, e]:.6f}", int(argmax[i, e])]
                           + [f"{x:.6f}" for x in P[i, e]])
    print(f"saved test predictions of epoch {chosen} (of {a.epochs}); "
          f"train.py's metrics reproduced: " + json.dumps(again), flush=True)


if __name__ == "__main__":
    main()
