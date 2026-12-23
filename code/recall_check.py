"""Recall check (exploratory): could GPT-6.3 have remembered AIxSuture's ratings?

    python code/recall_check.py /path/to/OSATS.xlsx

Put this file in code/ beside paper_numbers.py. It needs no API key and no video.

1. Near matches. An exactly reproduced rating would put the model's total on the raters' mean. We count
   totals within half a point of it and compare the count with what the model's ordinary
   scoring error predicts (a linear regression on the raters' mean plus normal error, on the
   half-point grid from 8 to 40). The same is done for each single rater's total.
2. Limit. The largest share of recalled ratings that would still give so few near matches
   with a probability of at least 5%.
3. Worst case. The beyond-count correlation without the videos whose total lies within one
   point of the raters' mean, which are the only ones whose mean rating could have been reproduced exactly.
4. Copied rows. Raters score every item in whole numbers. We count runs with eight
   whole-number item scores, and runs equal to one rater's eight scores.

Writes results/recall_check.json.
"""
import json, sys
import numpy as np
from scipy.stats import norm, rankdata
from threadpoolctl import threadpool_limits
from paper_numbers import B, RESULTS, SEED, ITEMS, prepare, scores

GRID = np.arange(8, 40.01, .5)
SHARES = np.arange(0, 1, .001)


def hit(targets, tol):
    """Grid scores within tol of any target."""
    return (np.abs(GRID[:, None] - np.atleast_1d(targets)[None]) <= tol + 1e-9).any(1)


def at_most(k, p):
    """P(at most k successes) for independent trials with probabilities p."""
    d = np.ones(1)
    for q in p:
        d = np.convolve(d, [1 - q, q])
    return d[:k + 1].sum()


def near(d, targets, tol):
    x, y = d.grs.to_numpy(float), d.gpt.to_numpy(float)
    slope, icpt = np.polyfit(x, y, 1)
    sd = np.sqrt(((y - icpt - slope * x) ** 2).sum() / (len(x) - 2))
    q, seen = [], 0
    for xi, yi, t in zip(x, y, targets):
        w = norm.pdf(GRID, icpt + slope * xi, sd)
        h = hit(t, tol)
        q.append(w[h].sum() / w.sum())
        seen += int(h[np.isclose(GRID, yi)][0])
    q = np.array(q)
    ok = [p for p in SHARES if at_most(seen, p + (1 - p) * q) >= .05]
    return dict(within=tol, observed=seen, expected=float(q.sum()),
                largest_share_recalled=float(max(ok)) if ok else 0.,
                expected_if_10pct_recalled=float((.1 + .9 * q).sum()),
                expected_if_20pct_recalled=float((.2 + .8 * q).sum()))


def partial(v, pooled):
    """Beyond-count correlation, the main metric. Columns: model, raters, stitches, status, set."""
    X = np.column_stack([np.ones(len(v)), rankdata(v[:, 2]), v[:, 3]] + ([v[:, 4]] if pooled else []))
    r = np.column_stack([rankdata(v[:, 0]), rankdata(v[:, 1])])
    e = r - X @ np.linalg.pinv(X) @ r
    return np.corrcoef(e.T)[0, 1]


def worst_case(d, pooled):
    table = lambda s: s[['gpt', 'grs', 'sutures', 'time', 'ext']].to_numpy(float)
    keep = d[(d.gpt - d.grs).abs() > 1]
    v = table(keep)
    # Students are resampled within each video set, with the videos they have left.
    sets = [[np.flatnonzero((keep.student == s).to_numpy()) for s in c.student.unique()] for _, c in keep.groupby('ext')]
    rng = np.random.default_rng(SEED)
    draws = [partial(v[np.concatenate([c[i] for c in sets for i in rng.integers(0, len(c), len(c))])], pooled)
             for _ in range(B)]
    lo, hi = np.nanpercentile(draws, [2.5, 97.5])
    return dict(all_videos=float(partial(table(d), pooled)), left=len(keep), dropped=len(d) - len(keep),
                without_near_videos=float(partial(v, pooled)), ci_low=float(lo), ci_high=float(hi))


def main():
    d, js, _ = prepare(sys.argv[1], None)
    sets = {'test': (d.iloc[:46], False), 'replication': (d.iloc[46:], False), 'all': (d, True)}
    out = {'note': 'Exploratory, written after the main results. See code/recall_check.py.'}
    for name, (s, pooled) in sets.items():
        raters = s[['rA', 'rB', 'rC']].to_numpy(float)
        out[name] = dict(videos=len(s),
                         mean=[near(s, s.grs.to_numpy(float), t) for t in (.25, .5)],
                         any_single_rater=near(s, raters, 0.),
                         worst_case=worst_case(s, pooled))
    items = {k: scores(j) for k, j in js.items()}
    whole = {k: v for k, v in items.items() if np.allclose(v, np.round(v))}
    human = {v: np.array([[d.loc[v, f'{i}_{r}'] for i in ITEMS] for r in 'ABC'], float) for v in d.index}
    assert all(np.allclose(h, np.round(h)) for h in human.values()), 'a rater gave a fractional item score'
    out['copied_rows'] = dict(runs=len(items), all_whole_numbers=len(whole),
                              equal_to_one_rater=int(sum((human[v] == x).all(1).any() for (_, v), x in items.items())))
    (RESULTS / 'recall_check.json').write_text(json.dumps(out, indent=1))
    for name in sets:
        m, w = out[name]['mean'][1], out[name]['worst_case']
        print(f"{name}: {m['observed']} of {out[name]['videos']} totals within half a point of the raters' mean, "
              f"{m['expected']:.1f} expected; at most {100 * m['largest_share_recalled']:.0f}% recalled. "
              f"Beyond count {w['all_videos']:.2f}; without the {w['dropped']} closest videos "
              f"{w['without_near_videos']:.2f} [{w['ci_low']:.2f}, {w['ci_high']:.2f}].")
    print('runs with eight whole-number item scores: {all_whole_numbers} of {runs}; '
          'equal to one rater: {equal_to_one_rater}'.format(**out['copied_rows']))


if __name__ == '__main__':
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        main()
