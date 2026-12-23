"""A closer look at the totals that land on the raters' mean (22 December 2026, after the leakage tests had been run).

    python code/near_matches.py /path/to/OSATS.xlsx

Test 4 of gemini_leakage.py asks whether more totals lie within half a point of the raters' mean than a model's ordinary error
predicts. Its error model is a linear regression with a constant spread. For Gemini 4 Carbon the test came close to its limit
(p = 0.0104, limit 0.01), so this script repeats it with error models that fit better, for both models: a line or a curve
(second degree) in the raters' mean, each with a constant spread or one that changes with the level.
Also: how many of these totals lie on the half point nearest to the raters' mean, where an exactly reproduced rating would land, and
the beyond-count correlation without the videos whose total lies within one point of it.
Added on 23 December 2026, exploratory: whether a curve fits better than a line (Akaike's criterion with constant spread, lower
is better), and the four leakage tests that gave a p value combined with Fisher's method. It assumes independent tests, and these
share replies, scores and ratings, so the combined values are nominal. Run gemini_leakage.py first.
Writes results/near_matches.json.
"""
import json, sys
from pathlib import Path
import numpy as np
from scipy.stats import chi2, norm
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
import recall_check as R
from gemini_replies import replies
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def expected(x, y, degree, changing):
    mean = np.polyval(np.polyfit(x, y, degree), x); r = y - mean
    if changing:                      # average absolute error as a line in the raters' mean, turned into a standard deviation
        sd = np.maximum(np.polyval(np.polyfit(x, np.abs(r), 1), x), .3) * np.sqrt(np.pi / 2)
    else:
        sd = np.full(len(x), np.sqrt((r ** 2).sum() / (len(x) - degree - 1)))
    w = norm.pdf(R.GRID[None], mean[:, None], sd[:, None])
    q = np.array([w[i][R.hit(x[i], .5)].sum() / w[i].sum() for i in range(len(x))])
    seen = int((np.abs(y - x) <= .5 + 1e-9).sum())
    out = dict(expected=float(q.sum()), p=float(1 - R.at_most(seen - 1, q)))
    if not changing:                  # degree + 1 coefficients and one variance, fitted by maximum likelihood
        out['aic'] = float(len(x) * (np.log(2 * np.pi * (r ** 2).mean()) + 1) + 2 * (degree + 2))
    return out


def together(tests, near):
    """Fisher's method for tests 1, 2, 4 and 5. Test 3 gave no p value, because neither model claimed to remember anything."""
    p = [tests[k] for k in tests if k[0] in '125'] + [near]
    assert len(p) == 4 and None not in p
    return float(chi2.sf(-2 * np.log(p).sum(), 2 * len(p)))


def main():
    d, _, _ = P.prepare(sys.argv[1], None)
    got = replies(ROOT / 'outputs_gemini')
    totals = {'gpt-6.3-astra': d.gpt.to_numpy(float), 'gemini-4-carbon': np.array([P.scores(got['V', v]).sum() for v in d.index])}
    x = d.grs.to_numpy(float); out = {'note': __doc__.strip().splitlines()[0]}
    nearest = np.abs(R.GRID[None] - x[:, None]).min(1)
    leak = json.loads((ROOT / 'results' / 'gemini_leakage.json').read_text(encoding='utf-8'))
    for name, y in totals.items():
        off = np.abs(y - x); near = off <= .5 + 1e-9
        out[name] = dict(videos=len(x), within_half_a_point=int(near.sum()), of_these_rated_below_16=int((near & (x < 16)).sum()),
                         on_the_nearest_half_point=int((near & (off <= nearest + 1e-9)).sum()),
                         expected_on_the_nearest_half_point_if_even=float(sum(1 / (np.abs(R.GRID - xi) <= .5 + 1e-9).sum() for xi in x[near])),
                         mean_error_below_16=float((y - x)[x < 16].mean()), mean_error_from_30=float((y - x)[x >= 30].mean()),
                         line_constant=expected(x, y, 1, False), line_changing=expected(x, y, 1, True),
                         curve_constant=expected(x, y, 2, False), curve_changing=expected(x, y, 2, True),
                         without_videos_within_one_point=R.worst_case(d.assign(gpt=y), True))
        models = ('line_constant', 'line_changing', 'curve_constant', 'curve_changing')
        out[name]['tests_together'] = {k: together(leak[name]['tests'], out[name][k]['p']) for k in models}
        assert abs(out[name]['line_constant']['p'] - leak[name]['tests']["4 totals on the raters' mean"]) < 1e-9, 'run gemini_leakage.py again'
    (ROOT / 'results' / 'near_matches.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        main()
