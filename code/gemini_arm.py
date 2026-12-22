"""Addendum J: Gemini 4 Carbon against GPT-6.3 Astra on the same videos and prompt.

    python code/gemini_arm.py <OSATS.xlsx> --results outputs_gemini

Arm V  both models choose what to look at in the video: 126 videos (46 test, 80 replication), GPT-6.3's main run
Arm W  both models get the same 120 frames: 46 test videos, GPT-6.3's 120-frame run
Same rank, residual and metric code and the same 10,000 student resamples (seed 20261219) as paper_numbers.py.
If a reply is missing, that student is left out for every model and named in the output.
Writes results/gemini_arm.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from gemini_replies import replies
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
CHECK = {'V': 0.38426, 'W': 0.68848}          # released beyond-count values of GPT-6.3 for the two arms


def resamples(keep):
    """The released resamples. With missing students, the same scheme over those who remain."""
    if len(keep) == 63:
        return P.indices()
    g = P.rng(); a, b = keep[keep < 23], keep[keep >= 23]
    cols = [np.vstack([p, p[g.integers(0, len(p), (P.B, len(p)))]]) for p in (a, b) if len(p)]
    pairs = np.concatenate(cols, 1)
    return (pairs[:, :, None] * 2 + [0, 1]).reshape(P.B + 1, -1)


def measures(q, models, pooled, nt):
    y, s, t = q['grs'], q['sutures'], q['time']
    cov = (s, t, q['ext']) if pooled else (s, t)
    only = (s, q['ext']) if pooled else (s,)
    raters = [q['r' + c] for c in 'ABC']; pair = [(raters[i - 2] + raters[i - 1]) / 2 for i in range(3)]
    out = {'one_rater.matched': np.mean([P.partial(pair[i], raters[i], *cov) for i in range(3)], 0)}
    for k in models:
        x = q[k]
        out[k + '.partial'] = P.partial(y, x, *cov)
        out[k + '.count_only'] = P.partial(y, x, *only)
        if pooled:                            # the first nt columns are the test split, in every resample
            out[k + '.test_split'] = P.partial(y[:, :nt], x[:, :nt], s[:, :nt], t[:, :nt])
            out[k + '.replication'] = P.partial(y[:, nt:], x[:, nt:], s[:, nt:], t[:, nt:])
            for m, v in {**P.basic(y[:, :nt], x[:, :nt]), 'count_only': P.partial(y[:, :nt], x[:, :nt], s[:, :nt])}.items():
                out[f'{k}.test.{m}'] = v       # the columns of the paper's test-split table
        out[k + '.matched'] = np.mean([P.partial(p, x, *cov) for p in pair], 0)
        for m, v in P.basic(y, x).items():
            out[f'{k}.{m}'] = v
    a, b = models[:2]
    for m in [k.split('.', 1)[1] for k in out if k.startswith(a + '.')]:
        out[f'gpt_minus_gemini.{m}'] = out[f'{a}.{m}'] - out[f'{b}.{m}']
    out['agreement.r'] = P.corr(q[a], q[b])
    out['agreement.beyond_count'] = P.partial(q[a], q[b], *cov)
    return out


def summary(v):
    ok = v[1:][np.isfinite(v[1:])]; lo, hi = np.percentile(ok, [2.5, 97.5])
    return dict(value=float(v[0]), ci_low=float(lo), ci_high=float(hi), valid_draws=int(ok.size))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path); ap.add_argument('--results', type=Path, required=True)
    ap.add_argument('--out', type=Path, default=ROOT)
    a = ap.parse_args()
    found = replies(a.results)
    (a.out / 'results').mkdir(exist_ok=True, parents=True)
    out = {'description': 'Addendum J: Gemini 4 Carbon and GPT-6.3 Astra, 95% percentile intervals from the 10,000 student resamples of paper_numbers.py (seed 20261219)', 'model': 'gemini-4-carbon, thinking level high'}
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, _, _ = P.prepare(a.labels, None)
        for arm, n, ours in (('V', 126, 'gpt'), ('W', 46, 'W')):
            got = {v: j for (k, v), j in found.items() if k == arm}
            if not got:
                print(f'Arm {arm}: no replies yet'); continue
            vids = list(d.index[:n]); missing = [v for v in vids if v not in got]
            total = {v: float(P.scores(j).sum()) for v, j in got.items()}
            d['gemini'] = [total.get(v, np.nan) for v in d.index]
            keep = np.array([k for k in range(n // 2) if not {vids[2 * k], vids[2 * k + 1]} & set(missing)])
            full = np.arange(n // 2)
            data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
            models = [ours, 'gemini', 'status_count']
            ix = resamples(keep) if n == 126 else (P.indices()[:, :46] if len(keep) == 23 else resamples(keep))
            nt = 2 * int((keep < 23).sum())
            z = P.clusters(data, ix, lambda q: measures(q, models, n == 126, nt))
            check = P.clusters({**data, 'gemini': data[ours]}, (full[:, None] * 2 + [0, 1]).reshape(1, -1), lambda q: measures(q, models, n == 126, 46))
            assert abs(check[ours + '.partial'][0] - CHECK[arm]) < 5e-4, (arm, check[ours + '.partial'][0], 'does not reproduce the released GPT-6.3 value')
            r = {k.replace(ours + '.', 'gpt.', 1) if k.startswith(ours + '.') else k: summary(v) for k, v in z.items()}
            same = sum(len({float(j['osats'][k]['score']) for k in P.ITEMS}) == 1 for j in got.values())
            r.update(videos=n - len(missing), students=len(keep), missing_videos=missing, videos_with_one_score_for_all_items=same)
            g, x = r['gemini.partial'], r['gpt_minus_gemini.partial']
            r['reading'] = ['Gemini scores most videos uniformly' if same > len(got) / 2 else 'Gemini uses the items separately',
                            'the agreement beyond the count is not specific to GPT-6.3' if g['ci_low'] > 0 else 'cannot tell whether Gemini agrees beyond the count',
                            'the two models are not ranked' if x['ci_low'] <= 0 <= x['ci_high'] else ('GPT-6.3 is higher' if x['value'] > 0 else 'Gemini is higher')]
            out[arm] = r
            f = lambda k: f"{r[k]['value']:.2f} [{r[k]['ci_low']:.2f}, {r[k]['ci_high']:.2f}]"
            print(f"\nArm {arm}: {r['videos']} videos, {len(keep)} students, missing {missing or 'none'}")
            print(f"{'':34s}{'GPT-6.3':>22s}{'Gemini 4 Carbon':>22s}{'difference':>22s}")
            for m, lab in (('partial', 'beyond count and status'),) + ((('test_split', '   46 test videos'), ('replication', '   80 replication videos')) if n == 126 else ()) + (('count_only', 'beyond count only'), ('matched', 'against two raters'), ('rho', 'Spearman, total score'), ('r', 'Pearson, total score'),
                           ('mae', 'mean error'), ('bias', 'bias'), ('slope', 'slope'), ('accuracy', 'three-class accuracy'), ('macro_f1', 'macro-F1')) + tuple(
                           ('test.' + m, '   46 test videos: ' + m) for m in ('accuracy', 'macro_f1', 'r', 'rho', 'mae', 'count_only', 'f1_n', 'f1_i', 'f1_p') if n == 126):
                print(f"{lab:34s}{f('gpt.' + m):>22s}{f('gemini.' + m):>22s}{f('gpt_minus_gemini.' + m):>22s}")
            print(f"one rater against the other two   {f('one_rater.matched')}\nthe two models with each other    r {f('agreement.r')}, beyond the count {f('agreement.beyond_count')}")
            print('Reading: ' + '; '.join(r['reading']) + '.')
    (a.out / 'results' / 'gemini_arm.json').write_text(json.dumps(out, indent=1) + '\n', encoding='utf-8')


if __name__ == '__main__':
    main()
