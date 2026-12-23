"""Checks made on 22 December 2026 while the manuscript was being written. None of them was planned beforehand.

    python code/matched_126.py <OSATS.xlsx> --gemini outputs_gemini

1  Every model on the 126 videos with the three-part term of Addendum I (test split, round 1, round 2), Gemini 4 Carbon
   included, with all paired differences from the same 10,000 student resamples (seed 20261219).
2  The baseline fitted on the 188 training and validation videos that are not in the replication set, instead of all 268.
   (Leaving out one student at a time cannot be used here. It makes a prediction depend negatively on the scores of the
   very student it is judged on, which pushes the beyond-count correlation below zero.)
3  The lowest and highest totals on the 46 test videos.
4  Replies of Gemini whose eight item scores are all whole numbers, in every condition with parsed replies.
5  How far two raters agree on who improved more, once the change in stitch count is removed (mean of the three pairs).
6  The rank correlation with the raters' total score in each set of videos, as an average over the three groups of videos
   (*.rho_within), and after standardising scores and ratings within these groups (*.rho_scaled). I3D and Surg-Pico were
   trained separately for each group.
Added on 23 December 2026:
7  BCC against the mean of two raters, averaged over the three choices (*.matched), for every model and for the rater who
   is left out (Figure 2c). The baseline, I3D and Surg-Pico were fitted to the mean of all three raters, GPT-6.3 and
   Gemini to no rating.
8  How many ranks the raters placed students A and B of Figure 1 above or below the rank predicted by Equation 1.
Reads predictions/ like sota_126.py. Writes results/matched_126.json. No rating of a single video is written.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
import sota_126 as S
from gemini_replies import replies
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['gpt', 'gemini', 'status_count', 'baseline_188', 'I3D', 'SP']      # gpt comes first, as sota_126.measures expects
PAIRS = [('gpt', 'gemini'), ('gpt', 'I3D'), ('gpt', 'SP'), ('gemini', 'I3D'), ('gemini', 'SP'), ('SP', 'I3D')] + \
        [(m, b) for b in ('status_count', 'baseline_188') for m in ('gpt', 'gemini', 'I3D', 'SP')]


def usual(q):
    """Part 6: rank correlation with the raters' total, with the three groups of videos treated separately."""
    y, groups, out = q['grs'], [np.flatnonzero(q['part'][0] == k) for k in range(3)], {}
    rho = lambda a, b: P.corr(P.rank(a), P.rank(b))

    def scaled(x):
        z = np.empty_like(x, float)
        for m in groups:
            z[:, m] = (x[:, m] - x[:, m].mean(1, keepdims=True)) / x[:, m].std(1, keepdims=True)
        return z
    for k in MODELS:
        x = q[k]
        out[k + '.rho_test'], out[k + '.rho_replication'] = rho(y[:, :46], x[:, :46]), rho(y[:, 46:], x[:, 46:])
        out[k + '.rho_within'] = sum(len(m) * rho(y[:, m], x[:, m]) for m in groups) / y.shape[1]
        out[k + '.rho_scaled'] = rho(scaled(y), scaled(x))
    return out


def against_two(q):
    """Part 7: every model, and each rater in turn, against the mean of the other two raters."""
    one, two = (q['part'] == 1).astype(float), (q['part'] == 2).astype(float)
    raters = [q['r' + c] for c in 'ABC']
    pairs = [(raters[i - 2] + raters[i - 1]) / 2 for i in range(3)]
    out = {}
    for name, m, terms in (('', slice(None), [one, two]), ('_test', slice(0, 46), []), ('_replication', slice(46, None), [two])):
        cov = [q['sutures'][:, m], q['time'][:, m]] + [x[:, m] for x in terms]
        bcc = lambda x: np.mean([P.partial(a[:, m], b[:, m], *cov) for a, b in zip(x, pairs)], 0)
        out |= {f'{k}.matched{name}': bcc([q[k]] * 3) for k in MODELS} | {f'rater.matched{name}': bcc(raters)}
        out |= {f'{k}_minus_rater.matched{name}': out[f'{k}.matched{name}'] - out[f'rater.matched{name}'] for k in MODELS}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path)
    ap.add_argument('--gemini', type=Path, required=True)
    ap.add_argument('--predictions', type=Path, default=ROOT / 'predictions')
    a = ap.parse_args()
    parts = json.loads((ROOT / 'plans' / 'rounds_addendum_I.json').read_text())['rounds']
    got = replies(a.gemini)
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, _, train = P.prepare(a.labels, None)
        x = lambda q: np.c_[np.ones(len(q)), q.sutures.astype(float), q.time.astype(float)]
        rest = train[~train.index.isin(d.index[46:])]
        assert len(train) == 268 and len(rest) == 188
        coef = np.linalg.lstsq(x(rest), rest.grs.astype(float), rcond=None)[0]
        d['baseline_188'] = x(d) @ coef
        d['gemini'] = [float(P.scores(got['V', v]).sum()) for v in d.index]
        held = {v: k for name, k in (('round1', 1), ('round2', 2)) for v in parts[name]['test']}
        d['part'] = [held.get(v, 0) for v in d.index]
        d = pd.concat([d.iloc[:46], d.iloc[46:].sort_values('part', kind='stable')])
        new = S.load(a.predictions, d.index, parts)
        for k in ('I3D', 'SP'):
            d[k] = new[k]
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}

        def fn(q):
            o = S.measures(q, MODELS) | usual(q) | against_two(q)
            for m, n in PAIRS:
                for k in ('main', 'count_only', 'rho', 'replication', 'test', 'two_level', 'rho_test', 'rho_replication', 'rho_within', 'rho_scaled'):
                    o[f'{m}_minus_{n}.{k}'] = o[f'{m}.{k}'] - o[f'{n}.{k}']
            return o
        z = P.clusters(data, S.indices(d.part.to_numpy()), fn)
    out = {'description': 'Checks of 22 December 2026, not planned beforehand. 126 videos, 63 students, 10,000 student resamples within the three parts',
           'baseline_188_coefficients': [float(c) for c in coef]}
    for k, v in z.items():
        b = v[1:][np.isfinite(v[1:])]; q = np.percentile(b, [2.5, 97.5, 1.4, 98.6])
        out[k] = dict(value=float(v[0]), ci_low=float(q[0]), ci_high=float(q[1]), ci972_low=float(q[2]), ci972_high=float(q[3]))
    # Whole-number totals: equal changes stay tied. The rows of a student are neighbours, before and after training.
    gain = {k: d[k].to_numpy(float)[1::2] - d[k].to_numpy(float)[::2] for k in ('rA', 'rB', 'rC', 'sutures')}
    draws = S.indices(d.part.to_numpy())[:, ::2] // 2
    v = P.clusters(gain, draws, lambda q: {'x': np.mean([P.partial(q['r' + a], q['r' + b], q['sutures']) for a, b in ('AB', 'AC', 'BC')], 0)})['x']
    out['raters_on_improvement'] = dict(value=float(v[0]), ci_low=float(np.percentile(v[1:], 2.5)), ci_high=float(np.percentile(v[1:], 97.5)))
    one = lambda k: P.rank(d[k].to_numpy(float)[None])
    above = P.resid(one('grs')[:, :, None], one('sutures'), one('time'), one('ext'))[0, :, 0]
    out['example_ranks_above_prediction'] = {k: round(float(above[d.index.get_loc(v)]), 6) for k, v in (('A', 'H71D'), ('B', 'T34C'))}
    t = d.iloc[:46]
    out['range_on_46_test_videos'] = {k: [float(t[k].min()), float(t[k].max())] for k in ('grs', 'gpt', 'gemini', 'status_count')}
    whole = {}
    for (arm, v), j in got.items():
        s = P.scores(j)
        w = whole.setdefault(arm, dict(replies=0, whole_numbers=0, equal_to_one_rater=0)); w['replies'] += 1
        if np.allclose(s, np.round(s)):
            w['whole_numbers'] += 1
            w['equal_to_one_rater'] += int(any(np.array_equal(s, d.loc[v, [f'{i}_{r}' for i in P.ITEMS]].to_numpy(float)) for r in 'ABC'))
    out['whole_number_replies_gemini'] = whole
    (ROOT / 'results' / 'matched_126.json').write_text(json.dumps(out, indent=1) + '\n')
    f = lambda k: f"{out[k]['value']:.3f} [{out[k]['ci_low']:.3f}, {out[k]['ci_high']:.3f}]"
    for m in MODELS:
        print(f"{m:14s} beyond count+status {f(m + '.main')}  replication {f(m + '.replication')}  Spearman {f(m + '.rho')}")
    for m, n in PAIRS:
        print(f"{m + ' minus ' + n:28s} {f(f'{m}_minus_{n}.main')}")
    for m in MODELS + ['rater']:
        print(f"{m:14s} against two raters {f(m + '.matched')}")
    print('students A and B, ranks above the prediction', out['example_ranks_above_prediction'])
    print(out['range_on_46_test_videos'], whole, 'raters on improvement', out['raters_on_improvement'])


if __name__ == '__main__':
    main()
