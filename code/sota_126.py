"""Addendum I: trained models against GPT-6.3 on the 126 videos it scored (63 students).

    python code/sota_126.py <OSATS.xlsx> [--predictions DIR] [--features DIR]

DIR (default predictions/) holds
    surgpico.csv      video, grs_pred, seed                    official-split runs, 46 test videos (Addendum F)
    tsn/i3d_runs.csv  video, run, ..., score                   official-split runs, 46 test videos (Addendum H)
    rounds.csv        model (I3D or SP), round, video, score   the four runs of Addendum I, 80 replication videos
and plans/rounds_addendum_I.json lists the rounds. Main analysis: I3D run 1 and Surg-Pico seed 0 on the test videos,
one run per round on the others. Secondary ("mean3"): the mean of three runs on the test videos, same rounds.
Same rank, residual and bootstrap code as paper_numbers.py; the only changes are the ones Addendum I names: a term for
the three parts (test split, round 1, round 2) and students resampled within the three parts. Writes results/sota_126.json.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
NAMES = {'gpt': 'GPT-6.3 Astra', 'status_count': 'Count-and-status prediction', 'I3D': 'I3D', 'SP': 'Surg-Pico',
         'I3D_mean3': 'I3D, mean of 3 runs on the test videos', 'SP_mean3': 'Surg-Pico, mean of 3 seeds on the test videos',
         'four': 'V-JEPA 2.1 probe, four layers', 'four_res': 'V-JEPA 2.1 probe, residual target'}
# values of the released analysis with the paper's two-level term (results/paper_numbers.json, 126 videos)
CHECK = {'gpt.two_level': 0.38421}


def indices(part):
    """Student resamples within each of the three parts; a student's two videos stay together."""
    g = P.rng(); first = part[::2]
    assert (part[::2] == part[1::2]).all()
    cols = []
    for k in range(3):
        s = np.flatnonzero(first == k)
        cols.append(np.vstack([s, s[g.integers(0, len(s), (P.B, len(s)))]]))
    return (np.concatenate(cols, 1)[:, :, None] * 2 + [0, 1]).reshape(P.B + 1, len(part))


def load(pred, idx, parts):
    test, cols = list(idx[:46]), {}
    sp = pd.read_csv(pred / 'surgpico.csv', dtype={'video': str}).pivot(index='video', columns='seed', values='grs_pred')
    i3 = pd.read_csv(pred / 'tsn' / 'i3d_runs.csv', dtype={'video': str}).pivot(index='video', columns='run', values='score')
    first = {'SP': sp[0], 'I3D': i3[1]}
    mean3 = {'SP': sp.mean(1) if sp.shape[1] == 3 else None, 'I3D': i3.mean(1) if i3.shape[1] == 3 else None}
    r = pd.read_csv(pred / 'rounds.csv', dtype={'video': str})
    for m, g in r.groupby('model'):
        assert not g.video.duplicated().any(), f'{m}: a video is predicted twice'
        for name, k in (('round1', 1), ('round2', 2)):
            assert set(g.video[g['round'] == k]) == set(parts[name]['test']), f'{m} {name}: not the held-out videos'
        rest = g.set_index('video')['score']
        for key, t in ((m, first[m]), (m + '_mean3', mean3[m])):
            if t is None:
                continue
            v = pd.concat([t.loc[test], rest]).reindex(idx)
            assert np.isfinite(v).all(), key
            cols[key] = v.to_numpy(float)
    return cols


def measures(q, models):
    y, s, t, ext = q['grs'], q['sutures'], q['time'], q['ext']
    r1, r2 = (q['part'] == 1).astype(float), (q['part'] == 2).astype(float)

    def z(x):
        out = np.empty_like(x, float)
        for k in range(3):
            m = q['part'][0] == k            # the resamples keep every part in the same columns
            out[:, m] = (x[:, m] - x[:, m].mean(1, keepdims=True)) / x[:, m].std(1, keepdims=True)
        return out

    rep, out = slice(46, None), {}
    for k in models:
        x = q[k]
        out[k + '.main'] = P.partial(y, x, s, t, r1, r2)
        out[k + '.count_only'] = P.partial(y, x, s, r1, r2)
        out[k + '.rho'] = P.corr(P.rank(y), P.rank(x))
        out[k + '.replication'] = P.partial(y[:, rep], x[:, rep], s[:, rep], t[:, rep], r2[:, rep])
        out[k + '.test'] = P.partial(y[:, :46], x[:, :46], s[:, :46], t[:, :46])
        out[k + '.two_level'] = P.partial(y, x, s, t, ext)
        out[k + '.standardised'] = P.partial(y, z(x), s, t, r1, r2)
        if k != 'gpt':
            for m in ('main', 'count_only', 'rho', 'replication', 'test', 'two_level', 'standardised'):
                out[f'gpt_minus_{k}.{m}'] = out['gpt.' + m] - out[f'{k}.{m}']
    e = P.resid(np.stack([P.rank(q['r' + c]) for c in 'ABC'], 2), P.rank(s), t, r1, r2)
    r = np.mean([P.corr(e[:, :, i], e[:, :, j]) for i, j in ((0, 1), (0, 2), (1, 2))], 0)
    out['raters.leftover_r'] = r
    out['raters.ceiling'] = np.sqrt(np.where(r > 0, 3 * r / (1 + 2 * r), np.nan))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path)
    ap.add_argument('--predictions', type=Path, default=ROOT / 'predictions')
    ap.add_argument('--features', type=Path)
    a = ap.parse_args()
    parts = json.loads((ROOT / 'plans' / 'rounds_addendum_I.json').read_text())['rounds']
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, _, _ = P.prepare(a.labels, a.features)
        held = {v: k for name, k in (('round1', 1), ('round2', 2)) for v in parts[name]['test']}
        d['part'] = [held.get(v, 0) for v in d.index]
        assert (d.part[:46] == 0).all() and (d.part[46:] > 0).all()
        d = pd.concat([d.iloc[:46], d.iloc[46:].sort_values('part', kind='stable')])    # round 1, then round 2
        assert (d.student.to_numpy()[::2] == d.student.to_numpy()[1::2]).all() and (d.time.to_numpy()[::2] == 0).all()
        new = load(a.predictions, d.index, parts)
        for k, v in new.items():
            d[k] = v
        models = ['gpt', 'status_count'] + sorted(new) + [k for k in ('four', 'four_res') if k in d]
        part = d.part.to_numpy()
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
        zz = P.clusters(data, indices(part), lambda q: measures(q, models))
    for k, v in CHECK.items():
        assert abs(zz[k][0] - v) < 5e-4, f'{k} = {zz[k][0]} does not reproduce the released value {v}'
    out = {'description': 'Addendum I: 126 videos, 63 students; students resampled 10,000 times within the three parts (seed 20261219)',
           'models': {m: NAMES.get(m, m) for m in models}}
    for k, v in zz.items():
        ok = v[1:][np.isfinite(v[1:])]
        q = np.percentile(ok, [2.5, 97.5, 1.4, 98.6])
        out[k] = dict(value=float(v[0]), ci_low=float(q[0]), ci_high=float(q[1]), ci972_low=float(q[2]), ci972_high=float(q[3]), valid_draws=int(ok.size))
    if 'I3D' in new:
        g = out['gpt_minus_I3D.main']
        clear = g['ci972_low'] > 0 or g['ci972_high'] < 0
        out['rule'] = 'stop: the 97.2% interval excludes zero' if clear else 'unresolved at 63 students: extend to all 157'
    (ROOT / 'results' / 'sota_126.json').write_text(json.dumps(out, indent=1) + '\n')
    f = lambda k: f"{out[k]['value']:.2f} [{out[k]['ci_low']:.2f}, {out[k]['ci_high']:.2f}]"
    print(f"{'model':46s}{'beyond count+status':>22s}{'GPT-6.3 minus it':>22s}{'count only':>22s}{'Spearman':>20s}{'80 new videos':>22s}")
    for m in models:
        print(f"{NAMES.get(m, m):46s}{f(m + '.main'):>22s}{f('gpt_minus_' + m + '.main') if m != 'gpt' else '':>22s}"
              f"{f(m + '.count_only'):>22s}{f(m + '.rho'):>20s}{f(m + '.replication'):>22s}")
    print('raters: leftover r', f('raters.leftover_r'), 'ceiling', f('raters.ceiling'))
    if 'rule' in out:
        g = out['gpt_minus_I3D.main']
        print(f"rule: GPT-6.3 minus I3D {g['value']:.2f}, 97.2% interval [{g['ci972_low']:.2f}, {g['ci972_high']:.2f}] -> {out['rule']}")


if __name__ == '__main__':
    main()
