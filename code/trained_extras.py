"""Planned analyses of the trained models that did not go into the paper (Addenda E, F, G and H). Run on 22 December 2026.

    python code/trained_extras.py /path/to/OSATS.xlsx

tsn       every run of I3D and Video Swin-T on its own, with the reproduction check fixed in Addendum H
surgpico  the reproduction check of Addendum E, then Surg-Pico and GPT-6.3 against the raw ratings and against the targets
          that Surg-Pico is trained on (each rater's item score cut at 4), for the mean of the three runs and for each run
xaqa      the median instead of the mean over a video's 32-second windows (Addendum F)
classes   F1 per class, and error per item for the models that score items (Addendum H)
pairs     two videos with the same stitch count and training status: does a model prefer the better-rated one? (G4b)
together  beyond-count correlation of GPT-6.3 and a trained model added up as standardised ranks (G4c)
motion    correlation of the scores left after removing the count with instrument movement (G1b), and
status    agreement among videos of the same training status (G5), both for the trained models
Same rank, residual and bootstrap code as paper_numbers.py (10,000 student resamples, seed 20261219). On the 46 test videos
a model stands for the mean of its three runs. On all 126 videos it stands for one run per part, with students resampled
within the three parts, as in sota_126.py. Writes results/trained_extras.json.
"""
import itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
import sota_126 as S
import sota_arm as A
from addendum_g import MOT, rres
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
PRED = ROOT / 'predictions'
PUBLISHED = {'I3D': dict(accuracy=(.746, .063), macro_f1=(.692, .029)), 'SWIN': dict(accuracy=(.732, .033), macro_f1=(.716, .043))}   # Hoffmann et al. 2024, Table 2
SURGPICO_PUBLISHED = {'rho_grs': .74, 'rho_osats': .71, 'f1': .44, 'ec': .18}                                                          # Quarez et al. 2026
csv = lambda name: pd.read_csv(PRED / name, dtype={'video': str})


def summary(v, p=False):
    b = v[1:][np.isfinite(v[1:])]; lo, hi = np.percentile(b, [2.5, 97.5])
    out = dict(value=float(v[0]), ci_low=float(lo), ci_high=float(hi))
    if len(b) < P.B:
        out['valid_draws'] = len(b)                # resamples in which the statistic is defined
    if p:
        out['p_two_sided'] = float(min(1, 2 * min((b <= 0).mean(), (b >= 0).mean())))
    return out


def classes(y, x):
    """Accuracy, macro-F1 and F1 of novice, intermediate and proficient for class numbers 0 to 2."""
    f = [2 * ((y == k) & (x == k)).sum() / max(1, (y == k).sum() + (x == k).sum()) for k in range(3)]
    return dict(accuracy=float((y == x).mean()), macro_f1=float(np.mean(f)), f1_novice=float(f[0]), f1_intermediate=float(f[1]), f1_proficient=float(f[2]))


def tsn(t, ix):
    out = {}
    true = np.digitize(t.grs, [16, 24])
    for name, file in (('I3D', 'tsn/i3d_runs.csv'), ('SWIN', 'tsn/swin_runs.csv')):
        x = csv(file); runs = {}
        for r, g in x.groupby('run'):
            g = g.set_index('video').loc[t.index]
            data = dict(y=t.grs.to_numpy(float), x=g.score.to_numpy(float), s=t.sutures.to_numpy(float), t=t.time.to_numpy(float))
            z = P.clusters(data, ix, lambda q: dict(bcc=P.partial(q['y'], q['x'], q['s'], q['t']), beyond_count_only=P.partial(q['y'], q['x'], q['s'])))
            runs[f'run{int(r)}'] = {**classes(true, g.class_pred.to_numpy()), **{k: summary(v) for k, v in z.items()}}
        out[name] = dict(runs)
        for m in ('accuracy', 'macro_f1', 'f1_novice', 'f1_intermediate', 'f1_proficient'):
            v = [r[m] for r in runs.values()]
            out[name][m] = dict(mean=float(np.mean(v)), sd=float(np.std(v, ddof=1)))
        mean, sd = PUBLISHED[name]['macro_f1']
        out[name]['published'] = PUBLISHED[name]
        out[name]['reproduced'] = bool(abs(out[name]['macro_f1']['mean'] - mean) <= 2 * sd + 5e-4)     # Addendum H: within two published SDs
    return out


def surgpico(t, js, ix):
    m = json.loads((PRED / 'surgpico_train_metrics.json').read_text())['official_split']
    mean = {k: float(np.mean([r[k] for r in m.values()])) for k in SURGPICO_PUBLISHED}
    out = dict(train_py_metrics=m, mean_over_runs=mean, published=SURGPICO_PUBLISHED,
               reproduced=bool(all(abs(mean[k] - SURGPICO_PUBLISHED[k]) <= .03 for k in ('rho_grs', 'rho_osats'))))      # Addendum E, step 1
    votes = np.stack([t[[f'{i}_{r}' for i in P.ITEMS]].to_numpy(float) for r in 'ABC'])                                    # rater, video, item
    cut = np.minimum(votes, 4)
    raw, cap = votes.sum(0) / 3, cut.sum(0) / 3                    # whole-number sums first, so that equal ratings stay tied
    wide = csv('surgpico_items.csv').pivot(index=['seed', 'video'], columns='item', values='expected_level')[P.ITEMS]
    sp = np.stack([wide.loc[s].loc[t.index].to_numpy() for s in (0, 1, 2)])
    items = {'gpt': np.stack([P.scores(js['main', v]) for v in t.index]), 'SP': sp.mean(0), **{f'SP{s}': sp[s] for s in (0, 1, 2)}}
    total = {k: x.sum(1) for k, x in items.items()} | {k: t[k].to_numpy(float) for k in ('status_count', 'count')}
    data = dict(raw=votes.sum((0, 2)) / 3, cap=cut.sum((0, 2)) / 3, s=t.sutures.to_numpy(float), t=t.time.to_numpy(float), raw_items=raw, cap_items=cap,
                **{'total_' + k: v for k, v in total.items()}, **{'items_' + k: v for k, v in items.items()})

    def fn(q):
        o = {}
        for k in total:
            x = q['total_' + k]
            for name in ('raw', 'cap'):
                if k != 'count': o[f'{k}.{name}.bcc'] = P.partial(q[name], x, q['s'], q['t'])
                o[f'{k}.{name}.rho'] = P.corr(P.rank(q[name]), P.rank(x))
                o[f'{k}.{name}.error'] = np.abs(x - q[name]).mean(1)
                if k in items:
                    o[f'{k}.{name}.item_rho'] = np.mean(P.corr(P.rank(q[name + '_items']), P.rank(q['items_' + k])), 1)
                    o[f'{k}.{name}.item_error'] = np.abs(q['items_' + k] - q[name + '_items']).mean((1, 2))
        for k in total:
            if k != 'gpt':
                for name in ('raw', 'cap'):
                    for metric in ('bcc', 'rho', 'item_rho'):
                        if f'{k}.{name}.{metric}' in o: o[f'gpt_minus_{k}.{name}.{metric}'] = o[f'gpt.{name}.{metric}'] - o[f'{k}.{name}.{metric}']
        return o
    for k, v in P.clusters(data, ix, fn).items():
        out[k] = summary(v, p='minus' in k)
    return out


def xaqa(t, ix):
    x = csv('xaqa_median.csv').set_index('video').loc[t.index].grs_pred.to_numpy(float)
    data = dict(y=t.grs.to_numpy(float), x=x, s=t.sutures.to_numpy(float), t=t.time.to_numpy(float))
    return {k: summary(v) for k, v in P.clusters(data, ix, lambda q: dict(bcc=P.partial(q['y'], q['x'], q['s'], q['t']), beyond_count_only=P.partial(q['y'], q['x'], q['s']),
            r=P.corr(q['y'], q['x']), rho=P.corr(P.rank(q['y']), P.rank(q['x'])), error=np.abs(q['x'] - q['y']).mean(1))).items()}


def pairs(e, models):
    """Pairs of videos with the same stitch count and training status and different ratings, as in Addendum G3."""
    out = {k: {a: [0, 0, 0] for a in ('all', 'gap7')} for k in models}
    n = dict(all=0, gap7=0)
    for _, g in e.groupby(['sutures', 'time']):
        for a, b in itertools.combinations(g.index, 2):
            dy = int(sum(e.loc[a, 'r' + r] - e.loc[b, 'r' + r] for r in 'ABC'))
            if not dy: continue
            for part in ['all'] + (['gap7'] if abs(dy) >= 21 else []):
                n[part] += 1
                for k in models:
                    s = np.sign((e.loc[a, k] - e.loc[b, k]) * dy)
                    out[k][part][0 if s > 0 else 1 if s == 0 else 2] += 1
    return dict(pairs=n, better_rated_first_tied_reversed=out)


def together(q, models, cov):
    z = lambda x: (x - x.mean(1, keepdims=True)) / x.std(1, keepdims=True)
    o = {}; g = z(P.rank(q['gpt']))
    single = {k: P.partial(q['grs'], q[k], *[q[c] for c in cov]) for k in ['gpt'] + models}
    for k in models:
        both = P.partial(q['grs'], g + z(P.rank(q[k])), *[q[c] for c in cov])
        o[f'gpt+{k}'] = both; o[f'gpt+{k}_minus_gpt'] = both - single['gpt']; o[f'gpt+{k}_minus_{k}'] = both - single[k]
    return o


def status(q, models, extra):
    o = {}
    for k in models:
        for name, first in (('before', 0), ('after', 1)):
            o[f'{k}.{name}'] = P.partial(*[q[c][:, first::2] for c in ['grs', k, 'sutures'] + extra])
        o[f'{k}.after_minus_before'] = o[f'{k}.after'] - o[f'{k}.before']
    return o


def motion(e, ix, models, extra):
    ok = ((e.cov_driver >= .5) & (e.cov_forceps >= .5)).to_numpy()
    cols = [e[k].to_numpy(float) for k in models] + [e[m].to_numpy(float) for m in MOT]; cov = [e[c].to_numpy(float) for c in ['sutures', 'time'] + extra]
    draws = []
    for rows in ix:
        rows = rows[ok[rows]]
        E = rres([c[rows] for c in cols], [c[rows] for c in cov]); E = E / np.linalg.norm(E, axis=0)
        draws.append(E[:, :len(models)].T @ E[:, len(models):])
    draws = np.array(draws)
    return dict(videos=int(ok.sum()), **{f'{k}.{m}': summary(draws[:, i, j]) for i, k in enumerate(models) for j, m in enumerate(MOT)})


def main():
    out = {'description': __doc__.strip().splitlines()[0]}
    parts = json.loads((ROOT / 'plans' / 'rounds_addendum_I.json').read_text())['rounds']
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, js, _ = P.prepare(sys.argv[1], None)
        ix = P.indices()[:, :46]
        t = d.iloc[:46].copy()
        cols, _ = A.load(PRED, list(t.index))
        for k in ('I3D', 'SWIN', 'SP', 'XAQA'):
            t[k] = [cols[k][v] for v in t.index]
        models = ['I3D', 'SWIN', 'SP', 'XAQA']
        out['tsn'] = tsn(t, ix)
        out['surgpico'] = surgpico(t, js, ix)
        out['xaqa_median_over_windows'] = xaqa(t, ix)
        true = np.digitize(t.grs, [16, 24]); cls = lambda x: classes(true, np.digitize(x, [16, 24]))
        out['classes'] = {k: cls(t[k]) for k in ('gpt', 'cal', 'status_count', 'count', 'SP', 'XAQA')}
        x = csv('xaqa_items.csv').pivot(index='video', columns='item', values='score').loc[t.index, P.ITEMS].to_numpy()
        human = np.mean([t[[f'{i}_{r}' for i in P.ITEMS]].to_numpy(float) for r in 'ABC'], 0)
        out['item_error'] = dict(XAQA=dict(zip(P.ITEMS, np.abs(x - human).mean(0).tolist())), XAQA_mean=float(np.abs(x - human).mean()))
        # all 126 videos, one run per part
        held = {v: k for name, k in (('round1', 1), ('round2', 2)) for v in parts[name]['test']}
        d['part'] = [held.get(v, 0) for v in d.index]
        e = pd.concat([d.iloc[:46], d.iloc[46:].sort_values('part', kind='stable')])
        new = S.load(PRED, e.index, parts)
        e['I3D'], e['SP'] = new['I3D'], new['SP']
        e['r1'], e['r2'] = (e.part == 1).astype(float), (e.part == 2).astype(float)
        big = S.indices(e.part.to_numpy()); numeric = lambda q: {k: q[k].to_numpy(float) for k in q.select_dtypes(include=['number', 'bool'])}
        two = ['I3D', 'SP']; extra = ['r1', 'r2']
        out['pairs'] = dict(test=pairs(t, ['gpt'] + models), all=pairs(e, ['gpt'] + two))
        out['together'] = dict(test={k: summary(v) for k, v in P.clusters(numeric(t), ix, lambda q: together(q, models, ['sutures', 'time'])).items()},
                               all={k: summary(v) for k, v in P.clusters(numeric(e), big, lambda q: together(q, two, ['sutures', 'time'] + extra)).items()})
        out['status'] = dict(test={k: summary(v) for k, v in P.clusters(numeric(t), ix, lambda q: status(q, ['gpt'] + models, [])).items()},
                             all={k: summary(v) for k, v in P.clusters(numeric(e), big, lambda q: status(q, ['gpt'] + two, extra)).items()})
        out['motion'] = dict(test=motion(t, ix, ['grs', 'gpt'] + models, []), all=motion(e, big, ['grs', 'gpt'] + two, extra))
    (ROOT / 'results' / 'trained_extras.json').write_text(json.dumps(out, indent=1) + '\n')
    for n in ('I3D', 'SWIN'):
        q = out['tsn'][n]; print(f"{n}: accuracy {q['accuracy']['mean']:.3f} +/- {q['accuracy']['sd']:.3f}, macro-F1 {q['macro_f1']['mean']:.3f} +/- {q['macro_f1']['sd']:.3f}, reproduced: {q['reproduced']}")
    q = out['surgpico']; print('Surg-Pico:', {k: round(v, 3) for k, v in q['mean_over_runs'].items()}, 'reproduced:', q['reproduced'])
    f = lambda v: f"{v['value']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}]"
    for k in ('gpt.raw.bcc', 'SP.raw.bcc', 'gpt.cap.bcc', 'SP.cap.bcc', 'gpt.cap.rho', 'SP.cap.rho', 'gpt.cap.item_rho', 'SP.cap.item_rho', 'gpt_minus_SP.cap.item_rho'):
        print(f'  {k:28s}', f(q[k]))
    print('pairs', json.dumps(out['pairs']))
    for part in ('test', 'all'):
        print(part, '| together', {k: f(v) for k, v in out['together'][part].items()})
        print(part, '| same status', {k: f(v) for k, v in out['status'][part].items()})
        print(part, '| movement', {k: f(v) for k, v in out['motion'][part].items() if k != 'videos'})


if __name__ == '__main__':
    main()
