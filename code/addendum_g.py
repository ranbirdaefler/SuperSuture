"""Addendum G: exploratory analyses of what agreement beyond stitch count and training status reflects.

    python code/addendum_g.py /path/to/OSATS.xlsx [--features /path/to/vjepa]

G1 progress-only comparator and motion measures; G2 item by item with a negative control (knowledge
of the procedure); G3 matched pairs by rater unanimity and the ten largest disagreements; G5 within
training status; G6 calibration learning curve, cost per video and ceiling uncertainty. G4 (trained
models) is in sota_arm.py once their predictions exist. Same statistics and student resamples as
paper_numbers.py (seed 20261219). Writes results/addendum_g.json and results/addendum_g_disagreements.md.
"""
import argparse, itertools, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata, spearmanr
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
import ceilings as CL
from merge_labels import ITEMS
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
SETS = [('test', slice(0, 46), False), ('rep', slice(46, None), False), ('all', slice(None), True)]
MOT = ['idle_frac', 'path_1s_mm', 'mean_speed', 'moves']
PROBES = ['last', 'four', 'last_res', 'four_res']


def summ(v):
    v = np.asarray(v, float)
    dr = v[1:][np.isfinite(v[1:])]
    lo, hi = np.percentile(dr, [2.5, 97.5])
    return {'value': float(v[0]), 'ci_low': float(lo), 'ci_high': float(hi), 'valid_draws': int(dr.size)}


def rres(cols, cov):
    """Rank residuals of each column after an intercept and the covariates (non-binary ones ranked)."""
    R = np.column_stack([rankdata(c) for c in cols])
    C = np.column_stack([np.ones(len(cov[0]))] + [rankdata(c) if len(np.unique(c)) > 2 else c for c in cov])
    return R - C @ np.linalg.lstsq(C, R, rcond=None)[0]


def g125(q, pooled, probes):
    cov = [q['sutures'], q['time']] + ([q['ext']] if pooled else [])
    out = {'gpt.partial': P.partial(q['grs'], q['gpt'], *cov), 'prog.partial': P.partial(q['grs'], q['prog'], *cov)}
    out['gpt_minus_prog.partial'] = out['gpt.partial'] - out['prog.partial']
    for it in ITEMS:
        out[f'item.{it}'] = P.partial(q['h_' + it], q['g_' + it], *cov)
    out['item.INSTRUMENT_minus_KNOWLEDGE'] = out['item.INSTRUMENT'] - out['item.KNOWLEDGE']
    out['item.FLOW_minus_KNOWLEDGE'] = out['item.FLOW'] - out['item.KNOWLEDGE']
    models = ['gpt'] + probes
    for lab, sl in [('pre', slice(0, None, 2)), ('post', slice(1, None, 2))]:
        c2 = [q['sutures'][:, sl]] + ([q['ext'][:, sl]] if pooled else [])
        for m in models:
            out[f'within.{lab}.{m}'] = P.partial(q['grs'][:, sl], q[m][:, sl], *c2)
    for m in models:
        out[f'within.post_minus_pre.{m}'] = out[f'within.post.{m}'] - out[f'within.pre.{m}']
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path)
    ap.add_argument('--features', type=Path)
    a = ap.parse_args()
    res = {'description': __doc__.strip().splitlines()[0], 'resamples': None}
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, js, train = P.prepare(a.labels, a.features)
        probes = [k for k in PROBES if k in d.columns]
        assert (d.time.to_numpy()[0::2] == 0).all() and (d.time.to_numpy()[1::2] == 1).all()
        G = np.stack([P.scores(js['main', v]) for v in d.index])
        for i, it in enumerate(ITEMS):
            d['g_' + it] = G[:, i]
            d['h_' + it] = d[[f'{it}_{r}' for r in 'ABC']].mean(axis=1)
        # G1a progress-only comparator: OLS on GPT-6.3's own counts and training status, leave one student out
        X = np.c_[np.ones(len(d)), d.g_started, d.g_completed, d.g_knots, d.time]
        prog = np.full(len(d), np.nan)
        for s in d.student.unique():
            m = (d.student == s).to_numpy()
            prog[m] = X[m] @ np.linalg.lstsq(X[~m], d.grs.to_numpy()[~m], rcond=None)[0]
        d['prog'] = prog
        ix = P.indices()
        res['resamples'] = int(ix.shape[0] - 1)
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
        for name, sl, pooled in SETS:
            z = P.clusters(data, ix[:, sl], lambda q: g125(q, pooled, probes))
            for k, v in z.items():
                res[f'{name}.{k}'] = summ(v)
        # G1b motion: videos with both instruments tracked for at least half the recording; per-resample loop
        tracked = ((d.cov_driver >= 0.5) & (d.cov_forceps >= 0.5)).to_numpy()
        res['motion.tracked_videos'] = int(tracked.sum())

        def motion(rows, pooled):
            rows = rows[tracked[rows]]
            q = d.iloc[rows]
            cov = [q.sutures.to_numpy(float), q.time.to_numpy(float)] + ([q.ext.to_numpy(float)] if pooled else [])
            E = rres([q.grs, q.gpt] + [q[m] for m in MOT], cov)
            E = E / np.linalg.norm(E, axis=0)
            c = E.T @ E
            out = {}
            for j, m in enumerate(MOT):
                out[f'motion.raters.{m}'] = c[0, 2 + j]
                out[f'motion.gpt.{m}'] = c[1, 2 + j]
                out[f'motion.gpt_minus_raters.{m}'] = c[1, 2 + j] - c[0, 2 + j]
            return out
        for name, sl, pooled in [('all', slice(None), True), ('test', slice(0, 46), False)]:
            draws = [motion(ix[b, sl], pooled) for b in range(ix.shape[0])]
            for k in draws[0]:
                res[f'{name}.{k}'] = summ([x[k] for x in draws])
        # G6c ceiling uncertainty
        for name, sl, pooled in [('test', slice(0, 46), False), ('all', slice(None), True)]:
            z = P.clusters(data, ix[:, sl], lambda q: CL.stats(q, pooled))
            c_, r_ = z['beyond.ceiling'][1:], z['gpt.partial_pct_of_ceiling'][1:]
            res[f'ceilunc.{name}'] = {'ceiling_undefined_share': float(np.mean(~np.isfinite(c_))),
                                      'ratio_above_1_share': float(np.mean(r_[np.isfinite(r_)] > 1)),
                                      'ratio_median': float(np.nanmedian(r_)),
                                      'ratio_value': float(z['gpt.partial_pct_of_ceiling'][0])}
    # G3a matched pairs by rater unanimity
    pairs = []
    for _, grp in d.groupby(['sutures', 'time']):
        for x, y in itertools.combinations(grp.index, 2):
            dy = sum(d.loc[x, 'r' + r] - d.loc[y, 'r' + r] for r in 'ABC')   # integer sum of the three raters
            if dy == 0:
                continue
            unan = all(np.sign(d.loc[x, 'r' + r] - d.loc[y, 'r' + r]) == np.sign(dy) for r in 'ABC')
            pairs.append((abs(dy) / 3, unan, int(np.sign((d.loc[x, 'gpt'] - d.loc[y, 'gpt']) * dy))))
    pp = pd.DataFrame(pairs, columns=['gap', 'unanimous', 'gpt'])
    res['pairs.n'] = len(pp)
    for lab, sub in [('all', pp), ('gap7', pp[pp.gap * 3 >= 21])]:
        for u in (True, False):
            x = sub[sub.unanimous == u]
            res[f'pairs.{lab}.{"unanimous" if u else "contested"}'] = {
                'n': int(len(x)), 'correct': int((x.gpt == 1).sum()), 'tied': int((x.gpt == 0).sum()), 'reversed': int((x.gpt == -1).sum())}
    # G3b ten largest disagreements in rank residuals (all 126: count, status and set removed)
    E = rres([d.grs, d.gpt], [d.sutures.to_numpy(float), d.time.to_numpy(float), d.ext.to_numpy(float)])
    E = E / E.std(axis=0)
    d['resid_raters'], d['resid_gpt'] = E[:, 0], E[:, 1]
    d['resid_gap'] = d.resid_gpt - d.resid_raters
    d['rater_sd'] = d[['rA', 'rB', 'rC']].std(axis=1)
    top = d.reindex(d.resid_gap.abs().sort_values(ascending=False).index)[:10]
    res['disagree.videos'] = list(top.index)
    res['disagree.top10_rater_sd_median'] = float(top.rater_sd.median())
    res['disagree.all_rater_sd_median'] = float(d.rater_sd.median())
    d['g_regrasps'] = [js['main', v]['counts'].get('needle_regrasps_estimate', np.nan) for v in d.index]
    r_, p_ = spearmanr(d.g_regrasps, d.resid_gap, nan_policy='omit')
    res['disagree.regrasps_vs_gap_spearman'] = {'value': float(r_), 'p': float(p_), 'n': int(d.g_regrasps.notna().sum())}
    lines = ['# Ten largest disagreements between GPT-6.3 and the raters beyond stitch count and training status (all 126 videos)',
             '', "From the model's own text and the instrument tracks; no surgeon has judged these videos.", '']
    for v in top.index:
        j, c = js['main', v], js['main', v]['counts']
        neg = sum(o['valence'] == 'negative' for o in j['observations'])
        pos = sum(o['valence'] == 'positive' for o in j['observations'])
        lines += [f"### {v} ({'replication' if d.loc[v, 'ext'] else 'test'}, {'after' if d.loc[v, 'time'] else 'before'} training, {d.loc[v, 'sutures']} stitches)",
                  f"- Raters {int(d.loc[v, 'rA'])}/{int(d.loc[v, 'rB'])}/{int(d.loc[v, 'rC'])} (mean {d.loc[v, 'grs']:.1f}); GPT-6.3 {d.loc[v, 'gpt']:.1f}; "
                  f"rank residual raters {d.loc[v, 'resid_raters']:+.2f}, GPT-6.3 {d.loc[v, 'resid_gpt']:+.2f}",
                  f"- GPT-6.3 counts: started {c['sutures_started']}, completed {c['sutures_completed']}, knots {c['knots_tied']}, "
                  f"regrasps ~{c.get('needle_regrasps_estimate')}; confidence {j['confidence']}; observations {pos} positive / {neg} negative",
                  '- Item scores: ' + ', '.join(f"{k} {j['osats'][k]['score']}" for k in ITEMS),
                  f"- Top coaching point: {j['coaching'][0]['issue']}",
                  f"- Tracks: idle fraction {d.loc[v, 'idle_frac']:.2f}, moves {d.loc[v, 'moves']:.0f}, path {d.loc[v, 'path_1s_mm']:.0f} mm, "
                  f"coverage {d.loc[v, 'cov_driver']:.2f}/{d.loc[v, 'cov_forceps']:.2f}", '']
    # G6a calibration learning curve on the 46 test videos
    def mae_f1(y, x):
        a_, b_ = np.digitize(y, [16, 24]), np.digitize(x, [16, 24])
        f = [2 * ((a_ == k) & (b_ == k)).sum() / max(1, (a_ == k).sum() + (b_ == k).sum()) for k in range(3)]
        return np.abs(y - x).mean(), np.mean(f)
    rng = np.random.default_rng(P.SEED)
    rep, tst = d.iloc[46:], d.iloc[:46]
    y_t, g_t = tst.grs.to_numpy(), tst.gpt.to_numpy()
    res['calib.none.mae'], res['calib.none.macro_f1'] = map(float, mae_f1(y_t, g_t))
    for k in [5, 10, 20, 40, 80]:
        ns = int(np.ceil(k / 2))
        out = {'linear': [], 'shift': []}
        for _ in range(500):
            r = rep[rep.student.isin(rng.choice(rep.student.unique(), ns, replace=False))]
            b1, b0 = np.polyfit(r.gpt, r.grs, 1)
            out['linear'].append(mae_f1(y_t, b0 + b1 * g_t))
            out['shift'].append(mae_f1(y_t, g_t + (r.grs - r.gpt).mean()))
        for m, vals in out.items():
            v = np.array(vals)
            for jj, met in enumerate(['mae', 'macro_f1']):
                q = np.percentile(v[:, jj], [50, 2.5, 97.5])
                res[f'calib.{m}.k{2 * ns}.{met}'] = {'median': float(q[0]), 'p2_5': float(q[1]), 'p97_5': float(q[2]), 'draws': 500}
    # G6b cost per video (released estimates, paper_numbers.json)
    pn = json.loads((ROOT / 'results' / 'paper_numbers.json').read_text())
    res['cost.usd_per_video'] = {k: pn[f'view.{k}.cost']['value'] for k in ['main', 'W', 'C', 'F', 'M']}
    (ROOT / 'results' / 'addendum_g.json').write_text(json.dumps(res, indent=1) + '\n')
    (ROOT / 'results' / 'addendum_g_disagreements.md').write_text('\n'.join(lines))
    for k in ['all.gpt.partial', 'all.prog.partial', 'all.gpt_minus_prog.partial', 'all.item.KNOWLEDGE', 'all.item.INSTRUMENT',
              'all.within.pre.gpt', 'all.within.post.gpt', 'all.motion.raters.moves', 'all.motion.gpt.moves']:
        x = res[k]
        print(f"{k}: {x['value']:.2f} [{x['ci_low']:.2f}, {x['ci_high']:.2f}]")


if __name__ == '__main__':
    main()
