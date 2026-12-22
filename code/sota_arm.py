"""Addendum F: GPT-6.3 Astra against trained video models on the 46 official test videos.

    python code/sota_arm.py /path/to/OSATS.xlsx [--predictions DIR] [--features DIR]

Each trained model's predictions are one CSV in predictions_dir (default: predictions/):
    surgpico.csv  video, grs_pred, seed     (three seeds; the primary predictor is their mean)
    xaqa.csv      video, grs_pred           (sum of the eight item scores, mean over windows)
    swin.csv      video, score, class_pred  (expected class index 0-2 and predicted class, mean over runs)
    i3d.csv       video, score              (expected class index 0-2, mean over runs; Addendum H)
    pra.csv       video, grs_pred           (as received from its authors)
A missing file means the model is left out. With --features (the frozen V-JEPA 2.1 features, as for
reproduce_paper.py) the four video probes are added as references; without them they are skipped. Every statistic comes from paper_numbers.series()
and the ceilings of ceilings.py, with the same 10,000 student resamples (seed 20261219), and is
paired with GPT-6.3 on the same resampled rows. Writes results/sota_arm.json.
"""
import json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from ceilings import icc_c3
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
BASE = ['gpt', 'count', 'status_count']
REQUIRED = ['cal', 'own', 'W', 'C', 'F', 'M']   # series() with primary=True expects GPT-6.3's other conditions
PROBES = ['last', 'four', 'last_res', 'four_res']
NAMES = {'gpt': 'GPT-6.3 Astra, rubric only', 'count': 'Stitch count alone', 'status_count': 'Count-and-status prediction',
         'last': 'V-JEPA 2.1 probe, last layer, GRS target', 'four': 'V-JEPA 2.1 probe, four layers, GRS target',
         'last_res': 'V-JEPA 2.1 probe, last layer, residual target', 'four_res': 'V-JEPA 2.1 probe, four layers, residual target',
         'SP': 'Surg-Pico, mean of seeds', 'XAQA': 'X-AQA-9B', 'SWIN': 'TSN Video Swin-T (AIxSuture authors)', 'I3D': 'TSN I3D (AIxSuture authors)', 'PRA': 'PRA (authors\' predictions)'}
GRS_SCALE = {'SP', 'SP0', 'SP1', 'SP2', 'XAQA', 'PRA'}   # models whose output is a GRS, so MAE and F1 apply
RANK_METRICS = ['rho', 'r', 'partial', 'count_adjusted', 'h2']   # h2: improvement within students (Addendum H)
GRS_METRICS = ['mae', 'bias', 'accuracy', 'macro_f1']
# test-split values of the released analysis (results/paper_numbers.json); this script must reproduce them
CHECK = {'gpt.partial': 0.4880477716544894, 'gpt.count_adjusted': 0.6475724033252789,
         'status_count.partial': 0.05658023693212447, 'gpt.mae': 3.155797101449276,
         'gpt.h2': 0.3595719184861216}


def load(pred_dir, test):
    cols, cls = {}, None
    f = pred_dir / 'surgpico.csv'
    if f.exists():
        x = pd.read_csv(f, dtype={'video': str})
        piv = x.pivot(index='video', columns='seed', values='grs_pred')
        for s in piv.columns:
            cols[f'SP{int(s)}'] = piv[s]
        cols['SP'] = piv.mean(axis=1)
    for name, key in [('xaqa.csv', 'XAQA'), ('pra.csv', 'PRA')]:
        f = pred_dir / name
        if f.exists():
            cols[key] = pd.read_csv(f, dtype={'video': str}).set_index('video')['grs_pred']
    f = pred_dir / 'i3d.csv'
    if f.exists():
        cols['I3D'] = pd.read_csv(f, dtype={'video': str}).set_index('video')['score']
    f = pred_dir / 'swin.csv'
    if f.exists():
        x = pd.read_csv(f, dtype={'video': str}).set_index('video')
        cols['SWIN'] = x['score']
        cls = x['class_pred'].reindex(test).to_numpy(float)
    for k, v in cols.items():
        missing = [t for t in test if t not in v.index or not np.isfinite(v.get(t, np.nan))]
        if missing:
            raise SystemExit(f'{k}: no prediction for {len(missing)} test videos: {missing}')
    return cols, cls


def stats(q, reference, models, cls_draws):
    out = P.series(q, reference + REQUIRED + models, False, True)
    rel = icc_c3(np.stack([q['rA'], q['rB'], q['rC']], -1))
    r1 = out['rater.single']
    beyond = np.sqrt(3 * r1 / (1 + 2 * r1))
    res = {'grs_ceiling': np.sqrt(rel), 'beyond_ceiling': beyond}
    for m in reference + models:
        for k in RANK_METRICS + GRS_METRICS:
            key = f'{m}.{k}'
            if key in out and not (k in GRS_METRICS and m in ('SWIN', 'I3D')):
                res[key] = out[key]
        if f'{m}.rho' in out:
            res[f'{m}.rho_pct_of_ceiling'] = out[f'{m}.rho'] / np.sqrt(rel)
        if f'{m}.partial' in out:
            res[f'{m}.partial_pct_of_ceiling'] = out[f'{m}.partial'] / beyond
        if m != 'gpt':
            for k in RANK_METRICS + (GRS_METRICS if m in GRS_SCALE else []):
                if f'gpt.{k}' in res and f'{m}.{k}' in res:
                    res[f'gpt_minus_{m}.{k}'] = res[f'gpt.{k}'] - res[f'{m}.{k}']
    if cls_draws is not None:
        a = np.digitize(q['grs'], [16, 24]); b = cls_draws
        f = [2 * ((a == k) & (b == k)).sum(1) / np.maximum(1, (a == k).sum(1) + (b == k).sum(1)) for k in range(3)]
        res['SWIN.accuracy'] = (a == b).mean(1)
        res['SWIN.macro_f1'] = np.mean(f, 0)
        res['gpt_minus_SWIN.macro_f1'] = res['gpt.macro_f1'] - res['SWIN.macro_f1']
    return res


def main():
    import argparse
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path)
    ap.add_argument('--predictions', type=Path, default=ROOT / 'predictions')
    ap.add_argument('--features', type=Path)
    a = ap.parse_args()
    pred_dir = a.predictions
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, js, train = P.prepare(a.labels, a.features)
        reference = BASE + [k for k in PROBES if k in d.columns]
        test = list(d.index[:46])
        cols, cls = load(pred_dir, test)
        models = sorted(cols)
        for k, v in cols.items():
            d[k] = [v.get(t, np.nan) for t in d.index]
        if cls is not None:
            d['SWIN_class'] = np.concatenate([cls, np.full(len(d) - 46, np.nan)])
        ix = P.indices()
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
        z = P.clusters(data, ix[:, :46], lambda q: stats(q, reference, models, q.get('SWIN_class')))
    for k, v in CHECK.items():
        assert abs(z[k][0] - v) < 1e-6, f'{k} = {z[k][0]} does not reproduce the released value {v}'
    out = {'description': 'Addendum F: trained video models against GPT-6.3 on the 46 official test videos; '
                          '95% percentile intervals from the same 10,000 student resamples as paper_numbers.py (seed 20261219)',
           'videos': 46, 'students': 23, 'models': {m: NAMES.get(m, m) for m in reference + models}}
    for k, v in z.items():
        v = np.asarray(v, float)
        draws = v[1:][np.isfinite(v[1:])]
        if not np.isfinite(v[0]) or draws.size == 0:
            continue
        lo, hi = np.percentile(draws, [2.5, 97.5])
        out[k] = {'value': float(v[0]), 'ci_low': float(lo), 'ci_high': float(hi), 'valid_draws': int(draws.size)}
    (ROOT / 'results' / 'sota_arm.json').write_text(json.dumps(out, indent=1) + '\n')
    print(f"{'model':45s} {'beyond count':>22s} {'count only':>22s} {'Spearman':>8s}  {'within students':>22s}")
    for m in reference + models:
        if f'{m}.partial' not in out:
            continue
        p, c = out[f'{m}.partial'], out.get(f'{m}.count_adjusted')
        cs = f"{c['value']:.2f} [{c['ci_low']:.2f}, {c['ci_high']:.2f}]" if c else ''
        rho = out.get(f'{m}.rho', {}).get('value', np.nan)
        h = out.get(f'{m}.h2')
        hs = f"{h['value']:.2f} [{h['ci_low']:.2f}, {h['ci_high']:.2f}]" if h else ''
        print(f"{NAMES.get(m, m):45s} {p['value']:.2f} [{p['ci_low']:.2f}, {p['ci_high']:.2f}]   {cs:>22s} {rho:8.2f}  {hs:>22s}")


if __name__ == '__main__':
    main()
