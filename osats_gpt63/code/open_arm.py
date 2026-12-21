"""Addendum C, open-weights arm: Qwen3-VL 8B (instruct, via Ollama, temperature 0) scored
the 46 official test videos from the same 32 frames and prompt as GPT-6.3's 32-frame run.
This script scores it with the same functions and student resamples as paper_numbers.py
and writes results/open_arm.json.

    python code/open_arm.py /path/to/OSATS.xlsx

Parsed open-model outputs are read from outputs_open/ (one O_<VIDEO>_<job>.json per video).
Labels come from your own copy of the dataset's label file, as for reproduce_paper.py.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
MODELS = ['gpt', 'count', 'status_count', 'cal', 'own', 'W', 'C', 'F', 'M', 'O']
METRICS = ['r', 'rho', 'mae', 'bias', 'slope', 'accuracy', 'macro_f1', 'quadratic_kappa', 'partial', 'count_adjusted', 'icc']


def summary(v):
    v = np.asarray(v, float)
    lo, hi = np.nanpercentile(v[1:], [2.5, 97.5])
    return {'value': float(v[0]), 'ci_low': float(lo), 'ci_high': float(hi),
            'valid_draws': int(np.isfinite(v[1:]).sum())}


def main():
    labels = Path(sys.argv[1])
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, js, train = P.prepare(labels, None)
        test = d.index[:46]
        found = {}
        for f in sorted((ROOT / 'outputs_open').glob('O_*.json')):
            vid = f.stem.split('_')[1]
            j = json.loads(f.read_bytes())
            found[vid] = float(P.scores(j['parsed']).sum())
        missing = [v for v in test if v not in found]
        if missing:
            raise SystemExit(f'No parsed open-model output for {len(missing)} test videos: {missing}')
        d['O'] = [found.get(v, np.nan) for v in d.index]
        ix = P.indices()
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
        z = P.clusters(data, ix[:, :46], lambda q: P.series(q, MODELS, False, True))
    assert abs(z['C.partial'][0] - .4080701444) < 1e-8, 'does not reproduce the 32-frame GPT result'
    out = {'description': 'Open-weights arm on the 46 test videos; 95% percentile intervals from the '
                          'same 10,000 student resamples as paper_numbers.py (seed 20261219)',
           'model': 'qwen3-vl:8b-instruct (Ollama), temperature 0, 32 frames', 'videos': 46}
    for m in METRICS:
        for k in ['O', 'C', 'gpt']:
            if f'{k}.{m}' in z:
                out[f'{k}.{m}'] = summary(z[f'{k}.{m}'])
        if f'O.{m}' in z and f'C.{m}' in z:
            out[f'C_minus_O.{m}'] = summary(z[f'C.{m}'] - z[f'O.{m}'])
            out[f'gpt_minus_O.{m}'] = summary(z[f'gpt.{m}'] - z[f'O.{m}'])
    (ROOT / 'results' / 'open_arm.json').write_text(json.dumps(out, indent=1) + '\n')
    for k in ['O.r', 'O.mae', 'O.macro_f1', 'O.partial', 'C_minus_O.partial', 'gpt_minus_O.partial']:
        x = out[k]
        print(f"{k}: {x['value']:.3f} [{x['ci_low']:.3f}, {x['ci_high']:.3f}]")


if __name__ == '__main__':
    main()
