"""Reliability ceilings: how close each predictor comes to the agreement the raters allow.

    python code/ceilings.py /path/to/OSATS.xlsx

Total score. The ceiling for a correlation with the three-rater mean GRS is the square root of its
reliability, the consistency average-measures ICC(C,3) of the three raters' GRS (attenuation bound;
as in Quarez et al., arXiv:2611.38649). Percent of ceiling = correlation / ceiling.

Beyond stitch count and training status. The ceiling for the beyond-count correlation is the square
root of the Spearman-Brown reliability of the raters' leftover scores, 3r/(1+2r), where r is the mean
correlation between single raters' leftover scores (paper_numbers.series, 'rater.single'). Raters who
share errors make this a rough guide.

Same 10,000 student resamples as paper_numbers.py (seed 20261219); 95% percentile intervals.
Writes results/ceilings.json.
"""
import json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]


def icc_c3(r):
    """Consistency, average-measures ICC over the last axis (raters) and second-to-last (videos)."""
    n, k = r.shape[-2], r.shape[-1]
    msr = k * r.mean(-1).var(-1, ddof=1)
    rm, cm, gm = r.mean(-1, keepdims=True), r.mean(-2, keepdims=True), r.mean((-1, -2), keepdims=True)
    mse = ((r - rm - cm + gm) ** 2).sum((-1, -2)) / ((n - 1) * (k - 1))
    return (msr - mse) / msr


def stats(q, pooled):
    out = P.series(q, ['gpt', 'count', 'status_count'], pooled, False)
    rel = icc_c3(np.stack([q['rA'], q['rB'], q['rC']], -1))
    res = {'grs_icc_c3': rel, 'grs_ceiling': np.sqrt(rel)}
    for m in ['gpt', 'count', 'status_count']:
        res[f'{m}.rho'] = out[f'{m}.rho']
        res[f'{m}.rho_pct_of_ceiling'] = out[f'{m}.rho'] / np.sqrt(rel)
    r1 = out['rater.single']
    res['beyond.rater_single'] = r1
    res['beyond.reliability'] = 3 * r1 / (1 + 2 * r1)
    res['beyond.ceiling'] = np.sqrt(3 * r1 / (1 + 2 * r1))
    for m in ['gpt', 'status_count']:
        res[f'{m}.partial'] = out[f'{m}.partial']
        res[f'{m}.partial_pct_of_ceiling'] = out[f'{m}.partial'] / res['beyond.ceiling']
    return res


def main(labels):
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, js, train = P.prepare(Path(labels), None)
        ix = P.indices()
        data = {k: d[k].to_numpy(float) for k in d.select_dtypes(include=['number', 'bool'])}
        out = {'description': __doc__.strip().splitlines()[0], 'resamples': int(ix.shape[0] - 1)}
        for name, sl, pooled in [('test', slice(0, 46), False), ('rep', slice(46, None), False), ('all', slice(None), True)]:
            z = P.clusters(data, ix[:, sl], lambda q: stats(q, pooled))
            for k, v in z.items():
                draws = v[1:][np.isfinite(v[1:])]
                lo, hi = np.percentile(draws, [2.5, 97.5])
                out[f'{name}.{k}'] = {'value': float(v[0]), 'ci_low': float(lo), 'ci_high': float(hi),
                                      'valid_draws': int(draws.size)}
    return out


if __name__ == '__main__':
    out = main(sys.argv[1])
    (ROOT / 'results' / 'ceilings.json').write_text(json.dumps(out, indent=1) + '\n')
    for k in ['test.grs_ceiling', 'test.gpt.rho_pct_of_ceiling', 'all.grs_ceiling', 'all.gpt.rho_pct_of_ceiling',
              'all.status_count.rho_pct_of_ceiling', 'all.beyond.ceiling', 'all.gpt.partial_pct_of_ceiling',
              'all.status_count.partial_pct_of_ceiling']:
        x = out[k]
        print(f"{k}: {x['value']:.3f} [{x['ci_low']:.3f}, {x['ci_high']:.3f}]")
