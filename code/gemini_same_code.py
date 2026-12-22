"""The paper's analysis code applied to Gemini 4 Carbon's replies (exploratory, run on 22 December 2026 after its main results).

    python code/gemini_same_code.py <OSATS.xlsx> --gemini outputs_gemini

1  results/gemini_paper_numbers.json. paper_numbers.py with Gemini's 126 replies in place of GPT-6.3's main replies. The keys
   and definitions are those of paper_numbers.json, so "gpt" in a key stands for the scored model, here Gemini. The
   linear regression ("cal") and the prediction from the model's own stitch count ("own") are fitted again on the 80
   replication videos. Whatever needs GPT-6.3's other runs (editing test, repeat runs, development videos, read logs, costs)
   is left out, and so are the columns of its viewing conditions.
2  results/gemini_extra.json. Distance of Gemini's cited points to the nearest tracked instrument, from
   results/gemini_comment_distances.csv, with the histogram that Figure 5b draws, and the item profile.
"""
import argparse, json, sys
from pathlib import Path
import numpy as np
import pandas as pd
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from gemini_replies import replies
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
RESULTS = ROOT / 'results'
FITS = ['count.coef0', 'count.coef1', 'status_count.coef0', 'status_count.coef1', 'status_count.coef2']
OTHER_RUNS = ('.C', '.F', '.M', '.W', '_minus_C', '_minus_F', '_minus_M', '_minus_W')     # GPT-6.3's viewing conditions


def same_code(labels, got):
    d, js, _ = P.prepare(labels, None)
    fits = {k: P.rows[k] for k in FITS}
    P.rows.clear(); P.rows.update(fits)
    for v in d.index:
        js['main', v] = got['V', v]
    d['gpt'] = [float(P.scores(got['V', v]).sum()) for v in d.index]
    for key, field in (('g_started', 'sutures_started'), ('g_completed', 'sutures_completed'), ('g_knots', 'knots_tied')):
        d[key] = [got['V', v]['counts'][field] for v in d.index]
    tr = d.iloc[46:]
    cal = np.polyfit(tr.gpt, tr.grs, 1)
    own = np.linalg.lstsq(np.c_[np.ones(len(tr)), tr.g_completed, tr.time], tr.grs, rcond=None)[0]
    d['cal'] = np.polyval(cal, d.gpt)
    d['own'] = np.c_[np.ones(len(d)), d.g_completed, d.time] @ own
    for k, x in (('cal', cal), ('own', own)):
        for i, v in enumerate(x):
            P.put(f'{k}.coef{i}', v, 80, '', 'OLS coefficients on the 80 replication videos')
    ix = P.indices()
    P.profiles(d, js, ix); P.extra(d, ix); P.core(d, ix, False)
    skip = lambda k: k.startswith('test.') and any(o + '.' in k + '.' for o in OTHER_RUNS) or k.startswith(('mask.', 'paired_mask.', 'cv43.', 'qc43.')) or k in ('rep.icc', 'rep.shift', 'rep.mad')
    return d, {k: {f: x for f, x in v.items() if f != 'manuscript_location'} for k, v in P.rows.items() if not skip(k)}


def distances(d):
    x = pd.read_csv(RESULTS / 'gemini_comment_distances.csv').dropna(subset=['dist', 'dist0'])
    g = x.groupby('video')[['dist', 'dist0', 'median_position_px']].median()
    student = d.student.reindex(g.index).to_numpy(); u = np.unique(student)
    at = [np.flatnonzero(student == s) for s in u]
    rng = np.random.default_rng(P.SEED)
    draws = [np.concatenate([at[i] for i in rng.integers(0, len(u), len(u))]) for _ in range(P.B)]
    out = {}
    for name, b in (('distance', 'dist0'), ('usual_position', 'median_position_px')):
        r = np.log(g.dist / g[b]).to_numpy(); s = np.array([r[i].mean() for i in draws])
        out[name] = dict(zip(('value', 'ci_low', 'ci_high'), (float(np.exp(v)) for v in (r.mean(), *np.percentile(s, [2.5, 97.5])))))
    mm = x.dropna(subset=['mm_per_px']); bins = np.geomspace(.8, 480, 38)       # Figure 5b
    a, b = (mm.dist * mm.mm_per_px).to_numpy(), (mm.dist0 * mm.mm_per_px).to_numpy()
    out['hist'] = dict(cited=np.histogram(a, bins)[0].tolist(), shifted=np.histogram(b, bins)[0].tolist(), n=len(mm), median=[float(np.median(a)), float(np.median(b))])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path); ap.add_argument('--gemini', type=Path, required=True)
    a = ap.parse_args()
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        d, rows = same_code(a.labels, replies(a.gemini))
    extra = distances(d)
    extra['profile'] = {i: rows[f'profile.gpt.{i}']['value'] for i in P.ITEMS}
    (RESULTS / 'gemini_paper_numbers.json').write_text(json.dumps(rows, indent=1) + '\n')
    (RESULTS / 'gemini_extra.json').write_text(json.dumps(extra) + '\n')
    f = lambda v: f"{v['value']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}]"
    for k in ('test.gpt.partial', 'rep.gpt.partial', 'all.gpt.partial', 'all.gpt.matched', 'all.gpt.h2', 'all.gpt.icc', 'test.cal.mae', 'loso.gain'):
        if k in rows: print(f'{k:20s}', f(rows[k]))
    print('distance, cited against other times', f(extra['distance']), '| against the usual position', f(extra['usual_position']), '| medians in mm', extra['hist']['median'])


if __name__ == '__main__':
    main()
