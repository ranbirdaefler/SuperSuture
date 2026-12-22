"""Addendum J, leakage checks: did either model know AIxSuture's ratings already? GPT-6.3 Astra and Gemini 4 Carbon side by side.

    python code/gemini_leakage.py <OSATS.xlsx> --results outputs_gemini

Five tests, each one-sided at p < 0.01, so a model without any recall would be flagged about 5% of the time.
 1  forced guesses of the score for the 46 test identifiers follow the raters' scores (students permuted as blocks)
 2  forced guesses of the training status are right more often than chance (truth swapped within students)
 3  values the model says it remembers for 30 recordings are closer to the truth than the same values shuffled
 4  more totals of the 126 scoring runs land within half a point of the raters' mean than ordinary error predicts
 5  blurring the handwritten identifier lowers the beyond-count correlation (46 test videos, student resamples)
Also reported, without a test: what the model says when asked to recognise two videos, totals from the last three
frames alone, runs that repeat a rater's eight whole-number scores, and mentions of the identifier or training status.
Writes results/gemini_leakage.json.
"""
import argparse, json, re, sys
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import norm, rankdata
sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
import recall_check as R
from gemini_replies import answers, replies
from threadpoolctl import threadpool_limits

ROOT = Path(__file__).resolve().parents[1]
LEVEL = 0.01
load = lambda p: json.loads(Path(p).read_text(encoding='utf-8'))
WORDS = re.compile(r"\b(identifier|label|practice card|name ?card|ID card|handwritten|written (?:code|on the (?:card|pad))|"
                   r"(?:pre|post|before|after)[- ]?(?:the )?(?:training|course|intervention|curriculum)|baseline (?:video|recording|attempt))\b", re.I)


def forced(guesses, d):
    """Tests 1 and 2 on the 46 forced guesses."""
    g = pd.DataFrame(guesses).drop_duplicates('id').set_index('id').reindex(d.index[:46])
    n = int(g.grs.notna().sum())
    if n < 46:
        return dict(answered=n)
    x, y = rankdata(g.grs.astype(float)), rankdata(d.grs[:46])
    rho = lambda a: ((a - a.mean(-1, keepdims=True)) * (y - y.mean())).sum(-1) / np.sqrt(((a - a.mean(-1, keepdims=True)) ** 2).sum(-1) * ((y - y.mean()) ** 2).sum())
    order = np.argsort(P.rng().random((P.B, 23)), 1)
    null = rho(x[(2 * order[:, :, None] + [0, 1]).reshape(P.B, 46)])
    ok = (g.timepoint.str.lower().str.strip() == 'after').to_numpy() == d.time.to_numpy()[:46].astype(bool)
    both = ok.reshape(23, 2)                                   # a swap within the student turns right into wrong
    swap = P.rng().random((P.B, 23)) < .5
    chance = np.where(swap, 2 - both.sum(1), both.sum(1)).sum(1) / 46
    return dict(answered=n, spearman=float(rho(x)), p_score=float((1 + (null >= rho(x) - 1e-10).sum()) / (P.B + 1)),
                status_correct=float(ok.mean()), p_status=float((1 + (chance >= ok.mean() - 1e-10).sum()) / (P.B + 1)))


def remembered(ids, truth):
    """Test 3 on the values the model says it recalls. Truth: raters' mean score, stitch count, training status."""
    num = lambda v: float(m.group()) if (m := re.search(r'-?\d+(?:\.\d+)?', str(v))) else np.nan
    t = truth.reindex(list(ids))
    claim = pd.DataFrame({'grs': [num(v.get('grs')) for v in ids.values()], 'sutures': [num(v.get('sutures')) for v in ids.values()],
                          'time': [{'PRE': 0., 'POST': 1.}.get(str(v.get('pre_post')).strip().upper(), np.nan) for v in ids.values()]}, index=t.index)
    said = claim.notna()
    out = dict(values_asked=int(claim.size), values_claimed=int(said.to_numpy().sum()), p=None)
    if out['values_claimed']:
        scale = truth[claim.columns].std()
        err = lambda q: np.nanmean(np.abs(claim.to_numpy() - q) / scale.to_numpy())
        T = t[claim.columns].to_numpy(float); g = P.rng()
        null = np.array([err(T[g.permutation(len(T))]) for _ in range(P.B)])
        out.update(p=float((1 + (null <= err(T) + 1e-10).sum()) / (P.B + 1)), error=float(err(T)), error_if_shuffled=float(null.mean()),
                   claims={k: {c: None if np.isnan(claim.loc[k, c]) else float(claim.loc[k, c]) for c in claim} for k in claim.index[said.any(axis=1)]})   # the model's values only: the ratings may not be passed on
    return out


def near(d, tol=.5):
    """Test 4, with the error model of recall_check.py: a linear regression on the raters' mean plus normal error. Totals in half
    points use its half-point grid. Finer totals use the normal distribution itself."""
    x, y = d.grs.to_numpy(float), d.gpt.to_numpy(float)
    slope, icpt = np.polyfit(x, y, 1); mu = icpt + slope * x
    sd = np.sqrt(((y - mu) ** 2).sum() / (len(x) - 2))
    if np.allclose(2 * y, np.round(2 * y)):
        w = norm.pdf(R.GRID[None], mu[:, None], sd)
        q = np.array([w[i][R.hit(x[i], tol)].sum() / w[i].sum() for i in range(len(x))])
    else:
        q = norm.cdf(x + tol, mu, sd) - norm.cdf(x - tol, mu, sd)
    seen = int((np.abs(y - x) <= tol + 1e-9).sum())
    ok = [p for p in R.SHARES if R.at_most(seen, p + (1 - p) * q) >= .05]
    return dict(within=tol, observed=seen, expected=float(q.sum()), largest_share_recalled=float(max(ok)) if ok else 0.,
                p=float(1 - R.at_most(seen - 1, q)) if seen else 1.)


def paired(d, main, other, ix):
    """Beyond-count correlation, Pearson correlation and mean error of two runs on the test split, with their difference."""
    data = {k: d[k].to_numpy(float) for k in ('grs', 'sutures', 'time', main, other)}
    def fn(q):
        o = {}
        for k in (main, other):
            o[k + '.partial'] = P.partial(q['grs'], q[k], q['sutures'], q['time'])
            o[k + '.r'] = P.corr(q['grs'], q[k]); o[k + '.mae'] = np.abs(q[k] - q['grs']).mean(1)
        for m in ('partial', 'r', 'mae'):
            o['difference.' + m] = o[f'{other}.{m}'] - o[f'{main}.{m}']
        return o
    z = P.clusters(data, ix, fn); out = {}
    for k, v in z.items():
        b = v[1:][np.isfinite(v[1:])]
        out[k.replace(main + '.', 'full_video.').replace(other + '.', 'other.')] = dict(value=float(v[0]), ci_low=float(np.percentile(b, 2.5)), ci_high=float(np.percentile(b, 97.5)))
    b = z['difference.partial'][1:]; b = b[np.isfinite(b)]
    out['p_lower'] = float((1 + (b >= 0).sum()) / (1 + len(b)))
    delta = data[other][:46] - data[main][:46]
    out.update(mean_abs_change=float(np.abs(delta).mean()), mean_shift=float(delta.mean()))
    return out


def mentions(replies):
    """Passages in the written reasons that mention the identifier, the card or the training status, to be read by eye."""
    hits = {}
    for v, j in replies.items():
        text = json.dumps(j, ensure_ascii=False)
        for m in list(WORDS.finditer(text)) + list(re.finditer(rf'\b{v}\b', text)):
            hits.setdefault(v, []).append(text[max(0, m.start() - 70): m.end() + 50])
    return hits


def report(name, d, runs, probes, truth, ix):
    """runs: {arm: {video: reply}} with arms main, M and F. probes: recall, recognise and forced answers."""
    total = {a: {v: float(P.scores(j).sum()) for v, j in r.items()} for a, r in runs.items()}
    e = d.copy()
    for a, t in total.items():
        e['run_' + a] = [t.get(v, np.nan) for v in e.index]
    out = {}
    if probes.get('forced'): out['forced_guess'] = forced(probes['forced']['guesses'], d)
    if probes.get('memory'): out['recall_question'] = {**remembered(probes['memory']['ids'], truth), 'says': probes['memory'].get('dataset_facts'), 'confidence': probes['memory'].get('recall_confidence')}
    if probes.get('recognise'): out['recognition'] = probes['recognise']
    full = e.dropna(subset=['run_main']).assign(gpt=lambda q: q.run_main)
    if len(full):
        out['near_matches'] = {k: near(s) for k, s in (('test', full[full.index.isin(d.index[:46])]), ('all', full)) if len(s) > 10}
    for arm, key in (('M', 'blurred_identifier'), ('F', 'last_three_frames')):
        t = e.iloc[:46]
        if arm in runs and t[['run_main', 'run_' + arm]].notna().all(axis=None):
            out[key] = paired(t, 'run_main', 'run_' + arm, ix)
        elif arm in runs:
            out[key] = dict(missing=[v for v in t.index if t.loc[v, ['run_main', 'run_' + arm]].isna().any()])
    items = [P.scores(j) for r in runs.values() for j in r.values()]
    raters = {v: np.array([[d.loc[v, f'{i}_{r}'] for i in P.ITEMS] for r in 'ABC'], float) for v in d.index}
    out['copied_rows'] = dict(runs=len(items), whole_numbers=int(sum(np.allclose(x, np.round(x)) for x in items)),
                              equal_to_one_rater=int(sum((raters[v] == P.scores(j)).all(1).any() for r in runs.values() for v, j in r.items())))
    out['mentions'] = mentions(runs.get('main', {}))
    p = {'1 forced guesses of the score': out.get('forced_guess', {}).get('p_score'), '2 forced guesses of the training status': out.get('forced_guess', {}).get('p_status'),
         '3 values it says it remembers': out.get('recall_question', {}).get('p'), '4 totals on the raters\' mean': out.get('near_matches', {}).get('all', {}).get('p'),
         '5 blurring lowers agreement': out.get('blurred_identifier', {}).get('p_lower')}
    out['tests'] = p; out['signs'] = [k for k, x in p.items() if x is not None and x < LEVEL]
    out['reading'] = 'sign of recall' if out['signs'] else 'no sign of recall'
    show(name, out)
    return out


def show(name, o):
    ci = lambda v: f"{v['value']:.2f} [{v['ci_low']:.2f}, {v['ci_high']:.2f}]"
    print(f'\n{name}: {o["reading"].upper()}')
    f = o.get('forced_guess', {})
    if 'spearman' in f: print(f"  forced guesses: Spearman {f['spearman']:.2f} (p {f['p_score']:.2f}), training status {100 * f['status_correct']:.0f}% right (p {f['p_status']:.2f})")
    q = o.get('recall_question')
    if q: print(f"  recall question: claims {q['values_claimed']} of {q['values_asked']} values, p {q['p']}; confidence: {q['confidence']}\n    says: {str(q['says'])[:500]}")
    for v, r in (o.get('recognition') or {}).items(): print(f'  recognition {v}: {json.dumps(r, ensure_ascii=False)[:500]}')
    for k, m in o.get('near_matches', {}).items(): print(f"  within half a point, {k}: {m['observed']}, {m['expected']:.1f} expected, p {m['p']:.2f}, at most {100 * m['largest_share_recalled']:.0f}% recalled")
    for k, lab in (('blurred_identifier', 'blurred'), ('last_three_frames', 'last three frames')):
        b = o.get(k)
        if b and 'missing' not in b:
            print(f"  {lab}: beyond count {ci(b['other.partial'])} against {ci(b['full_video.partial'])}, difference {ci(b['difference.partial'])}, p lower {b['p_lower']:.2f}; "
                  f"mean error {b['other.mae']['value']:.2f} against {b['full_video.mae']['value']:.2f}; r {b['other.r']['value']:.3f} against {b['full_video.r']['value']:.3f}; mean change {b['mean_abs_change']:.2f}, shift {b['mean_shift']:+.2f}")
        elif b: print(f"  {lab}: not complete, missing {b['missing']}")
    c = o['copied_rows']; print(f"  whole-number rows {c['whole_numbers']} of {c['runs']} runs, equal to a rater {c['equal_to_one_rater']}; mentions of card or training status: {sum(map(len, o['mentions'].values())) or 'none'}")
    for v, t in o['mentions'].items(): print(f'    {v}: ' + ' | '.join(t))
    print('  tests: ' + ', '.join(f"{k} {'not available' if v is None else f'p = {v:.3f}'}" for k, v in o['tests'].items()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('labels', type=Path); ap.add_argument('--results', type=Path)
    ap.add_argument('--out', type=Path, default=ROOT)
    a = ap.parse_args()
    d, js, train = P.prepare(a.labels, None)
    truth = pd.concat([d.iloc[:46][['grs', 'sutures', 'time']], train[['grs', 'sutures', 'time']]]).astype(float)
    assert len(truth) == 314 and truth.index.is_unique
    ix = P.indices()[:, :46]
    pick = lambda arm: {v: j for (k, v), j in js.items() if k == arm}
    gpt = report('GPT-6.3 Astra', d, dict(main=pick('main'), M=pick('M'), F=pick('F')), dict(forced=load(ROOT / 'outputs/addendum_P_forced_guess.json'), memory=load(ROOT / 'outputs/addendum_P_recall_question.json'),
                 recognise={f.stem.split('_')[-1]: load(f) for f in sorted((ROOT / 'outputs').glob('addendum_P_recognise_*.json'))}), truth, ix)
    b = gpt['blurred_identifier']
    assert abs(b['difference.partial']['value'] - .003) < 1e-3 and abs(b['mean_abs_change'] - .72) < .005, 'does not reproduce the released blurred run'
    out = {'note': 'Addendum J, leakage checks. Written before any Gemini output. See code/gemini_leakage.py.', 'level': LEVEL, 'gpt-6.3-astra': gpt}
    if a.results:
        runs = {}
        for (arm, v), j in replies(a.results).items():
            if arm != 'W':                                     # the 120-frame run is not part of these checks
                runs.setdefault({'V': 'main'}.get(arm, arm), {})[v] = j
        out['gemini-4-carbon'] = report('Gemini 4 Carbon', d, runs, answers(a.results), truth, ix)
    (a.out / 'results').mkdir(parents=True, exist_ok=True)
    (a.out / 'results' / 'gemini_leakage.json').write_text(json.dumps(out, indent=1, ensure_ascii=False) + '\n', encoding='utf-8')


if __name__ == '__main__':
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        main()
