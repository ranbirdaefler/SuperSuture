"""Addendum K: relative strengths and weaknesses (K1), and the verdicts of both models on the same moment (K2).

    python code/addendum_k.py /path/to/OSATS.xlsx [--quick]

The plan is plans/ADDENDUM_K_items_and_moments_plan.md. Its check "pooled correlation" is left out, because pooling the
standardised items is the same calculation as averaging over them. The part "after_review" was added after the results, when
a review of the text had asked whether the models are only harsher on certain steps. Writes results/addendum_k.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment
from threadpoolctl import threadpool_limits

sys.path.insert(0, str(Path(__file__).resolve().parent))
import paper_numbers as P
from gemini_replies import replies

ROOT = Path(__file__).resolve().parents[1]
ITEMS = P.ITEMS
QUICK = '--quick' in sys.argv
B = 500 if QUICK else 10000
SEED = 20261219
NAMES = {'respect': 'RESPECT', 'time_motion': 'MOTION', 'instrument': 'INSTRUMENT', 'suture': 'SUTURE', 'flow': 'FLOW',
         'knowledge': 'KNOWLEDGE', 'overall': 'PERFORMANCE', 'quality': 'FINAL_QUALITY'}
# Neutral words that say what a comment is about, not whether it is good or bad.
TOPICS = {
    'needle loading': r'\b(re-?load|load|re-?grasp|grasp|grip|re-?position|re-?orient|re-?clamp|clamp)\w*',
    'needle pass': r'\b(bites?|entry|entries|enters?|entering|exits?|exiting|drives?|driven|driving|pass|passes|passed|passing|arc|curv\w*|punctur\w*|penetrat\w*)\b',
    'knot': r'\b(knot|throw|wrap|square)\w*|\b(tie|ties|tied|tying)\b',
    'thread': r'\b(thread|strand|tail|loop|slack|tension|pull)\w*',
    'cutting': r'\b(cuts?|cutting|trim\w*|scissor\w*|snip\w*)\b',
    'tissue and forceps': r'\b(tissue|edge|margin|forceps|evert|eversion|skin)\w*',
    'pausing': r'\b(paus|hesita|idle|wait|stop|halt|stall|rhythm|pace|transition)\w*',
    'final look': r'\b(spacing|spaced|parallel|symmetr|align|uniform|final|finish|result|complet)\w*',
}
STEPS = ('needle loading', 'needle pass', 'knot', 'cutting')       # the topics that name a step of the procedure


# ---------------------------------------------------------------- shared

def groups_of(d):
    """0 official test, 1 and 2 the two rounds of the replication videos (Addendum I)."""
    r = pd.read_csv(ROOT / 'predictions' / 'rounds.csv', dtype={'video': str}).drop_duplicates('video').set_index('video')['round']
    return np.array([0 if v not in r.index else int(r[v]) for v in d.index])


def resamples(group):
    """Row numbers of the videos for the original sample (first row) and B resamples of students within groups."""
    g = np.random.default_rng(SEED); student_group = group[::2]
    parts = [np.where(student_group == k)[0] for k in np.unique(student_group)]
    pick = np.vstack([np.concatenate(parts), np.concatenate([p[g.integers(0, len(p), (B, len(p)))] for p in parts], axis=1)])
    return pick, (pick[:, :, None] * 2 + [0, 1]).reshape(B + 1, -1)


def summary(v, level=.95):
    v = np.asarray(v, float); a = 100 * (1 - level) / 2
    lo, hi = np.nanpercentile(v[1:], [a, 100 - a])
    return dict(value=float(v[0]), ci_low=float(lo), ci_high=float(hi))


# ---------------------------------------------------------------- K1

def unit(r):
    """Ranks scaled to -1 to 1."""
    n = r.shape[1]; return 2 * (r - 1) / (n - 1) - 1


def deviations(x, use=None):
    """Each item minus the mean of the items of that video. Rounded, so that equal differences count as ties."""
    x = x if use is None else x[..., use]
    return np.round(x - x.mean(-1, keepdims=True), 9)


def design(cov, ranked, powers):
    """Intercept, plain columns, and powers of the ranked (or standardised) columns."""
    plain, graded = cov
    if ranked:
        u = unit(P.rank(graded))
    else:
        u = (graded - graded.mean(1, keepdims=True)) / graded.std(1, keepdims=True)
    return np.concatenate([np.ones_like(plain[:, :, :1]), plain] + [u ** p for p in range(1, powers + 1)], axis=2)


def residuals(y, Z):
    return y - Z @ (np.linalg.pinv(Z) @ y)


def column_corr(a, b):
    a = a - a.mean(1, keepdims=True); b = b - b.mean(1, keepdims=True)
    u, v = (a * a).sum(1), (b * b).sum(1); n = a.shape[1]
    return np.where((u > 1e-9 * n) & (v > 1e-9 * n), (a * b).sum(1) / np.sqrt(np.maximum(u * v, 1e-300)), np.nan)


def agreement(target, sources, cov, ix, ranked=True, powers=2, use=None):
    """Profile agreement of every source with the target for every resample. target n x 8, sources {name: n x 8}."""
    names = list(sources); out = {k: [] for k in names}; per_item = {k: [] for k in names}
    ty = deviations(target, use); sy = [deviations(sources[k], use) for k in names]; k8 = ty.shape[1]
    allv = np.concatenate([ty] + sy, axis=1)
    for i in range(0, len(ix), 250):
        q = ix[i:i + 250]; y = allv[q]; y = P.rank(y) if ranked else y
        e = residuals(y, design((cov[0][q], cov[1][q]), ranked, powers))
        for j, k in enumerate(names):
            a, b = e[:, :, :k8], e[:, :, k8 * (j + 1):k8 * (j + 2)]
            c = column_corr(a, b); per_item[k].append(c); out[k].append(np.nanmean(c, axis=1))
    return {k: np.concatenate(v) for k, v in out.items()}, {k: np.concatenate(v) for k, v in per_item.items()}


def permutation(target, source, cov, group, powers=2):
    """One-sided p: residual profiles (all items, both videos) exchanged between students within groups."""
    n = len(target); one = np.arange(n)[None]
    Z = design((cov[0][one], cov[1][one]), True, powers)[0]; H = Z @ np.linalg.pinv(Z)
    e = lambda x: (lambda r: r - H @ r)(P.rank(deviations(x)[None])[0])
    t, s = e(target), e(source); g = np.random.default_rng(SEED); sg = group[::2]
    parts = [np.where(sg == k)[0] for k in np.unique(sg)]; order = np.empty((B, len(sg)), int)
    for p in parts:
        order[:, p] = p[np.argsort(g.random((B, len(p))), axis=1)]
    rows = (order[:, :, None] * 2 + [0, 1]).reshape(B, -1)
    stat = lambda r: ((r * t).sum(-2) / np.sqrt((r * r).sum(-2) * (t * t).sum(0))).mean(-1)
    null = np.concatenate([stat((lambda r: r - H @ r)(s[rows[i:i + 250]])) for i in range(0, B, 250)])
    return float((1 + (null >= stat(s) - 1e-12).sum()) / (B + 1)), float(null.mean()), float(null.std())


def simple(a_raters, sources, ix):
    """The measure of Addendum A: pooled correlation of doubly centred items with the mean of two raters, over three choices."""
    def dev(x):
        h = x - x.mean(2, keepdims=True); return (h - h.mean(1, keepdims=True)).reshape(len(x), -1)
    out = {k: [] for k in list(sources) + ['one rater']}
    for i in range(0, len(ix), 250):
        q = ix[i:i + 250]; r = a_raters[q]                       # resamples x videos x raters x items
        pairs = [(r[:, :, j - 2] + r[:, :, j - 1]) / 2 for j in range(3)]
        for k, x in sources.items():
            out[k].append(np.mean([column_corr(dev(x[q]), dev(p)) for p in pairs], axis=0))
        out['one rater'].append(np.mean([column_corr(dev(r[:, :, j]), dev(pairs[j])) for j in range(3)], axis=0))
    return {k: np.concatenate(v) for k, v in out.items()}


def weakest(target, sources, cov, ix, powers=2):
    """The item in which a source falls furthest below expectation, looked up in the raters' scores."""
    names = list(sources); allv = np.concatenate([deviations(target)] + [deviations(sources[k]) for k in names], axis=1)
    out = {k: ([], []) for k in names}
    for i in range(0, len(ix), 250):
        q = ix[i:i + 250]; e = residuals(allv[q], design((cov[0][q], cov[1][q]), False, powers)); t = e[:, :, :8]
        low = np.argsort(np.argsort(t / t.std(1, keepdims=True), axis=2), axis=2) < 2
        for j, k in enumerate(names):
            s = e[:, :, 8 * (j + 1):8 * (j + 2)]; pick = np.argmin(s / s.std(1, keepdims=True), axis=2)[..., None]
            out[k][0].append(np.take_along_axis(t, pick, 2)[..., 0].mean(1)); out[k][1].append(np.take_along_axis(low, pick, 2)[..., 0].mean(1))
    return {k: tuple(np.concatenate(x) for x in v) for k, v in out.items()}


def items_part(d, js, gem, train):
    group = groups_of(d); n = len(d)
    raters = np.stack([d[[f'{i}_{r}' for i in ITEMS]].to_numpy(float) for r in 'ABC'], axis=1)      # videos x raters x items
    sp = pd.read_csv(ROOT / 'predictions' / 'surgpico_items.csv', dtype={'video': str})
    rounds = pd.read_csv(ROOT / 'predictions' / 'surgpico_items_rounds.csv', dtype={'video': str})
    table = lambda x: x.pivot(index='video', columns='item', values='expected_level')[ITEMS]
    one = pd.concat([table(sp[sp.seed == 0]), table(rounds)]); three = pd.concat([table(sp.groupby(['video', 'item'], as_index=False).expected_level.mean()), table(rounds)])
    models = {'gpt': np.stack([P.scores(js['main', v]) for v in d.index]), 'gemini': np.stack([P.scores(gem['V', v]) for v in d.index]),
              'surgpico': one.loc[d.index].to_numpy(float)}
    count, status = d.sutures.to_numpy(float), d.time.to_numpy(float)
    y = raters.mean(1); totals = {k: x.sum(1) for k, x in models.items()}
    plain = np.c_[status, group == 1, group == 2].astype(float)
    cov = lambda extra=(), t=y.sum(1): (plain, np.round(np.c_[count, t, totals['gpt'], totals['gemini'], totals['surgpico']] if not len(extra) else np.c_[count, t, totals['gpt'], totals['gemini'], totals['surgpico'], extra], 9))

    # controls that know the level of a performance and nothing else
    own = set(d.index); rest = train[~train.index.isin(own)]
    ry = np.stack([rest[[f'{i}_{r}' for i in ITEMS]].to_numpy(float) for r in 'ABC'], axis=1).mean(1)
    X = lambda q: np.c_[np.ones(len(q)), q.sutures, q.time]
    controls = {'counting baseline': X(d) @ np.linalg.lstsq(X(rest).astype(float), ry, rcond=None)[0]}
    # what a rater would typically give for each item at this overall score, learned from the 188 videos outside our sets
    powers_of = lambda v: np.stack([(v - 24) ** q / 10. ** q for q in range(4)], 1); typical = np.linalg.lstsq(powers_of(ry.sum(1)), ry, rcond=None)[0]
    for k in models:
        slope, start = np.polyfit(totals[k], y.sum(1), 1); controls[k + ' total only'] = powers_of(start + slope * totals[k]) @ typical
    assert (d.student.to_numpy()[::2] == d.student.to_numpy()[1::2]).all() and len(rest) == 188
    pick, ix = resamples(group); sources = {**models, **controls}; out = {}

    # is the measure clean?
    powers = 2; clean, _ = agreement(y, sources, cov(), ix[:1], powers=2); out['controls'] = {'squared': {k: float(clean[k][0]) for k in controls}}
    if max(abs(clean[k][0]) for k in controls) > .05:
        powers = 3; clean, _ = agreement(y, sources, cov(), ix[:1], powers=3); out['controls']['cubic'] = {k: float(clean[k][0]) for k in controls}
    out['powers_used'] = powers; out['clean'] = bool(max(abs(clean[k][0]) for k in controls) <= .05)

    def compare(target, src, covariates, rows, label, **kw):
        v, items = agreement(target, src, covariates, rows, **{'powers': powers, **kw}); r = {k: summary(x) for k, x in v.items()}
        for k in ('gpt', 'gemini'):
            for ref in ('surgpico', 'xaqa'):
                if k in v and ref in v:
                    r[f'{k}_minus_{ref}'] = {**summary(v[k] - v[ref]), **{q + '_975': w for q, w in summary(v[k] - v[ref], .975).items() if q != 'value'}}
        if 'gpt' in v and 'gemini' in v: r['gpt_minus_gemini'] = summary(v['gpt'] - v['gemini'])
        if label == 'main': r['items'] = {k: {i: summary(x[:, j]) for j, i in enumerate(ITEMS)} for k, x in items.items()}
        out[label] = r; return v

    compare(y, sources, cov(), ix, 'main')
    p = {k: permutation(y, models[k], cov(), group, powers) for k in models}
    order = sorted(('gpt', 'gemini'), key=lambda k: p[k][0]); first = min(1, 2 * p[order[0]][0]); holm = {order[0]: first, order[1]: max(first, p[order[1]][0])}
    out['permutation'] = {k: dict(p=v[0], null_mean=v[1], null_sd=v[2], **({'holm': holm[k]} if k in holm else {})) for k, v in p.items()}

    # human reference, like for like
    acc = {}
    for j in range(3):
        two = (raters[:, j - 1] + raters[:, j - 2]) / 2
        v, _ = agreement(two, {**models, 'one rater': raters[:, j]}, cov(raters[:, j].sum(1)), ix, powers=powers)
        for k, x in v.items(): acc.setdefault(k, []).append(x)
    acc = {k: np.mean(v, axis=0) for k, v in acc.items()}
    out['like_for_like'] = {k: summary(v) for k, v in acc.items()} | {f'{k}_minus_one_rater': summary(acc[k] - acc['one rater']) for k in models}

    # official test and replication videos
    for label, mask in (('test', group == 0), ('replication', group > 0)):
        g = group[mask]; rows = np.where(mask)[0]; _, jx = resamples(g); keep = plain[:, 1:][:, [bool(len(np.unique(plain[mask, q])) > 1) for q in (1, 2)]] if label == 'replication' else np.empty((n, 0))
        keep = keep[:, :1] if keep.shape[1] else keep
        c = (np.c_[status, keep], cov()[1]); compare(y, sources, c, rows[jx], label)

    s = simple(raters, sources, ix); out['simple'] = {k: summary(v) for k, v in s.items()}

    w = weakest(y, models, cov(), ix, powers); out['one_weakness'] = {k: dict(points_below=summary(v[0]), among_two_lowest=summary(v[1])) for k, v in w.items()}
    for k in ('gpt', 'gemini'): out['one_weakness'][k + '_minus_surgpico'] = dict(points_below=summary(w[k][0] - w['surgpico'][0]), among_two_lowest=summary(w[k][1] - w['surgpico'][1]))
    acc = {}
    for j in range(3):
        two = (raters[:, j - 1] + raters[:, j - 2]) / 2
        for k, v in weakest(two, {**models, 'one rater': raters[:, j]}, cov(raters[:, j].sum(1)), ix, powers).items(): acc.setdefault(k, []).append(v)
    out['one_weakness_like_for_like'] = {k: dict(points_below=summary(np.mean([x[0] for x in v], 0)), among_two_lowest=summary(np.mean([x[1] for x in v], 0))) for k, v in acc.items()}

    # robustness
    cut = np.minimum(raters, 4).mean(1); half = {k: np.round(2 * x) / 2 for k, x in sources.items()}; six = [i for i, k in enumerate(ITEMS) if k not in ('PERFORMANCE', 'KNOWLEDGE')]
    rob = {}
    for label, args, kw in (('values instead of ranks', (y, sources, cov()), dict(ranked=False)),
                            ('six items', (y, sources, cov()), dict(use=six)), ('raters cut at 4', (cut, sources, cov(t=cut.sum(1))), {}),
                            ('half points', (y, half, cov()), {}), ('three-seed mean', (y, {**sources, 'surgpico': three.loc[d.index].to_numpy(float)}, cov()), {}),
                            ('linear terms only', (y, sources, cov()), dict(powers=1)), ('cubic terms', (y, sources, cov()), dict(powers=3))):
        compare(*args, ix, label, **kw); rob[label] = out.pop(label)
    xq = pd.read_csv(ROOT / 'predictions' / 'xaqa_items.csv', dtype={'video': str}).pivot(index='video', columns='item', values='score')[ITEMS]
    t = np.where(group == 0)[0]; xa = np.full((n, 8), np.nan); xa[t] = xq.loc[d.index[t]].to_numpy(float); _, jx = resamples(group[t])
    compare(y, {**models, 'xaqa': xa}, (status[:, None], np.c_[cov()[1], np.nan_to_num(xa.sum(1))]), t[jx], 'x'); rob['X-AQA-9B, test videos'] = out.pop('x'); out['robustness'] = rob
    return out


# ---------------------------------------------------------------- K2

def comments(d, js, gem, longest=30.):
    rows = []
    for v in d.index:
        T = float(d.loc[v, 'T'])
        for m, j in (('gpt', js['main', v]), ('gemini', gem['V', v])):
            seen = {k: 0 for k in TOPICS}
            for o in sorted(j['observations'], key=lambda o: (float(o['t_start']), float(o['t_end']))):
                s, e = float(o['t_start']), float(o['t_end']); text = o['finding'].lower()
                f = {k: bool(re.search(p, text)) for k, p in TOPICS.items()}; nth = {}
                for k in TOPICS:
                    if f[k]: seen[k] += 1; nth[k] = seen[k]
                rows.append(dict(model=m, video=v, s=s, e=e, T=T, item=o['item'], neg=float(o['valence'] == 'negative'), topics=f, nth=nth,
                                 fifth=min(4, max(0, int(5 * (s + e) / 2 / T)))))
    x = pd.DataFrame(rows); x['student'] = d.student.reindex(x.video).to_numpy(); x['status'] = d.time.reindex(x.video).to_numpy(float); x['count'] = d.sutures.reindex(x.video).to_numpy(float)
    return x[x.e - x.s <= longest].reset_index(drop=True)


def habits(x):
    """Chance that this model criticises such a comment, from its comments on other students (ridge logistic regression)."""
    z = (x['count'] - x['count'].mean()) / x['count'].std()
    X = np.c_[np.stack([x['item'] == i for i in ITEMS], 1), np.stack([[t[k] for t in x.topics] for k in TOPICS], 1),
              np.stack([[n.get(k) == q for n in x.nth] for k in TOPICS for q in (1, 2)], 1), np.stack([x.fifth == q for q in range(5)], 1), x.status, z].astype(float)
    y = x.neg.to_numpy(); out = np.empty(len(x)); who = x.student.to_numpy()
    for s in np.unique(who):
        tr = who != s; A = np.c_[np.ones(tr.sum()), X[tr]]; w = np.zeros(A.shape[1]); pen = np.r_[0, np.ones(X.shape[1])]
        for _ in range(50):
            p = 1 / (1 + np.exp(-A @ w)); step = np.linalg.solve((A.T * (p * (1 - p))) @ A + np.diag(pen), A.T @ (y[tr] - p) - pen * w); w += step
            if np.abs(step).max() < 1e-8: break
        out[~tr] = 1 / (1 + np.exp(-np.c_[np.ones((~tr).sum()), X[~tr]] @ w))
    return out


def match(a, b, share=.5, mid=None, one_to_one=True, wrap=None):
    """Pairs of windows that overlap by at least `share` of the shorter one. a, b: arrays of start and end.

    With `wrap`, the part of a window b beyond this time counts at the beginning of the recording."""
    if not len(a) or not len(b): return np.empty((0, 2), int)
    overlap = lambda b: np.minimum(a[:, None, 1], b[None, :, 1]) - np.maximum(a[:, None, 0], b[None, :, 0])
    o = overlap(b) if wrap is None else np.maximum(overlap(b), 0) + np.maximum(overlap(b - wrap), 0)
    short = np.minimum((a[:, 1] - a[:, 0])[:, None], (b[:, 1] - b[:, 0])[None])
    ok = (o > 0) & (o >= share * short - 1e-9)
    if mid is not None: ok &= np.abs(a.mean(1)[:, None] - b.mean(1)[None]) <= mid
    if not one_to_one: return np.argwhere(ok)
    i, j = linear_sum_assignment(-np.where(ok, o, 0)); keep = ok[i, j]; return np.c_[i[keep], j[keep]]


class Moments:
    def __init__(self, d, x, group):
        self.d, self.group = d, group; self.x = {m: q.reset_index(drop=True) for m, q in x.groupby('model')}
        for q in self.x.values(): q['habit'] = habits(q)
        self.by = {m: {v: q.index[q.video == v].to_numpy() for v in d.index} for m, q in self.x.items()}
        self.win = {m: q[['s', 'e']].to_numpy(float) for m, q in self.x.items()}
        c, t, st = d.sutures.to_numpy(float), d.time.to_numpy(), d.student.to_numpy(); self.partners = {}
        for i, v in enumerate(d.index):
            w = np.where((t == t[i]) & (group == group[i]) & (st != st[i]))[0]
            self.partners[v] = [d.index[k] for k in sorted(w, key=lambda k: (abs(c[k] - c[i]), d.index[k]))[:5]]

    def pairs(self, kind, rng=None, longest=None, **kw):
        """Rows: index of the GPT comment, index of the Gemini comment, number of the level (video or video and partner)."""
        out = []; level = 0
        for v in self.d.index:
            ia = self.by['gpt'][v]; T = float(self.d.loc[v, 'T'])
            for w in ([v] if kind != 'other' else self.partners[v]):
                ib = self.by['gemini'][w]; b = self.win['gemini'][ib].copy(); a = self.win['gpt'][ia]
                if kind == 'other': b *= T / float(self.d.loc[w, 'T'])
                if kind == 'shift':
                    b += rng.uniform(.2, .8) * T; b -= (b[:, :1] >= T) * T
                ja, jb = ia, ib
                if longest is not None:
                    ka, kb = a[:, 1] - a[:, 0] <= longest, b[:, 1] - b[:, 0] <= longest; a, b, ja, jb = a[ka], b[kb], ia[ka], ib[kb]
                m = match(a, b, **kw, wrap=T if kind == 'shift' else None)
                if len(m): out.append(np.c_[ja[m[:, 0]], jb[m[:, 1]], np.full(len(m), level)])
                level += 1
        return np.concatenate(out)

    def difference(self, p, weights, strict=True, mask=None, share=None):
        """Coefficient of 'GPT-6.3 criticised' for every row of student weights, in percentage points. share: weight of each pair."""
        g, h = self.x['gpt'], self.x['gemini']; p = p if mask is None else p[mask(p)]; share = np.ones(len(p)) if share is None else share
        y = h.neg.to_numpy()[p[:, 1]]; X = [g.neg.to_numpy()[p[:, 0]]]
        if strict: X += [g.habit.to_numpy()[p[:, 0]], h.habit.to_numpy()[p[:, 1]]]
        M = np.c_[np.stack(X, 1), y]; _, lev = np.unique(p[:, 2], return_inverse=True)
        means = np.stack([np.bincount(lev, share * M[:, k]) for k in range(M.shape[1])], 1) / np.bincount(lev, share)[:, None]; M = M - means[lev]
        st = pd.Categorical(g.student.to_numpy()[p[:, 0]], categories=self.d.student.to_numpy()[::2]).codes; k = M.shape[1]
        cross = np.zeros((len(self.d) // 2, k * k)); np.add.at(cross, st, share[:, None] * (M[:, :, None] * M[:, None, :]).reshape(len(M), -1))
        S = (weights @ cross).reshape(-1, k, k); return 100 * np.linalg.solve(S[:, :-1, :-1], S[:, :-1, -1:])[:, 0, 0]

    def other_moments(self, real, same_item=False, away=5.):
        """Real pairs whose two comments mention the same step, and GPT-6.3's comment with all of Gemini's comments on this
        step at other moments of the same video (at least `away` seconds from it, weights adding up to one)."""
        step = {m: np.array([[t[k] for k in STEPS] for t in q.topics]) for m, q in self.x.items()}; item = self.x['gemini']['item'].to_numpy(); video = self.x['gpt'].video.to_numpy()
        kept, others, share = [], [], []
        for i, j, level in real:
            c = self.by['gemini'][video[i]]; a, b = self.win['gpt'][i], self.win['gemini'][c]
            common = step['gpt'][i] & step['gemini'][j]          # the steps that both comments of the pair mention
            if not common.any(): continue
            same = (step['gemini'][c] & common).any(1) & (item[c] == item[j] if same_item else True)
            q = c[same & (np.maximum(b[:, 0] - a[1], a[0] - b[:, 1]) >= away)]
            if len(q): kept.append((i, j, level)); others += [(i, k, level) for k in q]; share += [1 / len(q)] * len(q)
        return np.array(kept), np.array(others), np.array(share)

    def plain(self, p, weights):
        g, h = self.x['gpt'], self.x['gemini']; a, b = g.neg.to_numpy()[p[:, 0]], h.neg.to_numpy()[p[:, 1]]
        same = (g['item'].to_numpy()[p[:, 0]] == h['item'].to_numpy()[p[:, 1]]).astype(float)
        st = pd.Categorical(g.student.to_numpy()[p[:, 0]], categories=self.d.student.to_numpy()[::2]).codes; n = len(self.d) // 2
        s = lambda v: weights @ np.bincount(st, v, n)
        return dict(critical_where_criticised=100 * s(a * b) / s(a), critical_where_praised=100 * s((1 - a) * b) / s(1 - a), same_sign=100 * s((a == b) * 1.) / s(np.ones(len(a))), same_item=100 * s(same) / s(np.ones(len(a))))


def moments_part(d, js, gem):
    group = groups_of(d); x = comments(d, js, gem); M = Moments(d, x, group); pick, _ = resamples(group); n = len(d) // 2
    W = np.stack([np.bincount(r, minlength=n) for r in pick]).astype(float); out = {}
    out['comments'] = {m: dict(used=len(q), with_a_topic=float(np.mean([any(t.values()) for t in q.topics])), critical=float(q.neg.mean()),
                               habit_auc=float((lambda s, y: (pd.Series(s).rank()[y == 1].sum() - (y == 1).sum() * ((y == 1).sum() + 1) / 2) / ((y == 1).sum() * (y == 0).sum()))(q.habit.to_numpy(), q.neg.to_numpy()))) for m, q in M.x.items()}
    real, other = M.pairs('same'), M.pairs('other')
    out['pairs'] = dict(real=len(real), control=len(other), gpt_comments_with_partner=len(real) / len(M.x['gpt']), gemini_comments_with_partner=len(real) / len(M.x['gemini']))
    a, b = M.difference(real, W), M.difference(other, W)
    out['main'] = dict(real=summary(a), control=summary(b), real_minus_control=summary(a - b))
    sa, sb = M.difference(real, W, strict=False), M.difference(other, W, strict=False); out['within_videos_only'] = dict(real=summary(sa), control=summary(sb), real_minus_control=summary(sa - sb))
    pr, po = M.plain(real, W), M.plain(other, W); out['plain'] = {k: dict(real=summary(pr[k]), control=summary(po[k]), real_minus_control=summary(pr[k] - po[k])) for k in pr}
    rng = np.random.default_rng(SEED); sh = [M.pairs('shift', rng) for _ in range(20 if QUICK else 200)]
    out['shifted'] = dict(strict_mean=float(np.mean([M.difference(p, W[:1])[0] for p in sh])), strict_sd=float(np.std([M.difference(p, W[:1])[0] for p in sh])),
                          within_videos_mean=float(np.mean([M.difference(p, W[:1], strict=False)[0] for p in sh])), same_item_mean=float(np.mean([M.plain(p, W[:1])['same_item'][0] for p in sh])), pairs_mean=float(np.mean([len(p) for p in sh])))
    checks = {}
    for label, kw in (('midpoints within 3 seconds', dict(mid=3.)), ('any overlap', dict(share=0.)), ('comments up to 15 seconds', dict(longest=15.)), ('all pairs', dict(one_to_one=False))):
        r, o = M.pairs('same', **kw), M.pairs('other', **kw); u, v = M.difference(r, W), M.difference(o, W); checks[label] = dict(pairs=len(r), real=summary(u), control=summary(v), real_minus_control=summary(u - v))
    gi, hi = M.x['gpt']['item'].to_numpy(), M.x['gemini']['item'].to_numpy()
    for label, f in (('same item', lambda p: gi[p[:, 0]] == hi[p[:, 1]]), ('different items', lambda p: gi[p[:, 0]] != hi[p[:, 1]])):
        u, v = M.difference(real, W, mask=f), M.difference(other, W, mask=f); checks[label] = dict(pairs=int(f(real).sum()), real=summary(u), control=summary(v), real_minus_control=summary(u - v))
    for label, k in (('test videos', group[::2] == 0), ('replication videos', group[::2] > 0)):
        u, v = M.difference(real, W * k), M.difference(other, W * k); inside = set(d.index[np.repeat(k, 2)])
        checks[label] = dict(pairs=sum(v in inside for v in M.x['gpt'].video.to_numpy()[real[:, 0]]), real=summary(u), control=summary(v), real_minus_control=summary(u - v))
    out['checks'] = checks; out['after_review'] = after_review(M, real, other, W); return out


def after_review(M, real, other, W):
    """Not planned. Other moments of the same step in the same video, and an interval that lets a student leave in both roles."""
    out = {}; student = {m: q.student.to_numpy() for m, q in M.x.items()}; neg = {m: q.neg.to_numpy() for m, q in M.x.items()}
    for label, same_item in (('same step', False), ('same step and item', True)):
        kept, others, share = M.other_moments(real, same_item); u, v = M.difference(kept, W), M.difference(others, W, share=share)
        critical = lambda p, w, z: float(100 * np.average(neg['gemini'][p[:, 1]][neg['gpt'][p[:, 0]] == z], weights=w[neg['gpt'][p[:, 0]] == z]))
        out[label] = dict(pairs=len(kept), pairs_other_moments=len(others), same_moment=summary(u), other_moments=summary(v), same_minus_other=summary(u - v),
                          critical_same_moment=[critical(kept, np.ones(len(kept)), z) for z in (1, 0)], critical_other_moments=[critical(others, share, z) for z in (1, 0)])
    one = W[:1]; full = M.difference(real, one)[0] - M.difference(other, one)[0]; left = []
    for s in np.unique(student['gpt']):
        a, b = real[student['gpt'][real[:, 0]] != s], other[(student['gpt'][other[:, 0]] != s) & (student['gemini'][other[:, 1]] != s)]
        left.append(M.difference(a, one)[0] - M.difference(b, one)[0])
    left = np.array(left); n = len(left); se = float(np.sqrt((n - 1) / n * ((left - left.mean()) ** 2).sum()))
    out['leaving out one student in both roles'] = dict(value=float(full), ci_low=float(full - 1.959964 * se), ci_high=float(full + 1.959964 * se), standard_error=se, lowest=float(left.min()), highest=float(left.max()))
    return out


def main():
    d, js, train = P.prepare(sys.argv[1], None); gem = replies(ROOT / 'outputs_gemini')
    out = {'plan': 'plans/ADDENDUM_K_items_and_moments_plan.md', 'resamples': B, 'items': items_part(d, js, gem, train), 'moments': moments_part(d, js, gem)}
    out = json.loads(json.dumps(out), parse_float=lambda x: round(float(x), 10), parse_constant=lambda x: None)        # the last digits depend on the processor
    if not QUICK: (ROOT / 'results' / 'addendum_k.json').write_text(json.dumps(out, indent=1) + '\n')
    print(json.dumps(out, indent=1))


if __name__ == '__main__':
    with threadpool_limits(1), np.errstate(divide='ignore', invalid='ignore'):
        main()
