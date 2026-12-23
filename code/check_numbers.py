"""Compares the numbers printed in the paper with the files in results/.

    python code/check_numbers.py

1  Every value with an interval, "0.38 [0.19, 0.55]", in the paper and in the extended analyses must be a row of some result
   file, rounded as printed.
2  The numbers in running text and in the tables without intervals are rebuilt from named rows and must stand in the paper
   and in the extended analyses word for word.
No label file is needed. The script ends with an error if a number does not match.
"""
import json, re, sys
from decimal import ROUND_HALF_EVEN, Decimal
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / 'paper' / 'Daefler_video_native_models_suturing.tex'
EXTENDED = ROOT / 'paper' / 'Extended_analyses.tex'
ITEMS = 'RESPECT MOTION INSTRUMENT SUTURE FLOW KNOWLEDGE PERFORMANCE FINAL_QUALITY'.split()
read = lambda name: json.loads((ROOT / 'results' / name).read_text(encoding='utf-8'))


def plain(t):
    """TeX source as running text."""
    t = re.sub(r'(?<!\\)%.*', '', t)
    t = re.sub(r'\\(?:cite|label)\{[^}]*\}', '', t)
    t = re.sub(r'\\(?:eq)?ref\{[^}]*\}', '#', t)
    for a, b in (('$-$', '-'), ('$+$', '+'), ('\\,', ' '), ('~', ' '), ('$', ''), ('\\pm', '±'), ('\\times', '×'), ('\\%', '%'), ('\\le ', '≤ '), ('\\hat ', ''),
                 ('\\&', '&'), ('--', '–'), ('``', '“'), ("''", '”'), ('\\quad', ' '), ('\\ ', ' ')):
        t = t.replace(a, b)
    for _ in range(3):
        t = re.sub(r'\\(?:textbf|emph|textit|texttt|text)\{([^{}]*)\}', r'\1', t)
    return re.sub(r'\s+', ' ', t)


def rows(x):
    """All (value, low, high) in a result file, also with the signs turned round (B minus A for A minus B)."""
    if isinstance(x, dict):
        if isinstance(x.get('value'), (int, float)) and isinstance(x.get('ci_low'), (int, float)):
            v = (x['value'], x['ci_low'], x['ci_high']); yield v; yield (-v[0], -v[2], -v[1])
            if isinstance(x.get('ci972_low'), (int, float)):
                yield (x['value'], x['ci972_low'], x['ci972_high'])
        if isinstance(x.get('median'), (int, float)) and 'p2_5' in x:
            yield (x['median'], x['p2_5'], x['p97_5'])
        for v in x.values():
            yield from rows(v)


class Number(float):
    """Rounds the decimal number, so that 0.475 and 1.125 become 0.48 and 1.12 whatever their last binary digit."""
    def __format__(self, spec):
        digits = int(re.search(r'\.(\d+)f', spec).group(1))
        d = Decimal(repr(round(float(self), 9))).quantize(Decimal(1).scaleb(-digits), ROUND_HALF_EVEN)
        return format(abs(d) if d == 0 and '+' not in spec else d, spec)


def show(v, digits):
    return format(Number(v), f'.{digits}f')


def intervals(name, t, known):
    t = re.sub(r'\\iv\{([^}]*)\}\{([^}]*)\}\{([^}]*)\}', r' \1 [\2, \3] ', t)
    found = re.findall(r'(?<![\d.])([-+]?\d+(?:\.\d+)?)%? \[([-+]?\d+(?:\.\d+)?),? (?:to )?([-+]?\d+(?:\.\d+)?)\]', t)
    bad = []
    for f in found:
        digits = [len(x.split('.')[1]) if '.' in x else 0 for x in f]
        if tuple(x.lstrip('+') for x in f) not in {tuple(show(v * k, d) for v, d in zip(r, digits)) for r in known for k in ((1, 100) if digits[0] <= 1 else (1,))}:
            bad.append(f)
    print(f'{name}: {len(found)} values with intervals, {len(bad)} not found in results/', *bad, sep='\n   ' if bad else ' ')
    return len(bad)


def claims():
    """(sentence with the numbers left open, numbers)"""
    G, M, A, L, S, I, X, T, C, O, D, E, R = (read(n + '.json') for n in ('paper_numbers', 'gemini_paper_numbers', 'gemini_arm', 'gemini_leakage', 'sota_arm', 'sota_126',
                                             'matched_126', 'trained_extras', 'ceilings', 'open_arm', 'addendum_g', 'gemini_extra', 'recall_check'))
    g = lambda k: G[k]['value']; m = lambda k: M[k]['value']; v = lambda k: A['V'][k]['value']; s = lambda k: S[k]['value']; x = lambda k: X[k]['value']; i = lambda k: I[k]['value']
    ci = lambda r: (r['value'], r['ci_low'], r['ci_high'])
    runs = lambda k, q: (T['tsn'][k][q]['mean'], T['tsn'][k][q]['sd'])
    both = lambda a, b: a if f'{a:.2f}' == f'{b:.2f}' else (_ for _ in ()).throw(AssertionError(f'the models differ: {a}, {b}'))
    other_ways = [q[k]['value'] for q in (G, M) for k in ('all.flex', 'all.cells', 'strata.dynamic')]
    more_removed = [q[k]['value'] for q in (G, M) for k in ('all.counts', 'motion.partial')]
    leak = {n: L[k] for n, k in (('g', 'gpt-6.3-astra'), ('m', 'gemini-4-carbon'))}
    whole = X['whole_number_replies_gemini']; near = read('near_matches.json')
    K = read('addendum_k.json'); like, moment = K['items']['like_for_like'], K['moments']; plain_k = moment['plain']
    pc = lambda q, w: plain_k['critical_where_' + q][w]['value']
    versions = [moment['within_videos_only']] + list(moment['checks'].values())
    assert len(versions) == 9
    outputs = lambda folder, pattern: [json.loads(f.read_bytes()) for f in sorted((ROOT / folder).glob(pattern))]
    same_score = sum(len({float(j['osats'][k]['score']) for k in ITEMS}) == 1 for j in (o['parsed'] for o in outputs('outputs_open', '*.json')))
    main = {f.stem.split('_')[2]: json.loads(f.read_bytes()) for f in (ROOT / 'outputs_gemini').glob('G_V_*.json')}
    quoted = sum(re.search(rf'\b{k}\b', json.dumps(j)) is not None for k, j in main.items())
    out = [
        # abstract
        ("scores correlated with the human raters' at {:.2f}, the same as the best published model, and Gemini's at {:.2f}", both(g('test.gpt.r'), g('source.pra.r')), v('gemini.test.r')),
        ('had been trained reached {:.2f} without seeing a video', g('test.status_count.r')),
        ('it was {:.2f} for both models and {:.2f} for the linear regression', both(g('all.gpt.partial'), v('gemini.partial')), g('all.status_count.partial')),
        # results
        ("correlated with the raters' at {:.2f}, the same as those of the best published model", both(g('test.gpt.r'), g('source.pra.r'))), ("Gemini's at {:.2f}", v('gemini.test.r')),
        ('number of completed stitches and reached {:.2f}. The second also uses whether the student had been trained and reached {:.2f}', g('test.count.r'), g('test.status_count.r')),
        ('each reached a BCC of {:.2f}, against {:.2f} for the linear regression baseline', both(g('all.gpt.partial'), v('gemini.partial')), g('all.status_count.partial')),
        ('could reach only about {:.2f}', C['all.beyond.ceiling']['value']),
        ('with the mean of the other two gave {:.2f} on average. Against the same pairs of raters, GPT-6.3 reached {:.2f}, Gemini {:.2f} and the linear regression baseline {:.2f}', g('all.rater.matched'), g('all.gpt.matched'), v('gemini.matched'), g('all.status_count.matched')),
        ('but the raters placed A {:.0f} ranks above it and B {:.0f} ranks below it', X['example_ranks_above_prediction']['A'], -X['example_ranks_above_prediction']['B']),
        ("score, GPT-6.3 reached {:.2f}, although it was given only the rubric (Figure #a). This is clearly above Surg-Pico's {:.2f} (difference {:.2f}, 95% interval {:.2f} to {:.2f}). Its lead over I3D ({:.2f}) is less certain ({:.3f}, {:.3f} to {:.3f}). Gemini reached {:.2f}, and the linear regression baseline reached {:.2f} as well",
         i('gpt.rho'), i('SP.rho'), *ci(I['gpt_minus_SP.rho']), i('I3D.rho'), *ci(I['gpt_minus_I3D.rho']), x('gemini.rho'), i('status_count.rho')),
        ('I3D reached a BCC of {:.2f} and Surg-Pico {:.2f}', i('I3D.main'), i('SP.main')),
        ("Against pairs of raters, I3D reached {:.2f} and Surg-Pico {:.2f}, close to the raters' own {:.2f}", x('I3D.matched'), x('SP.matched'), g('all.rater.matched')),
        ('It was off by {:.1f} points on average', g('test.gpt.mae')),
        ('never gave more than {:.1f} points, while the raters went up to {:.0f}, and it was off by {:.1f}', X['range_on_46_test_videos']['gemini'][1], X['range_on_46_test_videos']['grs'][1], v('gemini.test.mae')),
        ('The linear regression baseline was off by {:.1f}', g('test.status_count.mae')),
        ('cut the error to {:.1f} points for GPT-6.3 and {:.1f} for Gemini', g('test.cal.mae'), m('test.cal.mae')),
        ('(accuracy {:.2f} and {:.2f}, against {:.2f} to {:.2f}), though not as well as the best published model and the linear regression baseline (both {:.2f})', g('test.cal.accuracy'), m('test.cal.accuracy'),
         *(f(runs('I3D', 'accuracy')[0], runs('SWIN', 'accuracy')[0], s('SP.accuracy')) for f in (min, max)), both(g('source.pra.accuracy'), g('test.status_count.accuracy'))),
        ('as a third predictor lowered its error by about {:.1f} points', both(round(g('loso.gain'), 1), round(m('loso.gain'), 1))),
        ('Over all 126 videos GPT-6.3 reached {:.2f} and the raters {:.2f}', g('all.gpt.icc'), g('all.rater.icc')),
        ('The difference was {:.3f} (95% interval {:.3f} to {:.3f}, one-sided p = {:.3f}). The test passes', *ci(G['all.gpt.icc_gap']), g('icc.p_one_sided')),
        ('The linear regression baseline reached {:.2f}, and {:.2f} on the official test videos', g('all.status_count.icc'), g('test.status_count.icc')), ('Gemini reached {:.2f}, because its stricter scale', m('all.gpt.icc')),
        ('In {:,} such pairs of comments, Gemini criticised {:.0f}% of the moments that GPT-6.3 had criticised and {:.0f}% of those it had praised (Figure #). At the same point in videos of similar students, the shares were {:.0f}% and {:.0f}%',
         moment['pairs']['real'], *(pc(q, w) for w in ('real', 'control') for q in ('criticised', 'praised'))),
        ('the gap was {:.0f} percentage points for the same moment and {:.0f} for similar students (difference {:.0f}, 95% interval {:.0f} to {:.0f})', moment['main']['real']['value'], moment['main']['control']['value'], *ci(moment['main']['real_minus_control'])),
        ("on the same moment ({:,} pairs of comments) or on the same point in a similar student's video ({:,} pairs)", moment['pairs']['real'], moment['pairs']['control']),
        ('(medians of {:.0f} against {:.0f} mm for GPT-6.3 and {:.0f} against {:.0f} mm for Gemini', g('ground.dist_mm'), g('ground.dist0_mm'), *E['hist']['median']),
        ('(average correlation {:.2f}, Supplementary Methods)', like['one rater']['value']),
        ('on average {:.1f} points higher after cutting criticised moments than after cutting praised ones, and higher in {:.0f} of the 20 videos', g('edits.NEG_POS'), g('edits.NEG_POS.up')),
        ('highest- and lowest-rated of the {:.0f} students with that count', g('example.same_count_n')), ('about {:.0f} points more than the other', g('example.range')),
        ('({:,} comments for GPT-6.3 and {:,} for Gemini, in {:.0f} videos)', int(g('ground.mm_n')), E['hist']['n'], G['ground.mm_n']['n']),
        ('claimed to remember any of the {} values we asked for (score, stitch count and training status of {} videos)', leak['g']['recall_question']['values_asked'], leak['g']['recall_question']['values_asked'] // 3),
        ("half a point of the raters' mean {} times, for example, when about {:.0f} were expected (p = {:.4f}", *(leak['m']['near_matches']['all'][n] for n in ('observed', 'expected', 'p'))),
        ("If it had recalled 10% of them, about {:.0f} of its scores should lie within half a point of the raters' mean, and only {} did", R['all']['mean'][1]['expected_if_10pct_recalled'], R['all']['mean'][1]['observed']),
        ('or {:.1f} with an error model that fits its scores better (p = {:.2f})', near['gemini-4-carbon']['curve_constant']['expected'], near['gemini-4-carbon']['curve_constant']['p']),
        ("Its BCC stayed at {:.2f} when we left out the {} videos that it had scored within one point of the raters' mean",
         both(*(near['gemini-4-carbon']['without_videos_within_one_point'][n] for n in ('without_near_videos', 'all_videos'))), near['gemini-4-carbon']['without_videos_within_one_point']['dropped']),
        # methods
        ('score ={:.2f}+{:.2f}× stitches + {:.2f} if trained', g('status_count.coef0'), g('status_count.coef1'), g('status_count.coef2')),
        ('on stitch count alone (score ={:.2f}+{:.2f}× stitches)', g('count.coef0'), g('count.coef1')),
        ('changes its BCC only from {:.2f} to {:.2f} and leaves its rank correlation at {:.2f}', g('all.status_count.partial'), x('baseline_188.two_level'), both(x('baseline_188.rho'), x('status_count.rho'))),
        ('difference between GPT-6.3 and I3D ({:.2f} to {:.2f}) includes zero', I['gpt_minus_I3D.main']['ci972_low'], I['gpt_minus_I3D.main']['ci972_high']),
        ('GPT-6.3 and Gemini reach {:.2f} instead of {:.2f}', both(x('gpt.main'), x('gemini.main')), g('all.gpt.partial')),
        ('gave similar values for both models ({:.2f} to {:.2f})', min(other_ways), max(other_ways)),
        ('four measures of instrument movement as well ({:.2f} to {:.2f}', min(more_removed), max(more_removed)),
        ('in Equation #; {:.2f}), and its square root is {:.2f} (95% interval {:.2f} to {:.2f})', g('all.rater.single'), *ci(C['all.beyond.ceiling'])),
        ('(median error {:.1f} and {:.1f} mm', g('source.driver.median_mm'), g('source.forceps.median_mm')),
        ('was {:.2f} ({:.2f} to {:.2f}) for GPT-6.3 and {:.2f} ({:.2f} to {:.2f}) for Gemini in the first comparison, and {:.2f} ({:.2f} to {:.2f}) and {:.2f} ({:.2f} to {:.2f}) in the stricter one',
         *ci(G['ground.distance.planned']), *ci(E['distance']), *ci(G['ground.median_instrument_position.planned']), *ci(E['usual_position'])),
        ('≤ {:.3f} for both models in both sets', max(q[k]['p'] for q in (G, M) for k in ('test.gpt.partial', 'rep.gpt.partial'))),
        # supplementary methods
        ('the totals differed by {:.2f} points on average (intraclass correlation {:.2f})', g('rep.mad'), g('rep.icc')),
        ('Scoring a video cost about US\\{:.2f} at list prices', gpt_cost()),
        ('A video cost about US\\{:.2f} at the half-price batch rate', gemini_cost()),
        ('(average error {:.1f} points, against {:.1f} with medium effort and {:.1f} without the counts)', g('dev.C1.mae'), g('dev.C2.mae'), g('dev.C3.mae')),
        ('reached a macro-F1 of {:.3f} ± {:.3f} (published {:.3f} ± {:.3f}) and those of Video Swin-T {:.3f} ± {:.3f} (published {:.3f} ± {:.3f})',
         *runs('I3D', 'macro_f1'), *T['tsn']['I3D']['published']['macro_f1'], *runs('SWIN', 'macro_f1'), *T['tsn']['SWIN']['published']['macro_f1']),
        ('rank correlation with the total score, {:.2f}, equals the published value', T['surgpico']['mean_over_runs']['rho_grs']),
        ('Without it the average error was {:.2f} points. Adding GPT-6.3\'s score lowered it to {:.2f} (difference {:.2f}, 95% interval {:.2f} to {:.2f}) and adding Gemini\'s to {:.2f} ({:.2f}, {:.2f} to {:.2f})',
         g('loso.base'), g('loso.augmented'), *ci(G['loso.gain']), m('loso.augmented'), *ci(M['loso.gain'])),
        ('the same score in {} of 46 videos', same_score),
        ("Of GPT-6.3's comments {:.0f}% found a partner, of Gemini's {:.0f}%", *(100 * moment['pairs'][k + '_comments_with_partner'] for k in ('gpt', 'gemini'))),
        ('the gap was {:.1f} points (95% interval {:.1f} to {:.1f}) for the same moment and {:.1f} ({:.1f} to {:.1f}) for similar students. The difference of {:.1f} points ({:.1f} to {:.1f}) stayed between {:.0f} and {:.0f} in nine other versions',
         *ci(moment['main']['real']), *ci(moment['main']['control']), *ci(moment['main']['real_minus_control']), min(v['real_minus_control']['value'] for v in versions), max(v['real_minus_control']['value'] for v in versions)),
        ('the gap vanished ({:.1f} on average)', moment['shifted']['strict_mean']),
        ('In {:,} pairs both comments mention the same step (loading the needle, passing it, tying or cutting), and the gap was {:.1f} points ({:.1f} to {:.1f}). It was {:.1f} ({:.1f} to {:.1f}) when', moment['after_review']['same step']['pairs'],
         *ci(moment['after_review']['same step']['same_moment']), *ci(moment['after_review']['same step']['other_moments'])),
        ('hardly changed the 95% interval of the difference ({:.1f} to {:.1f})', *(moment['after_review']['leaving out one student in both roles'][n] for n in ('ci_low', 'ci_high'))),
        ('({:.0f}% of the pairs) than for similar students ({:.0f}%)', *(plain_k['same_item'][w]['value'] for w in ('real', 'control'))),
        ('the correlation was {:.2f} (95% interval {:.2f} to {:.2f}) for the third rater, {:.2f} ({:.2f} to {:.2f}) for GPT-6.3, {:.2f} ({:.2f} to {:.2f}) for Gemini and {:.2f} ({:.2f} to {:.2f}) for Surg-Pico',
         *(q for k in ('one rater', 'gpt', 'gemini', 'surgpico') for q in ci(like[k]))),
        ('for at least half the recording in {} of the 126 videos', D['motion.tracked_videos']),
        ('{:.0f} to {:.0f}% of the tips had no track', g('source.driver.missing_percent'), g('source.forceps.missing_percent')),
        ('raised the score by {:.2f} points (95% interval {:.2f} to {:.2f}, exact one-sided sign-flip p = {:.3f}) and removing praised moments lowered it by {:.2f} ({:.2f} to {:.2f}, p = {:.4f})',
         *ci(G['edits.NEG_RAND']), G['edits.NEG_RAND']['p'], -g('edits.POS_RAND'), -G['edits.POS_RAND']['ci_high'], -G['edits.POS_RAND']['ci_low'], G['edits.POS_RAND']['p']),
        ('The difference between the two was {:.2f} points ({:.2f} to {:.2f}, p = {:.5f})', *ci(G['edits.NEG_POS']), G['edits.NEG_POS']['p']),
        ('had no clear effect (+{:.2f}, {:.2f} to {:.2f})', *ci(G['edits.NEG_main'])),
        ('jumps in the recording in {:.0f} of 20 versions without praised moments, {:.0f} without random moments and {:.0f} without criticised moments', g('edits.POS.flagged'), g('edits.RAND.flagged'), g('edits.NEG.flagged')),
        ('gives {:.2f} instead of {:.2f} on the test videos and {:.2f} instead of {:.2f} on the replication videos', g('test.residual_spearman'), g('test.gpt.partial'), g('rep.residual_spearman'), g('rep.gpt.partial')),
        # supplementary tables
        ('GPT-6.3 {:.4f} (test), {:.4f} (replication) and {:.4f} (all), Gemini {:.4f}, {:.4f} and {:.4f}', *(q[k + '.gpt.partial']['p'] for q in (G, M) for k in ('test', 'rep', 'all'))),
        ('has a 97.2% interval of {:.2f} to {:.2f}', I['gpt_minus_I3D.main']['ci972_low'], I['gpt_minus_I3D.main']['ci972_high']),
        ('better than chance over all students (p = {:.3f}) and Gemini did not (p = {:.2f})', G['all.gpt.h2']['p'], M['all.gpt.h2']['p']),
        ('once the count was removed (mean correlation {:.2f})', x('raters_on_improvement')),
        ('The difference was {:.3f} (95% interval {:.3f} to {:.3f}, one-sided p = {:.3f})', *ci(G['all.gpt.icc_gap']), g('icc.p_one_sided')),
        ('raters / GPT-6.3 / Gemini & ' + ' & '.join(['{:.1f} / {:.1f} / {:.1f}'] * 3), *(q for k in ('test', 'rep', 'all') for q in (g(k + '.change.human'), g(k + '.change.gpt'), m(k + '.change.gpt')))),
        ('is {:.2f} for GPT-6.3, {:.2f} for Gemini and {:.2f} for the raters', g('item.inter_model'), m('item.inter_model'), g('item.inter_human')),
        ('follow the raters & Correlation {:.2f}, p = {:.2f} & Correlation {:.2f}, p = {:.2f}', *(q for k in 'gm' for q in (leak[k]['forced_guess']['spearman'], leak[k]['forced_guess']['p_score']))),
        ('more often than chance & {:.0f}% right, p = {:.2f} & {:.0f}% right, p = {:.3f}', *(q for k in 'gm' for q in (100 * leak[k]['forced_guess']['status_correct'], leak[k]['forced_guess']['p_status']))),
        ('could not be estimated in {:.0f}% of the resamples', 100 * D['ceilunc.test']['ceiling_undefined_share']),
        ("they give a nominal p between {:.3f} and {:.3f}, and GPT-6.3's one above {:.1f}", *(f(near['gemini-4-carbon']['tests_together'].values()) for f in (min, max)), int(10 * min(near['gpt-6.3-astra']['tests_together'].values())) / 10),
        ('Claimed none of {} & Claimed none of {}', *(leak[k]['recall_question']['values_asked'] if leak[k]['recall_question']['values_claimed'] == 0 else -1 for k in 'gm')),
        ('(126 videos) & {}, with {:.1f} expected, p = {:.2f} & {}, with {:.1f} expected, p = {:.4f}', *(q for k in 'gm' for q in (leak[k]['near_matches']['all'][n] for n in ('observed', 'expected', 'p')))),
        ('lowers BCC (46 videos) & {:.2f} with and without, p = {:.2f} & {:.2f} against {:.2f}, p = {:.3f}', leak['g']['blurred_identifier']['other.partial']['value'], leak['g']['blurred_identifier']['p_lower'],
         *(leak['m']['blurred_identifier'][n]['value'] for n in ('other.partial', 'full_video.partial')), leak['m']['blurred_identifier']['p_lower']),
        ('from the last three frames alone & {:.2f}, against {:.2f} with the whole video & {:.2f}, against {:.2f}', *(leak[k]['last_three_frames'][n]['value'] for k in 'gm' for n in ('other.r', 'full_video.r'))),
        ('as the raters gave & {} of {} & {} of {}', R['copied_rows']['all_whole_numbers'], R['copied_rows']['runs'], sum(w['whole_numbers'] for w in whole.values()), sum(w['replies'] for w in whole.values())),
        ('quote the identifier & None of 126 & {} of 126', quoted),
    ]
    # tables without intervals
    line = lambda name, *q: out.append((name + ''.join(' & –' if n is None else f' & {{:.{d}f}}' for n, d in zip(q, (2, 1, 2, 2))) + ' \\\\', *(n for n in q if n is not None)))
    line('On stitch count', *(g('test.count.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('On count and training status (baseline)', *(g('test.status_count.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('GPT-6.3 Astra', *(g('test.gpt.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('Gemini 4 Carbon', *(v('gemini.test.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('I3D ', s('I3D.r'), None, *(T['tsn']['I3D'][k]['mean'] for k in ('accuracy', 'macro_f1')))
    line('Video Swin-T ', s('SWIN.r'), None, *(T['tsn']['SWIN'][k]['mean'] for k in ('accuracy', 'macro_f1')))
    line('Surg-Pico ', *(s('SP.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('X-AQA-9B ', *(s('XAQA.' + k) for k in ('r', 'mae', 'accuracy', 'macro_f1')))
    line('Fine-tuned V-JEPA 2.1 ', g('source.regression.r'), None, g('source.regression.accuracy'), g('source.regression.macro_f1'))
    line('PRA, best published ', g('source.pra.r'), None, g('source.pra.accuracy'), g('source.pra.macro_f1'))
    for name, k in (('I3D (three runs)', 'I3D'), ('Video Swin-T (three runs)', 'SWIN')):
        out.append((name + ' & {:.2f} ± {:.2f} & {:.2f} ± {:.2f} &', *runs(k, 'accuracy'), *runs(k, 'macro_f1')))
    for name, k in zip(('Respect for tissue', 'Time and motion', 'Instrument handling', 'Suture handling', 'Flow of operation', 'Knowledge of procedure', 'Overall performance', 'Quality of final product'), ITEMS):
        out.append((name + ' & {:.2f} & {:+.2f} & {:.2f} & {:.2f} & {:+.2f} & {:.2f} \\\\', *(q[f'item.{k}.{n}']['value'] for q in (G, M) for n in ('r', 'bias', 'mae'))))
    return out


def extended_claims():
    """The same for the extended analyses."""
    import csv
    from statistics import mean
    G, M, T, S, D, N, X, O, Z = (read(n + '.json') for n in ('paper_numbers', 'gemini_paper_numbers', 'trained_extras', 'sota_arm', 'addendum_g', 'near_matches', 'recall_check', 'open_arm', 'pause_idle'))
    g = lambda k: G[k]['value']; m = lambda k: M[k]['value']
    word = lambda n: 'zero one two three four five six seven eight nine ten'.split()[int(n)]
    near, pairs, order = N['gemini-4-carbon'], T['pairs']['all']['pairs'], T['pairs']['all']['better_rated_first_tied_reversed']
    assert order['gpt']['all'] == [sum(D['pairs.all.' + k][q] for k in ('unanimous', 'contested')) for q in ('correct', 'tied', 'reversed')]
    qwen = [json.loads(f.read_bytes())['parsed'] for f in sorted((ROOT / 'outputs_open').glob('*.json'))]
    median = [float(r['grs_pred']) for r in csv.DictReader(open(ROOT / 'predictions' / 'xaqa_median.csv', encoding='utf-8'))]
    cuts = read('editing_cut_manifest.json')
    K = read('addendum_k.json'); profile, moment = K['items'], K['moments']; weak = profile['one_weakness']
    ci975 = lambda r: (r['value'], r['ci_low_975'], r['ci_high_975'])
    level = [v['value'] for k, v in profile['main'].items() if k == 'counting baseline' or k.endswith('total only')]
    out = [
        ('as they should ({:.2f} to {:.2f})', min(level), max(level)),
        ('(one-sided permutation p = {:.2f}), Gemini\'s was above chance (p = {:.3f} with', profile['permutation']['gpt']['p'], profile['permutation']['gemini']['holm']),
        ('(GPT-6.3 {:.2f}, 97.5% interval {:.2f} to {:.2f}, and Gemini {:.2f}, {:.2f} to {:.2f})', *(q for k in ('gpt', 'gemini') for q in ci975(profile['main'][k + '_minus_surgpico']))),
        ('two items furthest below expectation in {:.0f}% [{:.0f}, {:.0f}] of the videos for GPT-6.3 and in {:.0f}% [{:.0f}, {:.0f}] for Gemini', *(100 * q for k in ('gpt', 'gemini') for q in (weak[k]['among_two_lowest'][n] for n in ('value', 'ci_low', 'ci_high')))),
        ('(area under the curve {:.2f} for GPT-6.3 and {:.2f} for Gemini)', *(moment['comments'][k]['habit_auc'] for k in ('gpt', 'gemini'))),
        ('the gap was {:.1f} points on average (200 shifts, standard deviation {:.1f})', moment['shifted']['strict_mean'], moment['shifted']['strict_sd']),
        ('Even then {:,} pairs formed on average', round(moment['shifted']['pairs_mean'])),
        ('the {:,} pairs in which both comments mention the same step', moment['after_review']['same step']['pairs']), ('({:,} pairs). Leaving out the matched comment', moment['after_review']['same step and item']['pairs']),
        ('(25% by chance)',),
        ('It put {} of the 14 novices in the intermediate class', int(g('gpt.confusion.01'))), ('is {:.2f}×score-{:.2f}', g('cal.coef0'), -g('cal.coef1')),
        ('It moved {} of these novices to the right class and {} proficient students to the wrong one', word(g('cal.confusion.00') - g('gpt.confusion.00')), word(g('gpt.confusion.22') - g('cal.confusion.22'))),
        ('medium for {} videos and high for {}', G['confidence.medium']['n'], G['confidence.high']['n']),
        ('on the test videos between {:.2f} and {:.2f}', g('loo.min'), g('loo.max')),
        ('There are {} pairs', pairs['all']), ('higher in {} of them, gave equal scores in {} and reversed the order in {}', *order['gpt']['all']),
        ('({} pairs), the numbers were {}, {} and {}', pairs['gap7'], *order['gpt']['gap7']),
        ('on the order in {} of the {} pairs. GPT-6.3 had {} of these right, {} tied and {} reversed, against {}, {} and {} of the other {}', D['pairs.all.unanimous']['n'], D['pairs.n'],
         *(D['pairs.all.unanimous'][k] for k in ('correct', 'tied', 'reversed')), *(D['pairs.all.contested'][k] for k in ('correct', 'tied', 'reversed', 'n'))),
        ("undefined in {:.0f}% of the resamples, and GPT-6.3's BCC exceeded it in {:.0f}% of the others", 100 * D['ceilunc.test']['ceiling_undefined_share'], 100 * D['ceilunc.test']['ratio_above_1_share']),
        ('(median standard deviation of the three scores {:.1f} points, against {:.1f} for all videos)', D['disagree.top10_rater_sd_median'], D['disagree.all_rater_sd_median']),
        ('Their means were {:.3f} for the total score and {:.3f} for the items (published {:.2f} and {:.2f})', *(T['surgpico'][a][b] for a in ('mean_over_runs', 'published') for b in ('rho_grs', 'rho_osats'))),
        ('is {:.0f} points for {} of the 46 videos', max(set(median), key=median.count), median.count(max(set(median), key=median.count))),
        ("I3D had {} in the raters' order and {} reversed, and Surg-Pico {} and {}", *(order[k]['all'][n] for k in ('I3D', 'SP') for n in (0, 2))),
        ('the numbers were {} and {} for I3D and {} and {} for Surg-Pico', *(order[k]['gap7'][n] for k in ('I3D', 'SP') for n in (0, 2))),
        ('({:.2f} to {:.2f}, against {:.2f} with the three raters)', min(g('all.panel.replace_' + r) for r in 'ABC'), max(g('all.panel.replace_' + r) for r in 'ABC'), g('all.panel.icc')),
        ('(intraclass correlation {:.2f}, against {:.2f} between raters)', g('profile.icc_gpt.RESPECT'), g('profile.icc_human.RESPECT')),
        ('({:,} in {} videos), {:.0f}% lay closer', int(g('ground.distance.n')), G['ground.distance.n']['n'], 100 * g('ground.nearer')),
        ('{:.0f}% fell on the pad, which covers {:.0f}% of the image', 100 * g('ground.inside'), 100 * g('ground.area')),
        ('instead of {:.2f}, and against', g('ground.distance.planned')), ('instead of {:.2f}. \\paragraph{{Pauses', g('ground.median_instrument_position.planned')),
        ('({:.0f} in {} videos) fell on slower moments', g('ground.pause.n'), G['ground.pause.n']['n']),
        ('saw {:.0f}% of the recording at one or more frames per second', 100 * g('reads.frac_ge1')), ('in the {} videos with needle passes', G['h5.d_knot']['n']),
        ('one theme matched {:.0f}% of the videos', 100 * g('theme.needle.all')),
        ('came up for {:.0f}% and {:.0f}% of the proficient performances and for {:.0f}% and {:.0f}% of the novice ones', *(100 * g(f'theme.{a}.{b}') for b in ('proficient', 'novice') for a in ('trim', 'spacing'))),
        (', {} videos; praised minus random', G['edits.NEG_RAND.flagged']['n']), ('], {} videos). Its counts', G['edits.POS_RAND.flagged']['n']), ('(one-sided p = {:.2f})', G['edits.absolute']['p']),
        ('({:.1f} against {:.1f} on average)', *(mean(len(c[k]) for c in cuts) for k in ('POS', 'NEG'))),
        ('the same score for all items in {} of 46 videos and reported no completed stitch in {}', sum(len({float(j['osats'][k]['score']) for k in ITEMS}) == 1 for j in qwen), sum(float(j['counts']['sutures_completed']) == 0 for j in qwen)),
        ("{} of 126 totals lay within half a point of it, and {:.1f} were expected", *(X['all']['mean'][1][k] for k in ('observed', 'expected'))),
        ('recalled, {:.1f} would be expected. Without the {} videos', X['all']['mean'][1]['expected_if_10pct_recalled'], X['all']['worst_case']['dropped']),
        ('For Gemini {} totals lay within half a point and {:.1f} were expected (p = {:.4f}', near['within_half_a_point'], near['line_constant']['expected'], near['line_constant']['p']),
        ('of the {} were videos that the raters had scored below 16', near['within_half_a_point']), ('Thirteen' if near['of_these_rated_below_16'] == 13 else 'wrong',),
        ('With a quadratic regression {:.1f} matches were expected (p = {:.2f}), and with a spread that also changes with the level {:.1f} (p = {:.2f})', *(near[a][b] for a in ('curve_constant', 'curve_changing') for b in ('expected', 'p'))),
        ('With a linear regression and a changing spread {:.1f} were expected (p = {:.3f})', near['line_changing']['expected'], near['line_changing']['p']),
        ('(1, 2, 4 and 5) gives p = {:.2f} for GPT-6.3. For Gemini it gives p = {:.3f} with the planned error model of test 4, {:.3f} with the linear regression and a changing spread, and {:.3f} and {:.3f} with the two quadratic ones',
         N['gpt-6.3-astra']['tests_together']['line_constant'], *(near['tests_together'][n] for n in ('line_constant', 'line_changing', 'curve_constant', 'curve_changing'))),
        ("(Akaike's criterion {:.0f} against {:.0f}; lower is better)", *(near[n]['aic'] for n in ('curve_constant', 'line_constant'))),
        (word(near['on_the_nearest_half_point']).capitalize() + ' of the {} did, and {:.0f} would be expected by chance', near['within_half_a_point'], near['expected_on_the_nearest_half_point_if_even']),
        ("Without the {} videos whose total lay within one point of the raters' mean, Gemini's BCC was still {:.2f}", near['without_videos_within_one_point']['dropped'], near['without_videos_within_one_point']['without_near_videos']),
        ('predicted the training status in {:.0f}% of the cases (50% by chance) and the teaching method in {:.0f}% (33% by chance)', 100 * g('id.predict_time'), 100 * g('id.predict_group')),
        ('was off by {:.1f} points with high effort and the request for counts (US\\{:.2f} per video), by {:.1f} without the counts and by {:.1f} with medium effort (US\\{:.2f})',
         g('dev.C1.mae'), g('dev.C1.cost'), g('dev.C3.mae'), g('dev.C2.mae'), g('dev.C2.cost')),
        ('The error was {:.1f} points, against {:.1f} for the same videos unaltered', g('dev.C1m.mae'), g('dev.mirror_reference')),
    ]
    three = lambda q: [q[k] for k in ('f1_novice', 'f1_intermediate', 'f1_proficient')]
    old = lambda q, k: [q[k + n]['value'] for n in ('f1_n', 'f1_i', 'f1_p')]
    cells = lambda name, q: (name + ' & {:.2f} & {:.2f} & {:.2f}', *q)
    out += [cells('Stitch count', three(T['classes']['count'])), cells('Baseline', three(T['classes']['status_count'])), cells('GPT-6.3 Astra', old(G, 'test.gpt.')), cells('recalibrated', old(G, 'test.cal.')),
            cells('Gemini 4 Carbon', old(M, 'test.gpt.')), cells('I3D', [T['tsn']['I3D'][k]['mean'] for k in ('f1_novice', 'f1_intermediate', 'f1_proficient')]),
            cells('Video Swin-T', [T['tsn']['SWIN'][k]['mean'] for k in ('f1_novice', 'f1_intermediate', 'f1_proficient')]), cells('Surg-Pico', three(T['classes']['SP'])), cells('X-AQA-9B', three(T['classes']['XAQA']))]
    out += [cells('& ' + name, old(G, f'source.{k}.')) for name, k in (('I3D', 'i3d'), ('Video Swin-T', 'swin'), ('Fine-tuned V-JEPA 2.1', 'regression'), ('PRA-cond', 'cond'), ('PRA-item', 'pra'))]
    out += [(f'{name}, run {n} & {{:.2f}} & {{:.2f}} &', *(T['tsn'][k][f'run{n}'][q] for q in ('accuracy', 'macro_f1'))) for name, k in (('I3D', 'I3D'), ('Video Swin-T', 'SWIN')) for n in (1, 2, 3)]
    out += [(f'Surg-Pico, seed {n} & {{:.2f}} & {{:.2f}} &', *(S[f'SP{n}.{q}']['value'] for q in ('accuracy', 'macro_f1'))) for n in (0, 1, 2)]
    counts = {'Main analysis': moment['pairs']['real'], 'Habits left out': moment['pairs']['real'], 'Midpoints within 3 s as well': 'midpoints within 3 seconds', 'Any overlap': 'any overlap', 'Comments of 15 s or less': 'comments up to 15 seconds',
              'Every pair that overlaps by half': 'all pairs', 'Both name the same item': 'same item', 'They name different items': 'different items', 'Official test videos': 'test videos', 'Replication videos': 'replication videos'}
    pick = {'Main analysis': moment['main'], 'Habits left out': moment['within_videos_only']}
    for name, k in counts.items():
        q = pick.get(name) or moment['checks'][k]
        out.append((name + ' & {:,}' + ' & {:.1f} [{:.1f}, {:.1f}]' * 3, k if isinstance(k, int) else q['pairs'], *(v for w in ('real', 'control', 'real_minus_control') for v in (q[w]['value'], q[w]['ci_low'], q[w]['ci_high']))))
    out += [(name + ' & {:.2f} & {:.2f}', g('profile.icc_gpt.' + k), g('profile.icc_human.' + k)) for name, k in zip(('Respect for tissue', 'Time and motion', 'Instrument handling', 'Suture handling', 'Flow of operation', 'Knowledge of procedure', 'Overall performance', 'Quality of final product'), ITEMS)]
    return out


def gpt_cost():
    import csv
    n = lambda r, k: float(r[k])
    u = [(8 * n(r, 'inputs') - 7.6 * n(r, 'cached') + 40 * n(r, 'outputs') + 2 * n(r, 'writes') + 10 * n(r, 'long_writes')) / 1e6
         for r in csv.DictReader(open(ROOT / 'results' / 'usage.csv', encoding='utf-8')) if r['arm'] == 'main' and r['stage'] in ('step1', 'step2')]
    assert len(u) == 126
    return sum(u) / 126


def gemini_cost():
    import csv
    n = lambda r, k: float(r[k])      # batch prices of December 2026 per million tokens: new input US$2, cached input 0.10, output 10
    u = [(2 * n(r, 'new_input_tokens') + .1 * n(r, 'cached_input_tokens') + 10 * (n(r, 'thinking_tokens') + n(r, 'answer_tokens'))) / 1e6
         for r in csv.DictReader(open(ROOT / 'results' / 'gemini_usage.csv', encoding='utf-8')) if r['arm'] == 'V']
    assert len(u) == 126
    return sum(u) / 126


def main():
    known = {tuple(r) for f in sorted((ROOT / 'results').glob('*.json')) for r in rows(json.loads(f.read_text(encoding='utf-8')))}
    bad = 0
    for name, file, todo in (('paper', PAPER, claims), ('extended analyses', EXTENDED, extended_claims)):
        if not file.exists():
            print(f'{name}: {file.name} is not in this folder')
            continue
        text, todo, wrong = plain(file.read_text(encoding='utf-8')), todo(), []
        bad += intervals(name, text, known)
        for form, *numbers in todo:
            want = re.sub(r'\s+', ' ', form.format(*(Number(n) if isinstance(n, float) else n for n in numbers)))
            if want not in text:
                wrong.append(want)
        print(f'{name}: {len(todo)} sentences and table rows with {sum(len(t) - 1 for t in todo)} numbers, {len(wrong)} do not match', *wrong, sep='\n   ' if wrong else ' ')
        bad += len(wrong)
    if bad:
        sys.exit(1)


if __name__ == '__main__':
    main()
