"""
Scores GPT-6.3 Astra and Gemini 4 Carbon on JIGSAWS as fixed in Addendum L. Written, tested on made-up data and hashed in the plan
before any JIGSAWS rating was opened.

    python score_jigsaws.py <run folder>          needs jobs.json, map.csv, results_gpt, results_gemini and jigsaws/meta_file_*.txt there

It stops before it opens the ratings if a reply of either model is still open. It writes jigsaws_results.json into the run folder,
which holds no rating of a single recording, and prints the main numbers.
"""
import csv, json, math, os, re, sys
import numpy as np
from scipy.stats import binom, norm, rankdata, t as student

ITEMS = ["RESPECT", "SUTURE", "MOTION", "FLOW", "PERFORMANCE", "FINAL_QUALITY"]        # the order of the columns in meta_file_*.txt
FILES = {"suturing": "Suturing", "knot_tying": "Knot_Tying", "needle_passing": "Needle_Passing"}
MODELS = {"gpt": "GPT-6.3 Astra", "gemini": "Gemini 4 Carbon"}
FIRST_STUDY = {"gpt": (-6.049, 1.189), "gemini": (-8.478, 1.858)}                      # recalibration of AIxSuture's eight-item total
BEST_UNRATED, SEED, DRAWS = 0.46, 20261224, 1000
PUBLISHED = {"no rated recordings, Spearman / mean error": "I3D 0.20 / 4.84, Contra-Sformer 0.14 / 7.45, ViSA 0.07 / 6.12, MDD 0.12 / 5.02, DARE-GRAM 0.29 / 4.80, "
                                                           "RSD 0.30 / 4.61, CO2A 0.33 / 5.04, CoRe-DA 0.46 / 4.29",
             "ten rated recordings": "0.32 to 0.52, mean error 3.83 to 5.20, best CoRe-DA",
             "trained on the rest": "ViSA by surgeon 0.72 suturing, 0.76 knot tying, 0.90 needle passing, 0.81 average; by trial number 0.84, 0.92, 0.93, 0.90. "
                                    "Surg-Pico, mean over items, by surgeon 0.37, by trial number 0.69"}


# ---------------------------------------------------------------- statistics
def corr(a, b):
    a, b = np.asarray(a, float), np.asarray(b, float)
    a, b = a - a.mean(), b - b.mean()
    s = math.sqrt((a @ a) * (b @ b))
    return float(a @ b / s) if s > 1e-12 else float("nan")


spearman = lambda a, b: corr(rankdata(a), rankdata(b))
fisher = lambda r: np.arctanh(np.clip(r, -0.999999, 0.999999))


def partial(a, b, c):
    """Spearman correlation of a and b with ranked c held constant."""
    a, b, c = (rankdata(v) for v in (a, b, c))
    x, y, z = corr(a, b), corr(a, c), corr(b, c)
    return float((x - y * z) / math.sqrt((1 - y * y) * (1 - z * z)))


def leave_one_out(value, groups, transform=None):
    """95% interval that leaves out one surgeon at a time. value(keep) gives the number for a mask of recordings."""
    f, back = (fisher, np.tanh) if transform == "fisher" else (lambda v: v, lambda v: v)
    names = np.unique(groups); k = len(names)
    full = f(value(np.ones(len(groups), bool)))
    out = np.array([f(value(groups != g)) for g in names])
    half = student.ppf(0.975, k - 1) * math.sqrt((k - 1) / k * ((out - out.mean()) ** 2).sum())
    return [float(back(full - half)), float(back(full + half))]


def within(a, b, folds):
    """Mean correlation inside left-out groups, as the trained models are evaluated. Groups with a constant score are left out."""
    r = [spearman(a[folds == g], b[folds == g]) for g in np.unique(folds) if (folds == g).sum() > 2]
    r = [v for v in r if np.isfinite(v)]
    return float(np.mean(r)) if r else float("nan")


# ---------------------------------------------------------------- tests for memorised ratings
GRID = np.arange(6, 30.01, 0.5)
SHARES = np.arange(0, 1, 0.001)


def at_most(k, p):
    d = np.ones(1)
    for q in p:
        d = np.convolve(d, [1 - q, q])
    return float(d[:k + 1].sum())


def exact_matches(truth, total, limit=True):
    """Totals that equal the rater's total, against what ordinary scoring error predicts (a linear regression on the rater's total plus
    normal error, on half points, with the model's own share of whole-number totals). Also the largest share of recalled ratings that
    would still give so few in 5% of cases."""
    b, a = np.polyfit(truth, total, 1)
    sd = max(math.sqrt(((total - a - b * truth) ** 2).sum() / (len(truth) - 2)), 1e-6)
    whole = np.isclose(GRID, np.round(GRID)); share = np.isclose(total, np.round(total)).mean()
    q = []
    for x in truth:
        w = norm.pdf(GRID, a + b * x, sd)
        w = np.where(whole, share * w / w[whole].sum(), (1 - share) * w / w[~whole].sum())
        q.append(w[np.isclose(GRID, x)].sum() / w.sum())
    q, seen = np.array(q), int(np.isclose(truth, total).sum())
    out = dict(observed=seen, expected=float(q.sum()), p=1 - at_most(seen - 1, q) if seen else 1.0)
    if limit:
        ok = [s for s in SHARES if at_most(seen, s + (1 - s) * q) >= 0.05]
        out["largest_share_recalled"] = float(max(ok)) if ok else 0.0
    return out


number = lambda v: float(m.group()) if (m := re.search(r"-?\d+(?:\.\d+)?", str(v))) else float("nan")


def in_words(read, d, rng):
    """What the model says it remembers, and forced guesses from the names alone."""
    out, index = {}, {n: i for i, n in enumerate(d["name"])}
    recall = read("P_words_jigsaws_recall")
    if recall:
        pairs = [(index[n], number(v.get("grs") if isinstance(v, dict) else v)) for n, v in recall.get("ids", {}).items() if n in index]
        said = [(i, v) for i, v in pairs if np.isfinite(v)]
        out["recall"] = dict(asked=30, values_given=len(said), equal_to_the_rating=int(sum(np.isclose(v, d["grs"][i]) for i, v in said)),
                             confidence=recall.get("recall_confidence"), says=str(recall.get("dataset_facts"))[:1500])
    guess = read("P_words_jigsaws_guess")
    if guess:
        g = {x["id"]: number(x.get("grs")) for x in guess.get("guesses", []) if isinstance(x, dict) and x.get("id") in index}
        i = np.array([index[n] for n in g if np.isfinite(g[n])], int)
        if len(i) > 20:
            v, y = np.array([g[d["name"][k]] for k in i]), d["grs"][i]
            cell = np.array([d["surgeon"][k] + d["exercise"][k] for k in i])
            centre = lambda a: a - np.array([a[cell == c].mean() for c in cell])
            inside, null = corr(centre(v), centre(y)), []
            if np.isfinite(inside):                                              # the order inside a surgeon and exercise, which his experience does not give away
                for _ in range(2000):
                    s = y.copy()
                    for c in np.unique(cell):
                        s[cell == c] = rng.permutation(s[cell == c])
                    null.append(corr(centre(v), centre(s)))
            out["guess_from_the_name"] = dict(answered=len(i), spearman=spearman(v, y), inside_surgeon_and_exercise=inside,
                                              p_inside=float((1 + sum(n >= inside - 1e-12 for n in null)) / (1 + len(null))) if null else None,
                                              based_on=str(guess.get("based_on_knowledge"))[:600])
    return out


def in_pictures(read, jobs, blind):
    right = trials = named = seen = 0; sources = []
    for j in jobs:
        if j["arm"] == "R" and j["prompt"].endswith("picture_jigsaws.md") and (a := read(j["id"])):
            name = blind[j["blind"]].split("_")[-1]; seen += 1
            right += str(a.get("surgeon")).strip().upper()[:1] == name[0]
            trials += number(a.get("trial")) == int(name[1:])
            named += "jigsaws" in str(a.get("recognized_source")).lower(); sources.append(str(a.get("recognized_source"))[:80])
    return dict(clips=seen, surgeon_right=right, p=float(binom.sf(right - 1, seen, 1 / 8)) if seen else None, trial_right=trials, names_jigsaws=named, sources=sources)


# ---------------------------------------------------------------- data
def load(folder):
    path = lambda *p: os.path.join(folder, *p)
    jobs = json.load(open(path("jobs.json"), encoding="utf-8"))
    rows = [r for r in csv.DictReader(open(path("map.csv"), encoding="utf-8")) if r["dataset"] == "jigsaws"]
    mine = [j for j in jobs if "jigsaws" in j["prompt"]]
    reply = lambda m, i: json.load(open(p, encoding="utf-8")) if os.path.exists(p := path(f"results_{m}", f"{i}.parsed.json")) else None
    waiting = {m: [j["id"] for j in mine if not reply(m, j["id"]) and not os.path.exists(path(f"results_{m}", f"{j['id']}.try3.raw.json"))] for m in MODELS}
    if any(waiting.values()):
        sys.exit("Not all replies are in (" + ", ".join(f"{MODELS[m]}: {len(w)} open" for m, w in waiting.items()) + "). The ratings stay closed.")
    # from here on the ratings are open
    rating, odd = {}, []
    for ex, f in FILES.items():
        for line in open(path("jigsaws", f"meta_file_{f}.txt"), encoding="utf-8", errors="replace"):
            c = line.split()
            if len(c) >= 9:
                v = [float(x) for x in c[2:9]]
                rating[c[0]] = (ex, v)                                            # the published total counts, also if it is not the sum
                odd += [c[0]] if v[0] != sum(v[1:]) else []
    names = sorted(r["name"] for r in rows if r["name"] in rating); of = {r["name"]: r for r in rows}
    notes = dict(rated_but_not_scored=[n for n in rating if n not in of], scored_but_not_rated=[n for n in of if n not in rating], total_is_not_the_sum=odd)
    d = {"name": np.array(names), "exercise": np.array([of[n]["exercise"] for n in names]), "surgeon": np.array([n.split("_")[-1][0] for n in names]),
         "trial": np.array([int(n.split("_")[-1][1:]) for n in names]), "seconds": np.array([float(of[n]["seconds"]) for n in names]),
         "grs": np.array([rating[n][1][0] for n in names]), "items": np.array([rating[n][1][1:] for n in names])}
    by = {j["blind"]: j["id"] for j in mine if j["arm"] == "V"}
    for m in MODELS:
        got = [reply(m, by[of[n]["blind"]]) for n in names]
        d[m] = np.array([[float(g["osats"][k]["score"]) for k in ITEMS] if g else [np.nan] * 6 for g in got])
    return d, mine, {r["blind"]: r["name"] for r in rows}, reply, notes


def evaluate(d, total, items=None, line=None, rng=None):
    """Everything that compares one set of totals with the rater."""
    ok = np.isfinite(total); y, x, s, e, k, sec = d["grs"][ok], total[ok], d["surgeon"][ok], d["exercise"][ok], d["trial"][ok], d["seconds"][ok]
    out = dict(recordings=int(ok.sum()), spearman=spearman(x, y), interval=leave_one_out(lambda q: spearman(x[q], y[q]), s, "fisher"))
    out["by_exercise"] = {a: spearman(x[e == a], y[e == a]) for a in FILES}
    mean_z = lambda v: float(np.tanh(np.mean(fisher(v))))
    out["as_trained_models"] = dict(
        by_surgeon={a: within(x[e == a], y[e == a], s[e == a]) for a in FILES}, by_trial_number={a: within(x[e == a], y[e == a], k[e == a]) for a in FILES})
    for f in ("by_surgeon", "by_trial_number"):
        out["as_trained_models"][f]["average"] = mean_z([out["as_trained_models"][f][a] for a in FILES])
    out["duration_held_constant"] = {a: partial(x[e == a], y[e == a], sec[e == a]) for a in FILES}
    out["duration_held_constant"]["average"] = mean_z(list(out["duration_held_constant"].values()))
    if items is not None:
        q = d["items"][ok]; it = items[ok]
        out["items"] = {n: spearman(it[:, i], q[:, i]) for i, n in enumerate(ITEMS)}; out["items"]["mean"] = float(np.mean([out["items"][n] for n in ITEMS]))
        for f, g in (("by_surgeon", s), ("by_trial_number", k)):                       # Surg-Pico: per item inside a left-out group over all three exercises
            out["as_trained_models"][f]["items_all_exercises"] = float(np.nanmean([np.nanmean([spearman(it[g == h][:, i], q[g == h][:, i]) for i in range(6)]) for h in np.unique(g)]))
    if line:
        error = lambda v: float(np.abs(v - y).mean()); fixed = line[0] * 6 / 8 + line[1] * x
        out["mean_error"] = dict(raw=error(x), raw_interval=leave_one_out(lambda q: np.abs(x[q] - y[q]).mean(), s), first_study_recalibration=error(fixed),
                                 first_study_interval=leave_one_out(lambda q: np.abs(fixed[q] - y[q]).mean(), s), always_the_mean=error(np.full(len(y), y.mean())),
                                 average_bias_raw=float((x - y).mean()))
        ten = []
        while len(ten) < DRAWS:
            pick = np.zeros(len(y), bool); pick[rng.choice(len(y), 10, replace=False)] = True
            if np.ptp(x[pick]) > 0:
                b, a = np.polyfit(x[pick], y[pick], 1); ten.append((np.abs(a + b * x[~pick] - y[~pick]).mean(), spearman(x[~pick], y[~pick])))
        out["mean_error"]["ten_rated"], out["spearman_on_the_other_93"] = (float(v) for v in np.mean(ten, 0))
        out["exact_matches"] = exact_matches(y, x)
    return out


def duration_alone(d):
    """A linear regression of the rating on duration, per exercise, fitted on the other seven surgeons."""
    p = np.zeros(len(d["grs"]))
    for a in FILES:
        for g in np.unique(d["surgeon"]):
            new = (d["exercise"] == a) & (d["surgeon"] == g); old = (d["exercise"] == a) & (d["surgeon"] != g)
            if new.any():
                b, c = np.polyfit(d["seconds"][old], d["grs"][old], 1); p[new] = c + b * d["seconds"][new]
    return p


def verdict(r):
    low = r["interval"][0]
    if low > BEST_UNRATED:
        return "better than every published model that had no rated JIGSAWS recordings"
    return "higher than the best of them on these trials, which eight surgeons cannot confirm for others" if r["spearman"] > BEST_UNRATED else "not better than the best transfer method"


def main(folder):
    d, jobs, blind, reply, notes = load(folder)
    rng = np.random.default_rng(SEED); total = {m: d[m].sum(1) for m in MODELS}
    out = dict(recordings=len(d["grs"]), notes=notes, published=PUBLISHED, models={})
    print("Notes on the data:", {k: len(v) for k, v in notes.items()})
    for m in MODELS:
        r = evaluate(d, total[m], d[m], FIRST_STUDY[m], rng)
        r["reading"] = verdict(r)
        r["memory"] = dict(exact_matches=r.pop("exact_matches"), **in_words(lambda i: reply(m, i), d, rng), pictures=in_pictures(lambda i: reply(m, i), jobs, blind))
        p = r["memory"]["pictures"]
        r["memory"]["sign_of_recall"] = bool(p["surgeon_right"] >= 5 or r["memory"]["exact_matches"]["p"] < 0.01)
        out["models"][m] = r
    both = np.isfinite(total["gpt"]) & np.isfinite(total["gemini"]); g, h, y, s = total["gpt"][both], total["gemini"][both], d["grs"][both], d["surgeon"][both]
    diff = lambda q: spearman(g[q], y[q]) - spearman(h[q], y[q])
    out["gpt_minus_gemini"] = dict(recordings=int(both.sum()), spearman=diff(np.ones(len(y), bool)), interval=leave_one_out(diff, s))
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    out["both_models_averaged"] = {k: v for k, v in evaluate(d, z(total["gpt"]) + z(total["gemini"])).items() if k in ("recordings", "spearman", "interval", "by_exercise")}
    sec = duration_alone(d)
    out["duration"] = dict(spearman_with_rating={a: spearman(d["seconds"][d["exercise"] == a], d["grs"][d["exercise"] == a]) for a in FILES},
                           regression_on_duration_alone=dict(spearman=spearman(sec, d["grs"]), interval=leave_one_out(lambda q: spearman(sec[q], d["grs"][q]), d["surgeon"], "fisher"),
                                                             mean_error=float(np.abs(sec - d["grs"]).mean())))
    with open(os.path.join(folder, "jigsaws_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    f = lambda v: f"{v:.2f}"
    for m, n in MODELS.items():
        r = out["models"][m]; e = r["mean_error"]; q = r["memory"]
        print(f"\n{n}, {r['recordings']} recordings\n  Spearman {f(r['spearman'])} [{f(r['interval'][0])}, {f(r['interval'][1])}], best published without ratings {BEST_UNRATED}: {r['reading']}")
        print("  by exercise " + ", ".join(f"{a.replace('_', ' ')} {f(v)}" for a, v in r["by_exercise"].items()) + f"; items {f(r['items']['mean'])}")
        t = r["as_trained_models"]; print(f"  computed like ViSA: by surgeon {f(t['by_surgeon']['average'])} (0.81), by trial number {f(t['by_trial_number']['average'])} (0.90); like Surg-Pico: {f(t['by_surgeon']['items_all_exercises'])} (0.37), {f(t['by_trial_number']['items_all_exercises'])} (0.69)")
        print(f"  mean error raw {f(e['raw'])}, with AIxSuture's recalibration {f(e['first_study_recalibration'])}, with ten rated {f(e['ten_rated'])}, always the mean {f(e['always_the_mean'])}")
        print(f"  with duration held constant {f(r['duration_held_constant']['average'])}")
        print(f"  memory: {q['exact_matches']['observed']} exact totals, {q['exact_matches']['expected']:.1f} expected (p {q['exact_matches']['p']:.3f}, at most {q['exact_matches']['largest_share_recalled']:.1%} recalled); surgeon named from the picture {q['pictures']['surgeon_right']} of {q['pictures']['clips']}; sign of recall: {q['sign_of_recall']}")
    r = out["duration"]["regression_on_duration_alone"]; print(f"\nDuration alone, trained on the other surgeons: {f(r['spearman'])} [{f(r['interval'][0])}, {f(r['interval'][1])}], mean error {f(r['mean_error'])}")
    print(f"GPT minus Gemini {out['gpt_minus_gemini']['spearman']:+.2f} [{out['gpt_minus_gemini']['interval'][0]:+.2f}, {out['gpt_minus_gemini']['interval'][1]:+.2f}]; both averaged {f(out['both_models_averaged']['spearman'])}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 2:
        sys.exit(__doc__)
    main(sys.argv[1])
