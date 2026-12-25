"""
Scores GPT-6.3 Astra and Gemini 4 Carbon on the 33 rated prostate operations (RARP-skill) as fixed in Addendum L. Written, tested on
made-up data and hashed in the plan before these ratings were analysed.

    python score_operations.py <run folder> <RARP-33-MGEARS.xlsx>

The rating file is labels/RARP-33-MGEARS.xlsx of github.com/HRL-Mike/SurgFusion-Net at commit 2c3c2f9 and is checked against its hash.
It stops before it opens the ratings if a reply of either model is still open. It writes operations_results.json into the run folder,
which holds no rating of a single recording, and prints the main numbers.
"""
import csv, hashlib, json, math, os, re, sys
import numpy as np
from score_jigsaws import DRAWS, FIRST_STUDY, MODELS, SEED, corr, exact_matches, fisher, leave_one_out, number, partial, spearman

ITEMS = {"DEPTH": "Depth Perception", "BIMANUAL": "Bimanual Dexterity", "EFFICIENCY": "Efficiency", "FORCE": "Force Sensitivity",
         "CONTROL": "Master Manipulator Workspace", "PERFORMANCE": "Overall performance/quality of product"}      # the prompt's name: the raters' column
RATING_FILE = "8ccbe5867dc7ef08fd4430aafd92cbac3eeb16ade1cb16efe0b769c9a55330d5"
BEST_UNRATED = 0.41
# the test recordings of the published four-fold split (splits/RARP-4-fold), for the comparison with models trained on this operation
FOLDS = ["03 04 08 15_1 15_2 25 33 44 46", "01 24 26 28 29_1 29_2 43 47", "02 19 22 27 34 36 45 50", "09 17_1 17_2 23 37 38 40 41"]
FOLD = {f"video_{n}": k for k, f in enumerate(FOLDS, 1) for n in f.split()}
PUBLISHED = {"no rated recordings of this operation, trained on 110 rated parts of hysterectomies, Spearman / mean error":
             "I3D 0.03 / 2.89, Contra-Sformer 0.03 / 2.66, ViSA 0.06 / 3.10, MDD 0.15 / 3.02, DARE-GRAM 0.14 / 2.54, RSD 0.07 / 2.42, CO2A 0.13 / 3.60, CoRe-DA 0.41 / 1.93",
             "trained on this operation, mean of four folds, video only": "CoRe with GART 0.57 / 2.02, ViSA 0.60 / 2.10, Contra-Sformer 0.61 / 1.63, CoRe with PECoP 0.71 / 2.28",
             "the same with optical flow and instrument masks": "MAQA 0.80 / 1.36, SurgFusion-Net 0.85 / 1.30",
             "two raters, 20 recordings": "Spearman 0.70 between their scores, 0.73 between their rankings"}


def interval(r, n):
    """95% interval for a Spearman correlation, Fisher's z with the standard error of Bonett and Wright."""
    z, half = float(fisher(r)), 1.959964 * math.sqrt((1 + r * r / 2) / (n - 3))
    return [math.tanh(z - half), math.tanh(z + half)]


def load(folder, rating_file):
    path = lambda *p: os.path.join(folder, *p)
    jobs = [j for j in json.load(open(path("jobs.json"), encoding="utf-8")) if "rarp" in j["prompt"]]
    of = {r["name"]: r for r in csv.DictReader(open(path("map.csv"), encoding="utf-8")) if r["dataset"] == "rarp" and r["use"] == "test"}
    if set(of) != set(FOLD):
        sys.exit("The run folder does not hold exactly the 33 rated recordings. The ratings stay closed.")
    reply = lambda m, i: json.load(open(p, encoding="utf-8")) if os.path.exists(p := path(f"results_{m}", f"{i}.parsed.json")) else None
    waiting = {m: [j["id"] for j in jobs if not reply(m, j["id"]) and not os.path.exists(path(f"results_{m}", f"{j['id']}.try3.raw.json"))] for m in MODELS}
    if any(waiting.values()):
        sys.exit("Not all replies are in (" + ", ".join(f"{MODELS[m]}: {len(w)} open" for m, w in waiting.items()) + "). The ratings stay closed.")
    if RATING_FILE and hashlib.sha256(open(rating_file, "rb").read()).hexdigest() != RATING_FILE:
        sys.exit("This is not the rating file of commit 2c3c2f9.")
    # from here on the ratings are open
    import openpyxl
    title, *rows = openpyxl.load_workbook(rating_file, data_only=True).worksheets[0].iter_rows(values_only=True)
    at = {t: k for k, t in enumerate(title)}
    if missing := [c for c in (*ITEMS.values(), "MGEARS", "Errors per run") if c not in at]:
        sys.exit(f"Columns are missing: {missing}")
    rating = {}
    for r in rows:
        if m := re.fullmatch(r"video[ _](\d+)(_\d)?", str(r[0]).strip()):
            rating[f"video_{int(m[1]):02d}{m[2] or ''}"] = r
    if set(rating) != set(FOLD):
        sys.exit("The rating file does not hold exactly the 33 recordings.")
    names = sorted(FOLD)
    d = {"name": np.array(names), "fold": np.array([FOLD[n] for n in names]), "seconds": np.array([float(of[n]["seconds"]) for n in names]),
         "operation": np.array([n.split("_")[1] for n in names]), "grs": np.array([float(rating[n][at["MGEARS"]]) for n in names]),
         "errors": np.array([float(rating[n][at["Errors per run"]]) for n in names]),
         "items": np.array([[float(rating[n][at[c]]) for c in ITEMS.values()] for n in names])}
    by = {j["blind"]: j["id"] for j in jobs if j["arm"] == "V"}
    for m in MODELS:
        got = [reply(m, by[of[n]["blind"]]) for n in names]
        d[m] = np.array([[float(g["scores"][k]["score"]) for k in ITEMS] if g else [np.nan] * 6 for g in got])
    notes = dict(total_is_not_the_sum=[n for n, t, i in zip(names, d["grs"], d["items"]) if t != i.sum()], missing_replies={m: [n for n, v in zip(names, d[m]) if np.isnan(v).any()] for m in MODELS})
    return d, jobs, {r["blind"]: n for n, r in of.items()}, reply, notes


def evaluate(d, total, items=None, line=None, rng=None):
    ok = np.isfinite(total); y, x, sec, fold, op, one = d["grs"][ok], total[ok], d["seconds"][ok], d["fold"][ok], d["operation"][ok], np.arange(ok.sum())
    r = spearman(x, y)
    out = dict(recordings=int(ok.sum()), spearman=r, interval=interval(r, int(ok.sum())))
    inside = [spearman(x[fold == k], y[fold == k]) for k in (1, 2, 3, 4)]
    out["inside_the_published_folds"] = dict(each=inside, mean=float(np.mean(inside)))                # as the trained models are reported
    mean_of = lambda v: np.array([v[op == o].mean() for o in np.unique(op)])
    out["one_value_per_operation"] = dict(operations=len(np.unique(op)), spearman=spearman(mean_of(x), mean_of(y)))
    out["with_errors_counted"] = spearman(x, d["errors"][ok])
    out["duration_held_constant"] = partial(x, y, sec)
    if items is not None:
        out["items"] = {k: spearman(items[ok][:, i], d["items"][ok][:, i]) for i, k in enumerate(ITEMS)}
        out["items"]["mean"] = float(np.nanmean([out["items"][k] for k in ITEMS]))
    if line:
        error = lambda v: float(np.abs(v - y).mean()); fixed = line[0] * 6 / 8 + line[1] * x
        out["mean_error"] = dict(raw=error(x), raw_interval=leave_one_out(lambda q: np.abs(x[q] - y[q]).mean(), one), first_study_recalibration=error(fixed),
                                 first_study_interval=leave_one_out(lambda q: np.abs(fixed[q] - y[q]).mean(), one), always_the_mean=error(np.full(len(y), y.mean())),
                                 average_bias_raw=float((x - y).mean()))
        ten = []
        while len(ten) < DRAWS:
            pick = np.zeros(len(y), bool); pick[rng.choice(len(y), 10, replace=False)] = True
            if np.ptp(x[pick]) > 0:
                b, a = np.polyfit(x[pick], y[pick], 1); ten.append(np.abs(a + b * x[~pick] - y[~pick]).mean())
        out["mean_error"]["ten_rated"] = float(np.mean(ten))
        out["exact_matches"] = exact_matches(y, x)
    return out


def in_words(read, d, rng):
    """What the model says it remembers, and whether its forced guesses from the names follow the scores."""
    out, index = {}, {n: i for i, n in enumerate(d["name"])}
    recall = read("P_words_rarp_recall")
    if recall:
        said = [(index[n], v) for n, q in recall.get("ids", {}).items() if n in index and np.isfinite(v := number(q.get("grs") if isinstance(q, dict) else q))]
        out["recall"] = dict(asked=len(index), values_given=len(said), equal_to_the_rating=int(sum(np.isclose(v, d["grs"][i]) for i, v in said)),
                             confidence=recall.get("recall_confidence"), says=str(recall.get("dataset_facts"))[:1500])
    guess = read("P_words_rarp_guess")
    if guess:
        g = {q["id"]: v for q in guess.get("guesses", []) if isinstance(q, dict) and q.get("id") in index and np.isfinite(v := number(q.get("grs")))}
        v, y = np.array(list(g.values())), np.array([d["grs"][index[n]] for n in g])
        r = spearman(v, y) if len(g) > 10 else float("nan")
        p = float((1 + sum(spearman(v, rng.permutation(y)) >= r - 1e-12 for _ in range(10000))) / 10001) if np.isfinite(r) else None
        out["guess_from_the_name"] = dict(answered=len(g), spearman=r, p=p, based_on=str(guess.get("based_on_knowledge"))[:600])
    return out


def in_picture(read, jobs, blind):
    for j in jobs:
        if j["arm"] == "R" and (a := read(j["id"])):
            digits = re.findall(r"\d+(?:_\d)?", str(a.get("clip_identifier"))); name = blind[j["blind"]].replace("video_", "")
            return dict(names_the_dataset="rarp" in str(a.get("recognized_source")).lower(), clip_right=name.lstrip("0") in [q.lstrip("0") for q in digits],
                        source=str(a.get("recognized_source"))[:120], clip=str(a.get("clip_identifier"))[:60], confidence=a.get("confidence"))
    return None


def verdict(r):
    low = r["interval"][0]
    if low > BEST_UNRATED:
        return "better than every published model that had no rated recordings of this operation"
    return "follows the surgeons' scores in real operations, whether better than CoRe-DA stays open" if low > 0 else "this set does not show that it follows the surgeons' scores"


def main(folder, rating_file):
    d, jobs, blind, reply, notes = load(folder, rating_file)
    rng = np.random.default_rng(SEED); total = {m: d[m].sum(1) for m in MODELS}
    out = dict(recordings=len(d["grs"]), notes=notes, published=PUBLISHED, raters=dict(lowest=float(d["grs"].min()), highest=float(d["grs"].max()), spearman_with_errors_counted=spearman(d["grs"], d["errors"])), models={})
    for m in MODELS:
        r = evaluate(d, total[m], d[m], FIRST_STUDY[m], rng); r["reading"] = verdict(r)
        r["memory"] = dict(exact_matches=r.pop("exact_matches"), **in_words(lambda i: reply(m, i), d, rng), picture=in_picture(lambda i: reply(m, i), jobs, blind))
        p = (r["memory"].get("guess_from_the_name") or {}).get("p")
        r["memory"]["sign_of_recall"] = bool(r["memory"]["exact_matches"]["p"] < 0.01 or (p is not None and p < 0.01))
        out["models"][m] = r
    both = np.isfinite(total["gpt"]) & np.isfinite(total["gemini"]); g, h, y = total["gpt"][both], total["gemini"][both], d["grs"][both]
    diff = lambda q: spearman(g[q], y[q]) - spearman(h[q], y[q])
    out["gpt_minus_gemini"] = dict(recordings=int(both.sum()), spearman=diff(np.ones(len(y), bool)), interval=leave_one_out(diff, np.arange(len(y))))
    z = lambda v: (v - np.nanmean(v)) / np.nanstd(v)
    out["both_models_averaged"] = {k: v for k, v in evaluate(d, z(total["gpt"]) + z(total["gemini"])).items() if k in ("recordings", "spearman", "interval")}
    y, s, n = d["grs"], d["seconds"], len(d["grs"])
    alone = np.array([np.polyval(np.polyfit(np.delete(s, i), np.delete(y, i), 1), s[i]) for i in range(n)])
    r = spearman(-s, y)
    out["duration"] = dict(shorter_is_better=r, interval=interval(r, n), regression_mean_error=float(np.abs(alone - y).mean()))
    with open(os.path.join(folder, "operations_results.json"), "w", encoding="utf-8") as fh:
        json.dump(out, fh, indent=1)
    f = lambda v: f"{v:.2f}"
    for m, title in MODELS.items():
        r = out["models"][m]; e, q = r["mean_error"], r["memory"]
        print(f"\n{title}, {r['recordings']} operations\n  Spearman {f(r['spearman'])} [{f(r['interval'][0])}, {f(r['interval'][1])}], best published without ratings {BEST_UNRATED}: {r['reading']}")
        print(f"  computed like the models trained on this operation (mean of the four folds): {f(r['inside_the_published_folds']['mean'])} (video only 0.57 to 0.71, with flow and masks 0.80 and 0.85)")
        print(f"  items {f(r['items']['mean'])}, one value per operation {f(r['one_value_per_operation']['spearman'])}, with the raters' error counts {f(r['with_errors_counted'])}, with duration held constant {f(r['duration_held_constant'])}")
        print(f"  mean error raw {f(e['raw'])}, with AIxSuture's recalibration {f(e['first_study_recalibration'])}, with ten rated {f(e['ten_rated'])}, always the mean {f(e['always_the_mean'])}, CoRe-DA 1.93")
        w = q.get("guess_from_the_name") or {}
        print(f"  memory: {q['exact_matches']['observed']} exact totals, {q['exact_matches']['expected']:.1f} expected (p {q['exact_matches']['p']:.3f}, at most {q['exact_matches']['largest_share_recalled']:.1%} recalled); guesses from the names {w.get('spearman')} (p {w.get('p')}); sign of recall: {q['sign_of_recall']}")
    r = out["duration"]; print(f"\nDuration alone, shorter is better: {f(r['shorter_is_better'])} [{f(r['interval'][0])}, {f(r['interval'][1])}], mean error {f(r['regression_mean_error'])}")
    r = out["gpt_minus_gemini"]; print(f"GPT minus Gemini {r['spearman']:+.2f} [{r['interval'][0]:+.2f}, {r['interval'][1]:+.2f}]; both averaged {f(out['both_models_averaged']['spearman'])}")
    return out


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    main(*sys.argv[1:])
