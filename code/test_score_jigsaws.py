"""Checks score_jigsaws.py on made-up JIGSAWS folders where the right answers are known. No real rating is used."""
import csv, json, math, os, shutil, sys, tempfile
import numpy as np
from scipy.stats import spearmanr, t as student
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_jigsaws as S
N = {"suturing": 39, "knot_tying": 36, "needle_passing": 28}
def make(folder, seed, noise=(2.5, 3.5), recall=0.0, whole=(0.2, 0.9), missing=0, unfinished=False):
    r = np.random.default_rng(seed); shutil.rmtree(folder, ignore_errors=True)
    for p in ("results_gpt", "results_gemini", "jigsaws"): os.makedirs(f"{folder}/{p}")
    level = dict(zip("BCDEFGHI", r.normal(0, 1, 8))); rows, jobs, truth = [], [], {}
    for ex, n in N.items():
        lines = []
        for name in [f"{S.FILES[ex]}_{s}00{k}" for k in range(1, 6) for s in "BCDEFGHI"][:n]:
            skill = level[name.split("_")[-1][0]] * 0.9 + r.normal(0, 0.6)
            items = np.clip(np.round(3.2 + 0.75 * skill + r.normal(0, 0.5, 6)), 1, 5).astype(int); blind = f"{len(rows):012x}"
            lines.append("\t".join([name, "N", str(items.sum())] + [str(v) for v in items])); truth[name] = items
            sec = 110 - 18 * skill + r.normal(0, 14); rows.append(dict(dataset="jigsaws", exercise=ex, name=name, use="test", blind=blind, seconds=f"{sec:.2f}"))
            jobs.append(dict(id=f"V_{blind}", arm="V", prompt=f"prompts/jigsaws_{ex}.md", blind=blind))
            for m, sd, w in zip(S.MODELS, noise, whole):
                x = 2.6 + 0.55 * (items - 3.2) + r.normal(0, sd / 6) + r.normal(0, 0.3, 6); x = np.where(r.random(6) < w, np.round(x), np.round(2 * x) / 2)
                if r.random() < recall: x = items.astype(float)
                x = np.clip(x, 1, 5)
                if missing and m == "gemini" and len(rows) <= missing:
                    for k in (1, 2, 3): open(f"{folder}/results_{m}/V_{blind}.try{k}.raw.json", "w").write("{}")
                    continue
                json.dump({"osats": {k: {"score": float(v)} for k, v in zip(S.ITEMS, x)}}, open(f"{folder}/results_{m}/V_{blind}.parsed.json", "w"))
        open(f"{folder}/jigsaws/meta_file_{S.FILES[ex]}.txt", "w").write("\n".join(lines) + "\n\n")
    for k, s in enumerate("BCDEFGHI"):
        row = next(q for q in rows if q["name"] == f"Suturing_{s}001"); jobs.append(dict(id=f"R_{row['blind']}", arm="R", prompt="prompts/picture_jigsaws.md", blind=row["blind"]))
        for m in S.MODELS: json.dump(dict(surgeon=s if k < (6 if recall else 1) else "Z", trial="1", recognized_source="JIGSAWS" if recall else "unknown"), open(f"{folder}/results_{m}/R_{row['blind']}.parsed.json", "w"))
    names = [q["name"] for q in rows]
    for i, body in (("P_words_jigsaws_recall", dict(dataset_facts="x", recall_confidence="none", ids={n: {"grs": "unknown"} for n in names[:30]})),
                    ("P_words_jigsaws_guess", dict(guesses=[dict(id=n, grs=float(np.clip(18 + 4 * level[n.split('_')[-1][0]] + r.normal(0, 1), 6, 30))) for n in names], based_on_knowledge="no"))):
        jobs.append(dict(id=i, arm="P", prompt=f"prompts/{i[2:]}.md"))
        for m in S.MODELS: json.dump(body, open(f"{folder}/results_{m}/{i}.parsed.json", "w"))
    if unfinished: os.remove(f"{folder}/results_gpt/{jobs[5]['id']}.parsed.json")
    json.dump(jobs, open(f"{folder}/jobs.json", "w"))
    with open(f"{folder}/map.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return truth, {q["name"]: q for q in rows}
F = tempfile.mkdtemp() + "/run"
truth, rows = make(F, 1); out = S.main(F)
# the same numbers from scipy and a plain loop
names = sorted(truth); y = np.array([truth[n].sum() for n in names]); x = np.array([sum(v["score"] for v in json.load(open(f"{F}/results_gpt/V_{rows[n]['blind']}.parsed.json"))["osats"].values()) for n in names])
s = np.array([n.split("_")[-1][0] for n in names]); a = out["models"]["gpt"]
assert abs(a["spearman"] - spearmanr(x, y)[0]) < 1e-12
z = [math.atanh(spearmanr(x[s != g], y[s != g])[0]) for g in "BCDEFGHI"]; se = math.sqrt(7 / 8 * sum((v - np.mean(z)) ** 2 for v in z)); c = math.atanh(spearmanr(x, y)[0]); q = student.ppf(.975, 7) * se
assert np.allclose(a["interval"], [math.tanh(c - q), math.tanh(c + q)])
assert abs(a["mean_error"]["raw"] - np.abs(x - y).mean()) < 1e-12 and abs(a["mean_error"]["first_study_recalibration"] - np.abs(-6.049 * .75 + 1.189 * x - y).mean()) < 1e-9
e = np.array([rows[n]["exercise"] for n in names]); loop = np.mean([np.arctanh(np.mean([spearmanr(x[(e == k) & (s == g)], y[(e == k) & (s == g)])[0] for g in "BCDEFGHI" if ((e == k) & (s == g)).sum() > 2 and np.ptp(y[(e == k) & (s == g)]) > 0 and np.ptp(x[(e == k) & (s == g)]) > 0])) for k in N])
assert abs(a["as_trained_models"]["by_surgeon"]["average"] - math.tanh(loop)) < 1e-9
print("\nnumbers agree with an independent calculation")
make(F, 2, recall=0.2); b = S.main(F)["models"]["gpt"]["memory"]; assert b["sign_of_recall"] and b["exact_matches"]["p"] < 1e-4; print("\n20% recalled ratings are found, estimate of the largest share", b["exact_matches"]["largest_share_recalled"])
make(F, 3, missing=4); m = S.main(F)["models"]["gemini"]; assert m["recordings"] == 99; print("\nmissing replies are left out")
make(F, 4, unfinished=True)
try: S.main(F); raise AssertionError
except SystemExit as err: print("\nunfinished run:", err)
