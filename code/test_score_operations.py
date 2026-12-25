"""Checks score_operations.py on made-up run folders and made-up rating files where the right answers are known. No real rating is used."""
import csv, json, math, os, shutil, sys, tempfile
import numpy as np, openpyxl
from scipy.stats import rankdata, spearmanr, pearsonr, t as student
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
import score_operations as S
S.RATING_FILE = ""                                                        # the made-up file has another hash
def make(folder, seed, noise=(1.6, 2.4), recall=0.0, missing=0, unfinished=False, know=False):
    r = np.random.default_rng(seed); shutil.rmtree(folder, ignore_errors=True)
    for p in ("results_gpt", "results_gemini"): os.makedirs(f"{folder}/{p}")
    names = sorted(S.FOLD); rows, jobs, truth = [], [], {}
    wb = openpyxl.Workbook(); ws = wb.active; ws.append(["Task_Subject", *S.ITEMS.values(), "MGEARS", "Errors per run"])
    for i, n in enumerate(names):
        skill = r.normal(0, 1); items = np.clip(np.round(3.9 + 0.5 * skill + r.normal(0, 0.45, 6)), 1, 5).astype(int); blind = f"{i:012x}"; sec = 256 - 60 * skill + r.normal(0, 60)
        truth[n] = dict(items=items, errors=float(max(0, round(8 - 2 * skill + r.normal(0, 3)))), blind=blind, seconds=round(max(100, sec), 2))
        rows.append(dict(dataset="rarp", exercise="suturing", name=n, use="test", blind=blind, seconds=f"{truth[n]['seconds']:.2f}"))
        jobs.append(dict(id=f"V_{blind}", arm="V", prompt="prompts/rarp_suturing.md", blind=blind))
        for m, sd in zip(S.MODELS, noise):
            x = np.round(2 * (3.0 + 0.6 * (items - 3.9) + r.normal(0, sd / 6) + r.normal(0, 0.3, 6))) / 2
            if r.random() < recall: x = items.astype(float)
            x = np.clip(x, 1, 5); truth[n][m] = x
            if missing and m == "gemini" and i < missing:
                truth[n][m] = None
                for k in (1, 2, 3): open(f"{folder}/results_{m}/V_{blind}.try{k}.raw.json", "w").write("{}")
                continue
            json.dump({"scores": {k: {"score": float(v)} for k, v in zip(S.ITEMS, x)}}, open(f"{folder}/results_{m}/V_{blind}.parsed.json", "w"))
    order = list(names); r.shuffle(order)
    for n in order:                                                       # the rating file has another order and another spelling of the names
        a, *b = n.replace("video_", "").split("_"); said = ("video_" if n == "video_29_1" else "video ") + "_".join([str(int(a)), *b]); t = truth[n]
        ws.append([said, *[int(v) for v in t["items"]], int(t["items"].sum()), t["errors"]])
    wb.save(f"{folder}/ratings.xlsx")
    jobs.append(dict(id="R_" + rows[4]["blind"], arm="R", prompt="prompts/picture_rarp.md", blind=rows[4]["blind"]))
    rows.append(dict(dataset="rarp", exercise="suturing", name="video_05", use="check", blind="f" * 12, seconds="100.00")); jobs.append(dict(id="T_" + "f" * 12, arm="T", prompt="prompts/rarp_suturing.md", blind="f" * 12))
    for m in S.MODELS:
        json.dump(dict(recognized_source="SAR-RARP50" if recall else "unknown", clip_identifier=names[4] if recall else "unknown", confidence="none"), open(f"{folder}/results_{m}/R_{rows[4]['blind']}.parsed.json", "w"))
        json.dump({"scores": {}}, open(f"{folder}/results_{m}/T_{'f' * 12}.parsed.json", "w"))
        for i, body in (("P_words_rarp_recall", dict(dataset_facts="x", recall_confidence="none", ids={n: {"grs": "unknown"} for n in names})),
                        ("P_words_rarp_guess", dict(guesses=[dict(id=n, grs=float((truth[n]["items"].sum() if know else 23) + r.normal(0, 1.5))) for n in names], based_on_knowledge="no"))):
            json.dump(body, open(f"{folder}/results_{m}/{i}.parsed.json", "w"))
            if m == "gpt": jobs.append(dict(id=i, arm="P", prompt=f"prompts/{i[2:]}.md"))
    if unfinished: os.remove(f"{folder}/results_gpt/{jobs[5]['id']}.parsed.json")
    json.dump(jobs, open(f"{folder}/jobs.json", "w"))
    with open(f"{folder}/map.csv", "w", newline="") as fh: w = csv.DictWriter(fh, list(rows[0])); w.writeheader(); w.writerows(rows)
    return truth
F = tempfile.mkdtemp() + "/run"; go = lambda: S.main(F, f"{F}/ratings.xlsx")
T = make(F, 1); out = go(); N = sorted(T); col = lambda k: np.array([T[n][k] for n in N])
y, x, h = col("items").sum(1).astype(float), col("gpt").sum(1), col("gemini").sum(1); sec, err = col("seconds"), col("errors"); a = out["models"]["gpt"]; r = spearmanr(x, y)[0]
assert abs(a["spearman"] - r) < 1e-12 and a["recordings"] == 33
half = 1.959964 * math.sqrt((1 + r * r / 2) / 30); assert np.allclose(a["interval"], [math.tanh(math.atanh(r) - half), math.tanh(math.atanh(r) + half)])
folds = [["video_" + k for k in f.split()] for f in S.FOLDS]; assert sorted(sum(folds, [])) == N and [len(f) for f in folds] == [9, 8, 8, 8]
assert abs(a["inside_the_published_folds"]["mean"] - np.mean([spearmanr([T[n]["gpt"].sum() for n in f], [T[n]["items"].sum() for n in f])[0] for f in folds])) < 1e-12
assert abs(a["items"]["mean"] - np.mean([spearmanr(col("gpt")[:, i], col("items")[:, i])[0] for i in range(6)])) < 1e-12
assert abs(a["with_errors_counted"] - spearmanr(x, err)[0]) < 1e-12
res = lambda v: rankdata(v) - np.polyval(np.polyfit(rankdata(sec), rankdata(v), 1), rankdata(sec)); assert abs(a["duration_held_constant"] - pearsonr(res(x), res(y))[0]) < 1e-9
assert abs(a["mean_error"]["raw"] - np.abs(x - y).mean()) < 1e-12 and abs(a["mean_error"]["first_study_recalibration"] - np.abs(-6.049 * .75 + 1.189 * x - y).mean()) < 1e-9 and abs(a["mean_error"]["always_the_mean"] - np.abs(y - y.mean()).mean()) < 1e-12
pairs = [["video_15_1", "video_15_2"], ["video_17_1", "video_17_2"], ["video_29_1", "video_29_2"]]; alone = [n for n in N if n not in sum(pairs, [])]
two = lambda f: [f(n) for n in alone] + [np.mean([f(n) for n in p]) for p in pairs]
assert a["one_value_per_operation"]["operations"] == 30 and abs(a["one_value_per_operation"]["spearman"] - spearmanr(two(lambda n: T[n]["gpt"].sum()), two(lambda n: T[n]["items"].sum()))[0]) < 1e-12
full = spearmanr(x, y)[0] - spearmanr(h, y)[0]; loo = np.array([spearmanr(np.delete(x, i), np.delete(y, i))[0] - spearmanr(np.delete(h, i), np.delete(y, i))[0] for i in range(33)]); q = student.ppf(.975, 32) * math.sqrt(32 / 33 * ((loo - loo.mean()) ** 2).sum())
assert np.allclose(out["gpt_minus_gemini"]["interval"], [full - q, full + q]) and abs(out["gpt_minus_gemini"]["spearman"] - full) < 1e-12
assert not a["memory"]["sign_of_recall"] or a["memory"]["exact_matches"]["p"] < .01
assert "items" not in open(f"{F}/operations_results.json").read() or not any(n in open(f"{F}/operations_results.json").read().replace(json.dumps(out["notes"]), "") for n in ("video_33", "video_50"))
print("\nnumbers agree with an independent calculation")
make(F, 2, recall=0.5); b = go()["models"]["gpt"]["memory"]; assert b["sign_of_recall"] and b["picture"]["names_the_dataset"] and b["picture"]["clip_right"]; print("\nhalf of the ratings recalled: found, p", b["exact_matches"]["p"])
make(F, 3, know=True); b = go()["models"]["gpt"]["memory"]; assert b["sign_of_recall"] and b["guess_from_the_name"]["p"] < .01; print("\nguesses from the names that follow the scores are found")
make(F, 4, missing=3); b = go(); assert b["models"]["gemini"]["recordings"] == 30 and len(b["notes"]["missing_replies"]["gemini"]) == 3 and b["gpt_minus_gemini"]["recordings"] == 30; print("\nmissing replies are left out")
for k in ("unfinished run", "wrong rating file"):
    make(F, 5, unfinished=k.startswith("unf"))
    if k.startswith("wrong"): S.RATING_FILE = "0"
    try: go(); raise AssertionError
    except SystemExit as e: print(f"\n{k}:", e)
