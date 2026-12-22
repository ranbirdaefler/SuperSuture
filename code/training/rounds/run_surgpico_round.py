"""Addendum I: one round of Surg-Pico with a given split instead of the official one.

    python run_surgpico_round.py <rounds.json> <round name> <the same arguments as save_test_predictions.py>

The authors' train.py and the Addendum F hook run unchanged under --protocol official. The only difference is the
list of videos that "official" stands for: it is replaced, before training, by this round's lists.
"""
import json, os, sys

rounds, name = sys.argv[1], sys.argv[2]
want = json.load(open(rounds))["rounds"][name]
HOOK = os.path.join(os.path.expanduser("~"), "work", "surgpico", "hook")
REPO = os.path.join(os.path.expanduser("~"), "work", "surgpico", "repo")
sys.path.insert(0, REPO)
sys.path.insert(0, HOOK)
import data

assert set(data.OFFICIAL) == {"train", "val", "test"}, list(data.OFFICIAL)
everything = sorted(v for part in data.OFFICIAL.values() for v in part)
assert sorted(v for part in want.values() for v in part) == everything and len(everything) == len(set(everything)) == 314
for part in ("train", "val", "test"):
    data.OFFICIAL[part] = list(want[part])
print(f"[round] {name}: videos per part", {k: len(v) for k, v in data.OFFICIAL.items()}, flush=True)
sys.argv = [os.path.join(HOOK, "save_test_predictions.py")] + sys.argv[3:]
import save_test_predictions
save_test_predictions.main()
