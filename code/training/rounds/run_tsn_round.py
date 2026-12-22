"""Addendum I: one round of the AIxSuture authors' TSN with a given split instead of the official one.

    python run_tsn_round.py <rounds.json> <round name> <code_dir> <probs.csv> -- <train.py arguments>

Everything is run_tsn.py (Addendum H). The only difference is which students go to training, validation and test:
the authors' call to random_split still runs first, so the random state is the one their code would have, and its
result is then replaced by the students listed for this round. A student's two videos always stay together.
"""
import json, os, runpy, sys


def install(rounds, name, code):
    """From now on, DatasetHandler objects of the authors' code get this round's students."""
    import pandas as pd
    import torch
    want = json.load(open(rounds))["rounds"][name]
    sys.path.insert(0, code)
    import dataset
    labels = {}
    init = dataset.DatasetHandler.__init__

    def __init__(self, root_path, labels_file_name, *a, **k):
        labels["path"] = labels_file_name
        init(self, root_path, labels_file_name, *a, **k)

    dataset.DatasetHandler.__init__ = __init__
    original = torch.utils.data.random_split

    def random_split(students, lengths, generator=None):
        original(students, lengths, generator=generator)
        owner = pd.read_excel(labels["path"]).drop_duplicates("VIDEO").set_index("VIDEO")["STUDENT"].to_dict()
        position = {s: i for i, s in enumerate(students)}
        out, seen = [], set()
        for part in ("train", "val", "test"):
            ids = sorted({owner[v] for v in want[part]}, key=lambda s: position[s])
            assert not seen & set(ids), "a student is in two parts"
            assert {v for v, s in owner.items() if s in set(ids)} == set(want[part]), "a student's videos are split up"
            seen |= set(ids)
            out.append(torch.utils.data.Subset(students, [position[s] for s in ids]))
        assert len(seen) == len(students), "some students are in no part"
        print(f"[round] {name}: students per part {[len(s.indices) for s in out]}", flush=True)
        return out

    torch.utils.data.random_split = random_split


if __name__ == "__main__":
    install(sys.argv[1], sys.argv[2], sys.argv[3])
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "run_tsn.py")
    sys.argv = [script] + sys.argv[3:]
    runpy.run_path(script, run_name="__main__")
