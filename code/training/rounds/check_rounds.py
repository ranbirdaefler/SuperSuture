"""Addendum I: dry run of the split replacement through the authors' own code. No training.
    python check_rounds.py tsn round1       (TSN environment)
    python check_rounds.py surgpico round1  (Surg-Pico environment)"""
import json, os, sys
here = os.path.dirname(os.path.abspath(__file__)); J = os.path.join(here, "rounds_addendum_I.json")
which, name = sys.argv[1:3]; want = json.load(open(J))["rounds"][name]; home = os.path.expanduser("~")
if which == "tsn":
    import re
    import run_tsn_round
    code = os.path.join(home, "workH", "code"); run_tsn_round.install(J, name, code)
    sys.path.insert(1, os.path.join(here, "stubs"))
    os.chdir(code)
    import dataset
    labels = sys.argv[3]
    h = dataset.DatasetHandler(os.path.join(home, "workH", "frames", "frames_5fps"), labels, num_segments=12, new_length=64,
                               data_split="70_15_15")
    got = {"train": h.train, "val": h.validation, "test": h.test}
    for part, ds in got.items():
        ids = sorted(r.trial for r in ds.videorecord_dataset)
        assert ids == sorted(want[part]), (name, part, len(ids), len(want[part]))
    print("tsn", name, "ok", {p: len(ds.videorecord_dataset) for p, ds in got.items()})
else:
    sys.path.insert(0, os.path.join(home, "work", "surgpico", "repo"))
    import data
    videos, _ = data.read_aixsuture(os.path.join(home, "work", "data", "OSATS.xlsx"), 4)
    assert sorted(v for p in want.values() for v in p) == sorted(v for p in data.OFFICIAL.values() for v in p)
    for part in ("train", "val", "test"):
        data.OFFICIAL[part] = list(want[part])
    (_, tr, va, te), = data.folds(videos, "official", 0)
    u = [{videos[i]["user"] for i in ix} for ix in (tr, va, te)]
    assert not (u[0] & u[1] or u[0] & u[2] or u[1] & u[2]), "a student is in two parts"
    for ix, part in ((tr, "train"), (va, "val"), (te, "test")):
        assert sorted(videos[i]["name"] for i in ix) == sorted(want[part])
        assert all(os.path.exists(os.path.join(home, "work", "surgpico", "clips", videos[i]["name"] + ".npy")) for i in ix)
    print("surgpico", name, "ok", [len(x) for x in (tr, va, te)], "students", [len(x) for x in u])
