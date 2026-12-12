"""Download the extra public datasets into data/external/ (run on the PC; download_datasets.bat calls this).

    python pipeline/download_datasets.py                 # all three
    python pipeline/download_datasets.py mavis misaw     # just some

  mavis     KIST-HARILAB/MAVIS (Hugging Face)       ~7.9 GB  CC BY-NC 4.0  needle/thread/tool masks, microscope
  misaw     KIST-HARILAB/MISAW-Seg (Hugging Face)   ~1 GB    CC BY-NC 4.0  needle/thread/needle-holder masks
  surgpose  SurgPose, Zenodo record 15278516        ~23 GB   CC BY 4.0     7 keypoints per robotic tool

Re-running resumes: finished files are skipped. If Hugging Face says a dataset is gated, open its page, accept the
terms while signed in, then run `.venv\\Scripts\\hf auth login` once (paste a read token from
huggingface.co/settings/tokens) and run the .bat again. NC = research and papers only, not a product.
"""
from __future__ import annotations

import json
import sys
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
EXT = ROOT / "data" / "external"
HF = {"mavis": "KIST-HARILAB/MAVIS", "misaw": "KIST-HARILAB/MISAW-Seg"}
ZENODO = {"surgpose": "15278516"}


def hf(name: str, repo: str) -> bool:
    from huggingface_hub import snapshot_download
    try:
        from huggingface_hub.errors import GatedRepoError, RepositoryNotFoundError
    except ImportError:  # older hub
        from huggingface_hub.utils import GatedRepoError, RepositoryNotFoundError
    dest = EXT / name
    print(f"\n=== {name}: {repo} -> {dest}")
    try:
        snapshot_download(repo_id=repo, repo_type="dataset", local_dir=str(dest), max_workers=4)
    except GatedRepoError:
        print(f"  GATED: open https://huggingface.co/datasets/{repo} , sign in, accept the terms,\n"
              f"  then run  .venv\\Scripts\\hf auth login  once and start the .bat again.")
        return False
    except RepositoryNotFoundError:
        print(f"  not found or needs a login: run  .venv\\Scripts\\hf auth login  and try again")
        return False
    print(f"  done: {name}")
    return True


def zenodo(name: str, rec: str) -> bool:
    dest = EXT / name; dest.mkdir(parents=True, exist_ok=True)
    print(f"\n=== {name}: zenodo.org/records/{rec} -> {dest}")
    meta = json.load(urllib.request.urlopen(f"https://zenodo.org/api/records/{rec}"))
    files = meta.get("files", [])
    tot = sum(f["size"] for f in files)
    print(f"  {len(files)} files, {tot / 1e9:.1f} GB, licence: {meta.get('metadata', {}).get('license', {}).get('id', '?')}")
    for i, f in enumerate(files, 1):
        out = dest / f["key"]; size = f["size"]
        have = out.stat().st_size if out.exists() else 0
        if have == size:
            continue
        url = f["links"]["self"]
        req = urllib.request.Request(url, headers={"Range": f"bytes={have}-"} if have else {})
        print(f"  [{i}/{len(files)}] {f['key']} ({size / 1e9:.2f} GB){' resuming' if have else ''}")
        with urllib.request.urlopen(req) as r, open(out, "ab" if have else "wb") as w:
            if have and r.status != 206:  # server ignored the range: start over
                w.seek(0); w.truncate()
            while True:
                b = r.read(1 << 22)
                if not b:
                    break
                w.write(b)
        if out.stat().st_size != size:
            print(f"  size mismatch on {f['key']}: run again to resume"); return False
    print(f"  done: {name} (zips are kept as downloaded; unzip when we need them)")
    return True


def main() -> None:
    want = [a.lower() for a in sys.argv[1:]] or ["misaw", "mavis", "surgpose"]
    EXT.mkdir(parents=True, exist_ok=True)
    ok = {}
    for n in want:
        try:
            ok[n] = hf(n, HF[n]) if n in HF else zenodo(n, ZENODO[n]) if n in ZENODO else print("unknown:", n)
        except Exception as e:  # keep going with the others
            print(f"  {n} failed: {e}\n  run the .bat again to resume"); ok[n] = False
    print("\nsummary:", ", ".join(f"{n} {'OK' if v else 'NOT DONE'}" for n, v in ok.items()))


if __name__ == "__main__":
    main()
