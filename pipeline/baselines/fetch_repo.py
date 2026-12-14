"""Download a public GitHub repo at a pinned commit into third_party/ (no git needed).

    python pipeline/baselines/fetch_repo.py ShunsukeKikuchi/oss25_sol fe04be7b72c594c57586400f854cd85a3336983d oss25_sol
"""
import io
import shutil
import sys
import urllib.request
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]


def main():
    repo, sha, name = sys.argv[1:4]
    dst = ROOT / "third_party" / name
    stamp = dst / ".commit"
    if stamp.exists() and stamp.read_text().strip() == sha:
        print(f"{name} already at {sha[:7]}"); return
    print(f"downloading {repo} @ {sha[:7]} ...")
    data = urllib.request.urlopen(f"https://codeload.github.com/{repo}/zip/{sha}").read()
    shutil.rmtree(dst, ignore_errors=True)
    tmp = ROOT / "third_party" / f"_{name}_tmp"
    shutil.rmtree(tmp, ignore_errors=True)
    zipfile.ZipFile(io.BytesIO(data)).extractall(tmp)
    (inner,) = list(tmp.iterdir())
    inner.rename(dst); tmp.rmdir()
    stamp.write_text(sha)
    print(f"-> {dst}")


if __name__ == "__main__":
    main()
