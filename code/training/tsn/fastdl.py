"""Download the files listed in urls.txt (url<TAB>name) in parallel byte ranges, then check md5.txt.

    python3 fastdl.py <dir> [connections]

Zenodo serves about 2 MB/s per connection, so each file is fetched as 256 MB ranges over many
connections and written in place; finished ranges are remembered in <name>.parts, so a rerun resumes.
"""
import hashlib, os, sys, threading, time, urllib.request
from concurrent.futures import ThreadPoolExecutor

D = sys.argv[1]
N = int(sys.argv[2]) if len(sys.argv) > 2 else 48
CHUNK = 256 * 2**20
files = [l.rstrip('\n').split('\t') for l in open(os.path.join(D, 'urls.txt')) if l.strip()]
md5 = dict(reversed(l.split(None, 1)) for l in open(os.path.join(D, 'md5.txt')).read().splitlines())
md5 = {k.strip(): v for k, v in md5.items()}
lock = threading.Lock()
done_bytes = [0]


def size_of(url):
    req = urllib.request.Request(url, headers={'Range': 'bytes=0-0'})
    with urllib.request.urlopen(req, timeout=60) as r:
        return int(r.headers['Content-Range'].split('/')[-1])


def fetch(url, path, lo, hi, parts):
    for attempt in range(10):
        try:
            req = urllib.request.Request(url, headers={'Range': f'bytes={lo}-{hi}'})
            with urllib.request.urlopen(req, timeout=120) as r, open(path, 'r+b') as fh:
                fh.seek(lo)
                got = 0
                while True:
                    b = r.read(1 << 20)
                    if not b:
                        break
                    fh.write(b); got += len(b)
            if got != hi - lo + 1:
                raise IOError(f'short read {got}')
            with lock:
                with open(parts, 'a') as p:
                    p.write(f'{lo}\n')
                done_bytes[0] += got
            return
        except Exception as e:  # retry the whole range
            time.sleep(3 + 3 * attempt)
    raise RuntimeError(f'failed {path} {lo}-{hi}')


jobs = []
for url, name in files:
    path, parts = os.path.join(D, name), os.path.join(D, name + '.parts')
    n = size_of(url)
    if not os.path.exists(path) or os.path.getsize(path) != n:
        with open(path, 'wb') as fh:
            fh.truncate(n)
        open(parts, 'w').close()
    have = set(int(x) for x in open(parts).read().split()) if os.path.exists(parts) else set()
    for lo in range(0, n, CHUNK):
        if lo not in have:
            jobs.append((url, path, lo, min(lo + CHUNK, n) - 1, parts))
total = sum(j[3] - j[2] + 1 for j in jobs)
print(f'{len(files)} files, {len(jobs)} ranges, {total / 1e9:.1f} GB to fetch over {N} connections', flush=True)
t0 = time.time()


def report():
    while done_bytes[0] < total:
        time.sleep(60)
        el = time.time() - t0
        print(f'{done_bytes[0] / 1e9:.1f} / {total / 1e9:.1f} GB, {done_bytes[0] / el / 1e6:.0f} MB/s', flush=True)


threading.Thread(target=report, daemon=True).start()
with ThreadPoolExecutor(N) as pool:
    for f in [pool.submit(fetch, *j) for j in jobs]:
        f.result()
bad = []
for url, name in files:
    h = hashlib.md5()
    with open(os.path.join(D, name), 'rb') as fh:
        for b in iter(lambda: fh.read(1 << 24), b''):
            h.update(b)
    if h.hexdigest() != md5[name]:
        bad.append(name)
print('md5 mismatch: ' + ', '.join(bad) if bad else 'all md5 OK', flush=True)
sys.exit(1 if bad else 0)
