"""Addendum F: X-AQA-9B on every 32-s window of the 46 official AIxSuture test videos.

    python xaqa_run.py <X-AQA repo> <out dir> [--base-url http://127.0.0.1:8019/v1] [--model X-AQA-9B]

Uses the authors' own code for everything model-facing: the AIxSuture rows of
data/preprocess/process_aixsuture.py (32-s windows, their system prompt and frame budget),
the request builder and client of evaluate/run_vllm.py (temperature 0, seed 42, 2048 tokens)
and the parser of evaluate/evaluate.py (scalar('aixsuture_grs'): the sum of the eight items).
A window whose reply does not parse is sent once more, then dropped and counted.
Writes <out>/xaqa_windows.jsonl (every reply), <out>/xaqa.csv (video, grs_pred = mean over
windows), <out>/xaqa_median.csv (median over windows) and <out>/xaqa_run_info.json.
"""
import argparse, csv, json, statistics, sys, time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument('repo', type=Path)
ap.add_argument('out', type=Path)
ap.add_argument('--base-url', default='http://127.0.0.1:8019/v1')
ap.add_argument('--model', default='X-AQA-9B')
ap.add_argument('--concurrency', type=int, default=8)
ap.add_argument('--limit', type=int, default=0, help='score only this many windows (dry runs)')
ap.add_argument('--build-only', action='store_true', help='build rows and one request body, send nothing')
a = ap.parse_args()
X = a.repo.resolve()
sys.path[:0] = [str(X), str(X / 'evaluate'), str(X / 'data')]
from data.preprocess import process_aixsuture as pa   # noqa: E402
import run_vllm                                        # noqa: E402
import evaluate as ev                                  # noqa: E402

args = argparse.Namespace(model=a.model, base_url=a.base_url, api_key_env='XAQA_NO_KEY',
                          timeout=600, retries=2, frame_scale=1.0)
rows = pa.build('test', None)
videos = sorted({r['sample_id'].split('_')[1] for r in rows})
print(f'{len(rows)} windows from {len(videos)} test videos', flush=True)
if len(videos) != 46:
    raise SystemExit('expected the 46 official test videos; check datasets/AIxSuture/videos')
if a.build_only:
    body = run_vllm.request_body(rows[0], args)
    meta = body.get('media_io_kwargs', {}).get('video', {})
    print('first window:', rows[0]['sample_id'], rows[0]['chat_template_kwargs'], 'frames', meta.get('num_frames'))
    raise SystemExit(0)
if a.limit:
    rows = rows[:a.limit]
a.out.mkdir(parents=True, exist_ok=True)


def score(row):
    out = {'sample_id': row['sample_id'], 'video': row['sample_id'].split('_')[1],
           'start': row['chat_template_kwargs']['video_start'], 'end': row['chat_template_kwargs']['video_end']}
    for attempt in (1, 2):
        res = run_vllm.complete(run_vllm.request_body(row, args), args)
        g = ev.scalar('aixsuture_grs', res['response'], row)
        out.update(attempt=attempt, response=res['response'], finish_reason=res['finish_reason'],
                   usage=res['usage'], service_model=res['service_model'], grs_window=g)
        if g is not None:
            break
    return out


t0 = time.time()
with ThreadPoolExecutor(a.concurrency) as pool, open(a.out / 'xaqa_windows.jsonl', 'w') as fh:
    results = []
    for i, r in enumerate(pool.map(score, rows), 1):
        results.append(r)
        fh.write(json.dumps(r) + '\n'); fh.flush()
        if i % 25 == 0:
            print(f'{i}/{len(rows)} windows, {time.time() - t0:.0f} s', flush=True)
by = {}
for r in results:
    if r['grs_window'] is not None:
        by.setdefault(r['video'], []).append(r['grs_window'])
for name, fn in [('xaqa.csv', statistics.mean), ('xaqa_median.csv', statistics.median)]:
    with open(a.out / name, 'w', newline='') as fh:
        w = csv.writer(fh); w.writerow(['video', 'grs_pred', 'n_windows'])
        for v in videos:
            if v in by:
                w.writerow([v, fn(by[v]), len(by[v])])
dropped = sum(r['grs_window'] is None for r in results)
info = {'windows': len(results), 'dropped_unparsed': dropped, 'retried': sum(r['attempt'] == 2 for r in results),
        'videos_with_score': len(by), 'seconds': round(time.time() - t0), 'model': a.model,
        'service_model': results[0]['service_model'] if results else None}
(a.out / 'xaqa_run_info.json').write_text(json.dumps(info, indent=1))
print(json.dumps(info))
