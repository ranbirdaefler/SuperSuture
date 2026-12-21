"""
Addendum C, open-weights arm: the same 32 frames and prompt, scored by a local
vision-language model through Ollama (default qwen3-vl:8b). Free; runs on your GPU.
Start once: run_ollama.bat   (resumable; results in ollama_results/)
"""
import base64, json, os, re, sys, time
import urllib.error
import urllib.request

MODEL = sys.argv[1] if len(sys.argv) > 1 else "qwen3-vl:8b"
URL = "http://localhost:11434/api/chat"
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
RES = os.path.join(HERE, "ollama_results")
os.makedirs(RES, exist_ok=True)


def parse_json(text):
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text or "", re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(s)


def call(prompt, images):
    body = {"model": MODEL, "stream": False,
            "options": {"temperature": 0, "num_ctx": 49152, "num_predict": 12288},   # 32 frames + prompt = 35,696 tokens; 6,000 cut some replies short
            "messages": [{"role": "user", "content": prompt, "images": images}]}
    req = urllib.request.Request(URL, data=json.dumps(body).encode(), headers={"Content-Type": "application/json"})
    try:
        with urllib.request.urlopen(req, timeout=3600) as r:
            return json.loads(r.read())
    except urllib.error.HTTPError as e:
        detail = e.read().decode("utf-8", "replace")[:500]
        raise RuntimeError(f"HTTP {e.code} from Ollama: {detail}") from None


def main():
    jobs = [j for j in json.load(open(os.path.join(HERE, "jobs.json"))) if j["id"].startswith("C_")]   # the 32-frame sets only
    base = open(os.path.join(HERE, "prompt_frames.md"), encoding="utf-8").read()
    print(f"{len(jobs)} videos, model {MODEL}", flush=True)
    bad_in_a_row = 0
    for n, j in enumerate(jobs, 1):
        out = os.path.join(RES, j["id"] + ".json")
        if os.path.exists(out):
            try:
                if "parsed" in json.load(open(out)):
                    continue          # finished earlier; failed ones are retried
            except Exception:
                pass
        imgs = []
        for k in range(len(j["times"])):
            with open(os.path.join(ROOT, j["frames_dir"], f"f{k:02d}.jpg"), "rb") as fh:
                imgs.append(base64.b64encode(fh.read()).decode())
        labels = "The images, in order, are frames at these times (seconds): " + ", ".join(f"{t:.1f}" for t in j["times"]) + ".\n\n"
        rec = {"job": j["id"], "model": MODEL, "attempts": []}
        t0 = time.time()
        for attempt in range(3):
            try:
                r = call(labels + base, imgs)
                txt = r.get("message", {}).get("content", "")
                rec["attempts"].append({"text": txt, "eval_count": r.get("eval_count"), "prompt_eval_count": r.get("prompt_eval_count")})
                rec["parsed"] = parse_json(txt)
                break
            except Exception as e:
                rec["attempts"].append({"error": f"{type(e).__name__}: {str(e)[:300]}"})
        json.dump(rec, open(out, "w"), indent=1)
        ok = "ok" if "parsed" in rec else "FAILED"
        print(f"[{n}/{len(jobs)}] {j['id']} {ok} {time.time() - t0:.0f}s", flush=True)
        if "parsed" in rec:
            bad_in_a_row = 0
        else:
            print("   last error: " + str(rec["attempts"][-1].get("error") or "reply was not valid JSON")[:500], flush=True)
            ollama_refused = "from Ollama" in str(rec["attempts"][-1].get("error", "")) or "URLError" in str(rec["attempts"][-1].get("error", ""))
            bad_in_a_row = bad_in_a_row + 1 if ollama_refused else 0
            if bad_in_a_row >= 2:
                print("Stopping: Ollama rejected two videos in a row. Copy the error above to Claude.", flush=True)
                return
    print("finished", flush=True)


if __name__ == "__main__":
    main()
