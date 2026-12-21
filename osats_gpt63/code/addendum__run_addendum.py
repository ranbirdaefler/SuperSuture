"""
Addendum runner (unattended). Start once: run_addendum.bat
- Addendum B: 60 edited clips (causal test of cited evidence), video tool, high effort
- Addendum C: 46 test videos as 32 fixed frames each, no video tool, high effort
- 4 jobs at a time; hard budget cap CAP_USD; resumable (finished jobs are skipped)
- uploads only blinded files (random names, metadata stripped)
Progress and spend go to log.txt and the console.
"""
import base64, json, os, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

CAP_USD = float(sys.argv[2]) if len(sys.argv) > 2 else 80.0
WORKERS = 4
MODEL = "gpt-6.3-astra"
PRICE_IN, PRICE_CACHED, PRICE_OUT = 8.0, 0.40, 40.0

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)                      # .../llm_pilot/gpt63
RES = os.path.join(HERE, "results")
os.makedirs(RES, exist_ok=True)
lock = threading.RLock()
state = {"spent": 0.0, "reserved": 0.0, "stopped": False}


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with lock, open(os.path.join(HERE, "log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def cost(u):
    u = u or {}
    inp = u.get("input_tokens", 0)
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    return ((inp - cached) * PRICE_IN + cached * PRICE_CACHED + u.get("output_tokens", 0) * PRICE_OUT) / 1e6


def parse_json(text):
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text or "", re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(s)


def main():
    from openai import OpenAI
    client = OpenAI(max_retries=4, timeout=3600)
    jobs = json.load(open(os.path.join(HERE, sys.argv[1] if len(sys.argv) > 1 else "jobs.json")))
    ids_path = os.path.join(HERE, "file_ids.json")
    file_ids = json.load(open(ids_path)) if os.path.exists(ids_path) else {}

    for j in jobs:
        p = os.path.join(RES, j["id"] + ".raw.json")
        if os.path.exists(p):
            state["spent"] += cost(json.load(open(p)).get("usage"))
    log(f"start ({sys.argv[1] if len(sys.argv) > 1 else 'jobs.json'}): {len(jobs)} jobs, already spent ${state['spent']:.2f}, cap ${CAP_USD}")

    def upload(rel):
        with lock:
            if rel in file_ids:
                return file_ids[rel]
        with open(os.path.join(ROOT, rel), "rb") as fh:
            fid = client.files.create(file=(os.path.basename(rel), fh), purpose="user_data").id
        with lock:
            file_ids[rel] = fid
            json.dump(file_ids, open(ids_path, "w"), indent=1)
        return fid

    def frames_content(j):
        parts = []
        for k, t in enumerate(j["times"]):
            with open(os.path.join(ROOT, j["frames_dir"], f"f{k:02d}.jpg"), "rb") as fh:
                b64 = base64.b64encode(fh.read()).decode()
            parts.append({"type": "input_text", "text": f"Frame {k + 1} of {len(j['times'])}, t = {t:.1f} s"})
            parts.append({"type": "input_image", "image_url": f"data:image/jpeg;base64,{b64}", "detail": "auto"})
        return parts

    def run(j):
        out = os.path.join(RES, j["id"] + ".raw.json")
        if os.path.exists(out):
            return
        with lock:
            if state["stopped"] or state["spent"] + state["reserved"] + j["est"] * 1.6 > CAP_USD:
                state["stopped"] = True
                log(f"skip {j['id']}: budget cap")
                return
            state["reserved"] += j["est"] * 1.6
        try:
            prompt = open(os.path.join(HERE, j["prompt"]), encoding="utf-8").read()
            kw = {}
            if j["kind"] == "text":
                content = [{"type": "input_text", "text": prompt}]
            elif j["kind"] == "video":
                content = [{"type": "input_video_reference", "execution": "server", "file_id": upload(j["video"])},
                           {"type": "input_text", "text": prompt}]
                kw["tools"] = [{"type": "video_read", "execution": "server"}]
            else:
                content = frames_content(j) + [{"type": "input_text", "text": prompt}]
            t0 = time.time()
            resp = None
            for attempt in range(3):
                try:
                    resp = client.responses.create(
                        model=MODEL, reasoning={"effort": "high", "summary": "detailed"},
                        input=[{"role": "user", "content": content}], **kw)
                    break
                except Exception as e:
                    log(f"{j['id']}: attempt {attempt + 1} failed: {type(e).__name__}: {str(e)[:200]}")
                    time.sleep(30 * (attempt + 1))
            if resp is None:
                return
            raw = resp.model_dump()
            json.dump(raw, open(out, "w"), indent=1)
            try:
                json.dump(parse_json(resp.output_text), open(out.replace(".raw.", ".parsed."), "w"), indent=1)
            except Exception as e:
                log(f"{j['id']}: JSON parse failed ({e}); raw kept")
            c = cost(raw.get("usage"))
            with lock:
                state["spent"] += c
            log(f"done {j['id']}  ${c:.3f}  {time.time() - t0:.0f}s  total ${state['spent']:.2f}")
        finally:
            with lock:
                state["reserved"] -= j["est"] * 1.6

    with ThreadPoolExecutor(WORKERS) as ex:
        list(ex.map(run, jobs))
    done = sum(os.path.exists(os.path.join(RES, j["id"] + ".raw.json")) for j in jobs)
    log(f"finished: {done}/{len(jobs)} jobs, spent ${state['spent']:.2f}")


if __name__ == "__main__":
    main()
