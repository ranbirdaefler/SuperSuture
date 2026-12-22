"""
Addendum J runner: Gemini 4 Carbon on the videos GPT-6.3 has already scored. Start it with 1_test.bat or 2_run.bat.

    run_gemini.py test          one development video at the normal price, prints what it cost
    run_gemini.py run 100       everything in jobs.json through Google's batch queue (half price), stops itself before $100

Arm V  the same 126 blinded clips and the same prompt file as GPT-6.3's main run. Gemini chooses what to look at
       (agentic video mode), as GPT-6.3 did with its video tool.
Arm W  the same 120 labelled frames per test video and the same prompt file as GPT-6.3's 120-frame run.
Leakage checks, each with the files and prompt GPT-6.3 received:
Arm P  what it recalls of the dataset and of 30 recordings, whether it recognises 2 videos, forced guesses for the 46 test videos
Arm M  the 46 test videos with the handwritten identifier blurred, own viewing as in arm V
Arm F  the last three frames of the 46 test videos
Thinking level high, everything else at Google's defaults, no system prompt. The normal, flex and batch tiers run the same model.
The run can be closed and started again at any time: finished jobs are skipped and queued batches are collected (batches.json).
Clips are deleted from Google after use. The API key is read from GEMINI_API_KEY or typed into this window, and is never
written to a file.
"""
import base64, getpass, hashlib, json, os, random, re, sys, threading, time
from concurrent.futures import ThreadPoolExecutor

MODEL = "gemini-4-carbon"
PRICES = {"standard": (4.0, 0.20, 20.0), "batch": (2.0, 0.20, 10.0)}       # US$ per million tokens: new input, cached input, output
GUESS = {"V": 0.5, "W": 0.45, "F": 0.2, "P": 0.3}                          # US$ to set aside per job until real prices are known
TOKENS = {"V": 30_000, "W": 150_000, "F": 6_000, "P": 30_000}              # cautious input tokens per job, for the queue limit
QUEUE = 4_500_000                                                          # Google queues at most 5 million tokens per model for a new account
GROUP = {"V": 45, "W": 15, "F": 46, "P": 4}                                # requests per batch
WORKERS = 4
ITEMS = ["RESPECT", "MOTION", "INSTRUMENT", "SUTURE", "FLOW", "KNOWLEDGE", "PERFORMANCE", "FINAL_QUALITY"]
HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.environ.get("GEMINI_ARM_ROOT") or os.path.dirname(HERE)            # ...\gpt63
RES = os.path.join(HERE, "results")
BOOK = os.path.join(HERE, "batches.json")
SPEED = float(os.environ.get("GEMINI_ARM_SPEED", 1))                         # below 1 only in the offline test
os.makedirs(RES, exist_ok=True)
lock = threading.RLock()
state = {"spent": 0.0, "price": {k: [] for k in GUESS}, "stopped": "", "refused": 0}


def kind(j):
    """Jobs that should cost about the same: V watches a whole video, W 120 frames, F three frames, P a short question."""
    return {"T": "V", "M": "V"}.get(j["arm"], j["arm"])


def log(msg):
    line = time.strftime("%H:%M:%S ") + msg
    print(line, flush=True)
    with lock, open(os.path.join(HERE, "log.txt"), "a", encoding="utf-8") as fh:
        fh.write(line + "\n")


def cost(raw, tier=None):
    """US$ for one reply at the tier it was sent on, or at another tier."""
    u = raw.get("usage_metadata") or {}
    n = lambda k: u.get(k) or 0
    cached = n("cached_content_token_count")
    fresh = max(n("prompt_token_count") + n("tool_use_prompt_token_count") - cached, 0)
    a, b, c = PRICES[tier or raw["requested"]["service_tier"]]
    return (fresh * a + cached * b + (n("thoughts_token_count") + n("candidates_token_count")) * c) / 1e6


def estimate(k):
    """US$ to expect for a job of this kind at the batch price: the mean of the finished ones, or a cautious first guess."""
    d = state["price"][k]
    return sum(d) / len(d) if d else GUESS[k]


def answer_text(raw):
    c = (raw.get("candidates") or [{}])[0]
    return "".join(p["text"] for p in (c.get("content") or {}).get("parts") or [] if p.get("text") and not p.get("thought"))


def parse_json(text, scores=True):
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text or "", re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    j = json.loads(s)
    for k in ITEMS if scores else []:
        if not 1 <= float(j["osats"][k]["score"]) <= 5:
            raise ValueError(f"{k} is outside 1 to 5")
    return j


def snake(o):
    """Google's file results use camelCase names, its package snake_case. One spelling for all saved replies."""
    if isinstance(o, dict):
        return {re.sub(r"(?<=[a-z0-9])([A-Z])", r"_\1", k).lower(): snake(v) for k, v in o.items()}
    return [snake(v) for v in o] if isinstance(o, list) else o


raw_path = lambda j, n: os.path.join(RES, f"{j['id']}.try{n}.raw.json")
parsed_path = lambda j: os.path.join(RES, f"{j['id']}.parsed.json")
done = lambda j: os.path.exists(parsed_path(j))
spent_up = lambda j: os.path.exists(raw_path(j, 3))                          # three replies without usable JSON


def save_reply(j, raw, tier):
    """Keep the reply as it came, add its price, and write the parsed answer if it is valid JSON. True if it is."""
    seen = "AGENTIC" if "video" in j else f"{len(j['times'])} frames" if "times" in j else "none"
    raw["requested"] = dict(model=MODEL, service_tier=tier, thinking_level="HIGH", arm=j["arm"], video_mode=seen, date=time.strftime("%Y-%m-%dT%H:%M:%S%z"))
    n = next(n for n in (1, 2, 3) if not os.path.exists(raw_path(j, n)))
    json.dump(raw, open(raw_path(j, n), "w", encoding="utf-8"), indent=1)
    with lock:
        state["spent"] += cost(raw)
        state["price"][kind(j)].append(cost(raw, "batch"))
    try:
        parsed = parse_json(answer_text(raw), scores=j["arm"] != "P")
    except Exception as e:
        log(f"{j['id']}: reply {n} is not usable ({type(e).__name__}: {str(e)[:80]})" + ("" if n < 3 else ", reported as missing"))
        return False
    json.dump(parsed, open(parsed_path(j), "w", encoding="utf-8"), indent=1)
    return True


def load_prompts(jobs):
    out = {}
    for j in jobs:
        if j["prompt"] not in out:
            b = open(os.path.join(ROOT, *j["prompt"].split("/")), "rb").read()
            if hashlib.sha256(b).hexdigest() != j["prompt_sha256"]:
                sys.exit(f"{j['prompt']} is not the prompt GPT-6.3 received. Nothing was sent.")
            out[j["prompt"]] = b.decode("utf-8")
    return out


def make_client():
    """The video mode needs a recent Google package, which needs Python 3.11 or newer. Checked before anything is asked or sent."""
    try:
        from google import genai
        from google.genai import types
        types.MediaProcessing.AGENTIC
    except (ImportError, AttributeError):
        sys.exit("Google's package is missing or too old here. Start this with 1_test.bat, which sets up the right one. Nothing was sent.")
    key = os.environ.get("GEMINI_API_KEY") or getpass.getpass("Paste your Gemini API key (it will not be shown): ")
    if not key.strip():
        sys.exit("No key given.")
    opts = dict(timeout=40 * 60 * 1000, api_version="v1beta")
    if os.environ.get("GEMINI_ARM_BASE_URL"):            # used only by the offline test
        opts["base_url"] = os.environ["GEMINI_ARM_BASE_URL"]
    return genai.Client(api_key=key.strip(), vertexai=False, http_options=types.HttpOptions(**opts))


def patient(what, fn, tries=14, full=None):
    """Repeat a call while Google is busy. Anything else is a refusal, and a third refusal stops the whole run.
    full: a word in Google's message that means the queue is full, answered with 'full' at once."""
    from google.genai import errors
    wait = 20.0
    for _ in range(tries):
        if state["stopped"]:
            return None
        try:
            return fn()
        except errors.APIError as e:
            text = str(e.message)
            if e.code == 429 and re.search(r"free.?tier", text, re.I):
                state["stopped"] = "this key is on Google's free tier, which may use the clips to improve its products. Turn on billing for the key's project first"
            elif e.code == 429 and full and re.search(full, text, re.I):
                log(f"{what}: not queued yet ({text[:200]})")
                return "full"
            if state["stopped"] or e.code not in (408, 429, 500, 502, 503, 504):
                why = state["stopped"] or f"{what} refused with {e.code} {e.status}: {text[:700]}"
                with lock:
                    state["refused"] += 1
                    if state["refused"] >= 3:
                        state["stopped"] = why
                log(("STOPPED. " if state["stopped"] else "") + why)
                return None
            log(f"{what}: Google is busy ({e.code} {text[:120]}), trying again in {wait:.0f} s")
        except Exception as e:                           # dropped connection, timeout
            log(f"{what} failed ({type(e).__name__}), trying again in {wait:.0f} s")
        time.sleep(wait * SPEED * (0.8 + 0.4 * random.random()))
        wait = min(wait * 1.8, 600)
    log(f"gave up on {what} for now")
    return None


def upload(client, j):
    """Send one blinded clip and wait until Google has read it. Returns its name and address there."""
    from google.genai import types
    path = os.path.join(ROOT, *j["video"].split("/"))
    f = patient(f"{j['id']}: upload", lambda: client.files.upload(file=path, config=types.UploadFileConfig(mime_type="video/mp4", display_name=j["blind"])))
    state_name = lambda: getattr(f.state, "name", str(f.state))
    t0 = time.time()
    while f and state_name() == "PROCESSING" and time.time() - t0 < 900:
        time.sleep(4 * SPEED)
        f = patient(f"{j['id']}: file check", lambda: client.files.get(name=f.name)) or f
    if f and state_name() == "ACTIVE":
        return dict(name=f.name, uri=f.uri, at=time.time())
    if f:
        log(f"{j['id']}: Google did not accept the clip")
        remove(client, f.name)
    return None


def remove(client, name):
    try:
        client.files.delete(name=name)
    except Exception:
        log(f"could not delete {name} from Google (it expires there after 48 hours)")


def tidy(client, names, keep):
    """Delete clips that an interrupted run left at Google. Only files uploaded by this runner are touched."""
    try:
        left = [g.name for g in client.files.list() if g.display_name in names and g.name not in keep]
        for name in left:
            remove(client, name)
        if left:
            log(f"deleted {len(left)} clip(s) left at Google by an interrupted run")
    except Exception as e:
        log(f"could not look for left-over clips at Google ({type(e).__name__}); they expire there after 48 hours")


def request(j, prompts, clip):
    """The user turn in the order GPT-6.3 received it, as Google's REST format."""
    parts = []
    for k, t in enumerate(j.get("times") or []):
        with open(os.path.join(ROOT, *j["frames_dir"].split("/"), f"f{k:02d}.jpg"), "rb") as fh:
            img = base64.b64encode(fh.read()).decode()
        parts += [{"text": f"Frame {k + 1} of {len(j['times'])}, t = {t:.1f} s"}, {"inlineData": {"mimeType": "image/jpeg", "data": img}}]
    if "video" in j:
        parts.append({"fileData": {"fileUri": clip["uri"], "mimeType": "video/mp4"}, "mediaProcessing": "AGENTIC"})
    return {"contents": [{"role": "user", "parts": parts + [{"text": prompts[j["prompt"]]}]}],
            "generationConfig": {"thinkingConfig": {"thinkingLevel": "HIGH", "includeThoughts": True}}}


def test(client, jobs, everything, prompts):
    """One development video, sent directly at the normal price."""
    from google.genai import types
    j = jobs[0]
    if done(j):
        log("the test video is already done")
        return
    clip = upload(client, j)
    if not clip:
        return
    parts = [types.Part(file_data=types.FileData(file_uri=clip["uri"], mime_type="video/mp4"), media_processing=types.MediaProcessing.AGENTIC), types.Part(text=prompts[j["prompt"]])]
    cfg = types.GenerateContentConfig(thinking_config=types.ThinkingConfig(thinking_level=types.ThinkingLevel.HIGH, include_thoughts=True))
    ok = False
    log("clip is at Google, waiting for the answer (usually a few minutes)")
    while not ok and not spent_up(j) and state["spent"] < 3:
        t0 = time.time()
        r = patient("request", lambda: client.models.generate_content(model=MODEL, contents=[types.Content(role="user", parts=parts)], config=cfg))
        if r is None:
            break
        raw = r.model_dump(mode="json", exclude_none=True)
        ok = save_reply(j, raw, "standard")
        log(f"answered in {time.time() - t0:.0f} s")
    remove(client, clip["name"])
    if not ok:
        return
    u, parsed = raw.get("usage_metadata", {}), json.load(open(parsed_path(j), encoding="utf-8"))
    n = lambda k: u.get(k) or 0
    every = [x for x in everything if x["arm"] != "T"]
    print(f"\nModel that answered: {raw.get('model_version')}\nTokens: prompt {n('prompt_token_count')}, video read on demand {n('tool_use_prompt_token_count')}, "
          f"cached {n('cached_content_token_count')}, thinking {n('thoughts_token_count')}, answer {n('candidates_token_count')}. Tier: {u.get('service_tier')}\n"
          f"Price of this video ${cost(raw):.3f}, and ${cost(raw, 'batch'):.3f} in the half-price queue. All {len(every)} jobs of 2_run.bat would cost about ${sum(estimate(kind(x)) for x in every):.0f}.\n"
          f"Comments written: {len(parsed.get('observations', []))}. Scores: {[parsed['osats'][x]['score'] for x in ITEMS]}")


def run(client, jobs, prompts, cap):
    """Everything else, through the batch queue. batches.json holds what is queued, so this window can be closed."""
    from google.genai import types
    by_id = {j["id"]: j for j in jobs}
    book = json.load(open(BOOK, encoding="utf-8")) if os.path.exists(BOOK) else {"open": [], "clips": {}, "errors": {}, "count": 0}

    def keep_book():
        with lock:
            json.dump(book, open(BOOK + ".new", "w", encoding="utf-8"), indent=1)
            os.replace(BOOK + ".new", BOOK)

    tidy(client, {j["blind"] for j in jobs if "video" in j}, {c["name"] for c in book["clips"].values()})

    def waiting():
        queued = {i for b in book["open"] for i in b["jobs"]}
        return [j for j in jobs if not done(j) and not spent_up(j) and j["id"] not in queued and book["errors"].get(j["id"], 0) < 3]

    def collect(b):
        """Fetch a finished batch. True if it left the queue."""
        job = patient("batch status", lambda: client.batches.get(name=b["name"]))
        name = getattr(job.state, "name", str(job.state)).replace("JOB_STATE_", "") if job else "UNKNOWN"
        if name not in ("SUCCEEDED", "PARTIALLY_SUCCEEDED", "FAILED", "CANCELLED", "EXPIRED"):
            b["state"] = name
            return False
        good, errors = 0, []
        if name.endswith("SUCCEEDED") and job.dest and job.dest.file_name:
            data = patient("result download", lambda: client.files.download(file=job.dest.file_name))
            if data is None:
                return False
            for line in data.decode("utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                j = by_id.get(r.get("key"))
                if not j or done(j) or spent_up(j):
                    continue
                if r.get("response"):
                    good += save_reply(j, snake(r["response"]), "batch")
                else:
                    errors.append((j["id"], json.dumps(r.get("error") or r.get("status") or r)[:400]))
        else:
            errors = [(i, f"the batch ended as {name}: {job.error}") for i in b["jobs"]]
        for i, _ in errors:
            book["errors"][i] = book["errors"].get(i, 0) + 1
        book["open"].remove(b)
        log(f"batch {b['label']}: {good} of {len(b['jobs'])} usable replies, spent ${state['spent']:.2f} in total")
        if errors:
            log(f"batch {b['label']}: {len(errors)} without a reply, first {errors[0][0]}: {errors[0][1]}")
            if len(errors) == len(b["jobs"]):
                state["refused"] += 1
                if state["refused"] >= 2:
                    state["stopped"] = "two batches came back without any reply. " + errors[0][1]
        remove(client, b["file"])
        for i in b["jobs"]:
            if i in book["clips"] and (done(by_id[i]) or spent_up(by_id[i])):
                remove(client, book["clips"].pop(i)["name"])
        keep_book()
        return True

    def submit(group, label):
        """Upload what a group needs and queue it. Returns True, 'full' or None."""
        need = [j for j in group if "video" in j and time.time() - book["clips"].get(j["id"], {"at": 0})["at"] > 24 * 3600]
        if need:
            log(f"uploading {len(need)} clips for batch {label}")
        def one(j):
            if j["id"] in book["clips"]:                 # too old to be sure that it is still there when its turn comes
                remove(client, book["clips"][j["id"]]["name"])
            c = upload(client, j)
            if c:
                with lock:
                    book["clips"][j["id"]] = c
                    keep_book()
        with ThreadPoolExecutor(WORKERS) as ex:
            list(ex.map(one, need))
        group = [j for j in group if "video" not in j or time.time() - book["clips"].get(j["id"], {"at": 0})["at"] < 30 * 3600]
        if not group or state["stopped"]:
            return None
        path = os.path.join(HERE, f"queue_{label}.jsonl")
        with open(path, "w", encoding="utf-8", newline="\n") as fh:
            for j in group:
                fh.write(json.dumps({"key": j["id"], "request": request(j, prompts, book["clips"].get(j["id"]))}) + "\n")
        f = patient(f"batch {label}: upload", lambda: client.files.upload(file=path, config=types.UploadFileConfig(mime_type="jsonl", display_name=f"queue_{label}")))
        os.remove(path)
        if not f:
            return None
        job = patient(f"batch {label}", lambda: client.batches.create(model=MODEL, src=f.name, config={"display_name": f"addendum_J_{label}"}), full=r"quota|exhausted|enqueued|limit")
        if job is None or job == "full":
            remove(client, f.name)
            return job
        book["open"].append(dict(name=job.name, label=label, file=f.name, jobs=[j["id"] for j in group], tokens=sum(TOKENS[kind(j)] for j in group),
                                 cost=sum(estimate(kind(j)) for j in group), at=time.strftime("%Y-%m-%d %H:%M"), state="QUEUED"))
        keep_book()
        log(f"batch {label} is in Google's queue ({len(group)} requests)")
        return True

    held, last, told, alone = 0.0, 0.0, "", 0
    while not state["stopped"]:
        got = [collect(b) for b in list(book["open"])]
        if any(got):
            held = 0.0
        left = waiting()
        if not left and not book["open"]:
            break
        # The first group in the planned order that fits into the queue and under the limit
        sent = False
        if time.time() >= held:
            groups, seen = [], {}
            for j in left:
                seen.setdefault(j["arm"], []).append(j)
            for arm, js in seen.items():
                size = GROUP[kind(js[0])]
                groups += [js[i: i + size] for i in range(0, len(js), size)]
            queued = sum(b["tokens"] for b in book["open"])
            owed = state["spent"] + 1.25 * sum(b["cost"] for b in book["open"])
            for g in groups:
                money = 1.25 * sum(estimate(kind(j)) for j in g)
                if owed + money > cap:
                    if not book["open"]:
                        state["stopped"] = f"the next batch could pass the ${cap:.0f} limit (spent ${state['spent']:.2f})"
                    break
                if book["open"] and queued + sum(TOKENS[kind(j)] for j in g) > QUEUE:
                    continue
                book["count"] += 1
                sent = submit(g, f"{g[0]['arm']}{book['count']}")
                if sent is not True:
                    held = time.time() + 600 * SPEED       # the queue is full, or an upload failed
                    if sent == "full" and not book["open"]:  # full although nothing of ours is in it, so try smaller batches
                        alone += 1
                        GROUP[kind(g[0])] = max(5, len(g) // 2)
                        if alone >= 6:
                            state["stopped"] = "Google does not queue even a small batch for this account (see the lines above)"
                break
        if sent is True or state["stopped"]:
            continue
        rest = len(waiting())
        now = (f"{len(book['open'])} batches in Google's queue ({', '.join(b['label'] + ' ' + b['state'].lower() for b in book['open'])}). " if book["open"] else "") + (
              f"{rest} requests still have to be sent, so keep this window open and the PC on." if rest else
              "Everything is sent. You can close this window and switch the PC off. Start 2_run.bat again within 40 hours to collect the results.")
        if now != told or time.time() - last > 1800:
            log(now); told, last = now, time.time()
        time.sleep(60 * SPEED)
    if not book["open"]:                                 # nothing of ours stays at Google
        for c in book["clips"].values():
            remove(client, c["name"])
        book["clips"] = {}
    keep_book()


def main():
    mode = sys.argv[1] if len(sys.argv) > 1 else "test"
    cap = float(sys.argv[2]) if len(sys.argv) > 2 else 100.0
    everything = json.load(open(os.path.join(HERE, "jobs.json"), encoding="utf-8"))
    jobs = [j for j in everything if (j["arm"] == "T") == (mode == "test")]
    prompts = load_prompts(jobs)
    for j in everything:                                 # money already spent, test included
        for n in (1, 2, 3):
            if os.path.exists(raw_path(j, n)):
                raw = json.load(open(raw_path(j, n), encoding="utf-8"))
                state["spent"] += cost(raw)
                state["price"][kind(j)].append(cost(raw, "batch"))
    book = json.load(open(BOOK, encoding="utf-8")) if os.path.exists(BOOK) else {"open": [], "clips": {}}
    if mode != "test":
        if not state["price"]["V"]:
            sys.exit("Run 1_test.bat first. It sends one development video and shows the real price.")
        todo = [j for j in jobs if not done(j) and not spent_up(j)]
        queued = sum(len(b["jobs"]) for b in book["open"])
        print(f"\n{len(todo)} of {len(jobs)} jobs left, {queued} of them already in Google's queue. Spent so far ${state['spent']:.2f}. "
              f"Expected for the rest about ${sum(estimate(kind(j)) for j in todo):.0f}.")
        if todo and os.environ.get("GEMINI_ARM_YES") != "1":
            a = input(f"Type YES to go on with a limit of ${cap:.0f} in total, or type another limit in dollars (for example 130): ").strip().upper().lstrip("$")
            if a != "YES":
                try:
                    cap = float(a)
                except ValueError:
                    sys.exit("Not started.")
        print(f"It stops before ${cap:.0f} in total. The order is: recall questions, the 126 videos, the 120-frame runs, the blurred identifiers, the last frames.")
    client = make_client()
    log(f"start {mode}: spent ${state['spent']:.2f}, model {MODEL}")
    if mode == "test":
        tidy(client, {j["blind"] for j in jobs}, {c["name"] for c in book["clips"].values()})
        test(client, jobs, everything, prompts)
    else:
        run(client, jobs, prompts, cap)
    if state["stopped"]:
        log("stopped early: " + state["stopped"])
    arms = sorted({j["arm"] for j in jobs})
    log("finished: " + ", ".join(f"arm {a} {sum(done(j) for j in jobs if j['arm'] == a)}/{sum(j['arm'] == a for j in jobs)}" for a in arms) + f", spent ${state['spent']:.2f}")


if __name__ == "__main__":
    main()
