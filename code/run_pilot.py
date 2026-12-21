"""
GPT-6.3 Astra zero-shot OSATS pilot on AIxSuture clips.

Usage (from this folder, with your key in the environment):
    pip install openai
    set OPENAI_API_KEY=sk-...            (Windows cmd)   |  $env:OPENAI_API_KEY="sk-..."  (PowerShell)
    python run_pilot.py                  # all clips in clips/
    python run_pilot.py aix_B68G         # one clip
    python run_pilot.py --dry            # print the prompt and plan, no API calls

Writes, per clip:
    results/<clip>.raw.json      full Responses API output (every video_read_call: window, fps, size, crop)
    results/<clip>.parsed.json   the model's JSON answer
then rebuilds viewer_data.js so viewer.html shows everything.
Nothing here sends anything except the clips in clips/ (960x540, 15 fps, no audio).
"""
import json, os, re, sys, time, glob

MODEL = "gpt-6.3-astra"
REASONING_EFFORT = "high"          # dial: "medium" is cheaper; output tokens are $40/M
PRICE_IN, PRICE_CACHED, PRICE_OUT = 8.0, 0.40, 40.0   # USD per 1M tokens, Standard, <=272k input

HERE = os.path.dirname(os.path.abspath(__file__))
CLIPS, RESULTS = os.path.join(HERE, "clips"), os.path.join(HERE, "results")
FILE_IDS = os.path.join(HERE, "file_ids.json")

PROMPT = open(os.path.join(HERE, "prompt.md"), encoding="utf-8").read()


def parse_json(text):
    m = re.search(r"```(?:json)?\s*(\{.*\})\s*```", text, re.S)
    s = m.group(1) if m else text[text.find("{"): text.rfind("}") + 1]
    return json.loads(s)


def cost(usage):
    u = usage or {}
    inp = u.get("input_tokens", 0)
    cached = (u.get("input_tokens_details") or {}).get("cached_tokens", 0)
    out = u.get("output_tokens", 0)
    return round(((inp - cached) * PRICE_IN + cached * PRICE_CACHED + out * PRICE_OUT) / 1e6, 4)


def build_viewer_data():
    data = {"human": json.load(open(os.path.join(HERE, "human_and_baselines.json"))), "runs": {}}
    for f in sorted(glob.glob(os.path.join(RESULTS, "*.parsed.json"))):
        clip = os.path.basename(f).split(".")[0]
        raw = json.load(open(os.path.join(RESULTS, clip + ".raw.json")))
        reads = [o for o in raw.get("output", []) if o.get("type") == "video_read_call"]
        data["runs"][clip] = {"answer": json.load(open(f)), "reads": reads,
                              "usage": raw.get("usage"), "cost_usd": cost(raw.get("usage")),
                              "reasoning_summary": [s.get("text") for o in raw.get("output", [])
                                                    if o.get("type") == "reasoning"
                                                    for s in (o.get("summary") or [])]}
    with open(os.path.join(HERE, "viewer_data.js"), "w", encoding="utf-8") as fh:
        fh.write("window.PILOT = " + json.dumps(data) + ";\n")
    print(f"viewer_data.js rebuilt ({len(data['runs'])} runs)")


def main():
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    clips = args or sorted(os.path.basename(p)[:-4] for p in glob.glob(os.path.join(CLIPS, "*.mp4")))
    if "--dry" in sys.argv:
        print(PROMPT); print("\nclips:", clips); return
    if "--viewer" in sys.argv:
        build_viewer_data(); return

    from openai import OpenAI
    client = OpenAI()
    os.makedirs(RESULTS, exist_ok=True)
    ids = json.load(open(FILE_IDS)) if os.path.exists(FILE_IDS) else {}
    total = 0.0
    for clip in clips:
        if clip not in ids:
            with open(os.path.join(CLIPS, clip + ".mp4"), "rb") as fh:
                ids[clip] = client.files.create(file=fh, purpose="user_data").id
            json.dump(ids, open(FILE_IDS, "w"), indent=1)
        t0 = time.time()
        print(f"{clip}: uploaded, waiting for GPT-6.3 (often several minutes per clip)...", flush=True)
        resp = client.responses.create(
            model=MODEL,
            reasoning={"effort": REASONING_EFFORT, "summary": "detailed"},
            tools=[{"type": "video_read", "execution": "server"}],
            input=[{"role": "user", "content": [
                {"type": "input_video_reference", "execution": "server", "file_id": ids[clip]},
                {"type": "input_text", "text": PROMPT},
            ]}],
        )
        raw = resp.model_dump()
        json.dump(raw, open(os.path.join(RESULTS, clip + ".raw.json"), "w"), indent=1)
        try:
            ans = parse_json(resp.output_text)
        except Exception as e:
            print(f"{clip}: could not parse JSON ({e}); raw saved"); continue
        json.dump(ans, open(os.path.join(RESULTS, clip + ".parsed.json"), "w"), indent=1)
        c = cost(raw.get("usage")); total += c
        nreads = sum(o.get("type") == "video_read_call" for o in raw.get("output", []))
        print(f"{clip}: GRS {ans.get('grs')}  reads {nreads}  ${c}  {time.time()-t0:.0f}s")
    print(f"total ${total:.2f}")
    build_viewer_data()


if __name__ == "__main__":
    main()
