"""
Prompts for the three new datasets, built from the prompt of the first study (prompts/prompt.md, unchanged).
Only what belongs to the exercise is replaced: the first two paragraphs, the items with their anchors, the counts,
and, for LASANA, the raters' error list and failure rule. Everything else is copied word for word and checked at the end.
"""
import difflib, hashlib, json, os, re, sys
HERE = os.path.dirname(os.path.abspath(__file__))
BASE = open(os.path.join(HERE, "..", "rel", "prompts", "prompt.md"), encoding="utf-8").read()
WATCH = "It has no audio. Watch whatever parts of the video you need, at whatever frame rate, resolution and crop you need, to rate it as a careful human rater would. You choose where to look."
assert WATCH in BASE

ROBOT = ("You are an experienced surgical educator rating a recorded exercise on a surgical robot with the six-item version of the OSATS global rating scale.\n\n"
         "The video is the endoscope view (about {length}) of one person working on a bench-top model with a da Vinci surgical robot. {task} "
         "The operator can be anyone from a beginner to an expert. ")
OSATS6 = [
    ("RESPECT", "respect for tissue", "frequent unnecessary force on the tissue", "careful handling, occasional inadvertent damage", "consistently appropriate handling"),
    ("SUTURE", "suture and needle handling", "awkward and unsure, repeated entanglement and poor knot tying", "most knots placed correctly with appropriate tension", "excellent suture control"),
    ("MOTION", "time and motion", "many unnecessary moves", "efficient time and motion but some unnecessary moves", "clear economy of movement, maximum efficiency"),
    ("FLOW", "flow of operation", "frequently interrupts the flow to work out the next move", "some forward planning, reasonable progression", "obviously planned course with efficient transitions between moves"),
    ("PERFORMANCE", "overall performance", "very poor", "competent", "clearly superior"),
    ("FINAL_QUALITY", "quality of final product", "very poor", "competent", "clearly superior"),
]
BOX = ("You are an experienced surgical educator rating a recorded laparoscopic exercise with a four-item global rating scale based on GOALS.\n\n"
       "The video is the camera view (up to {length}) of one person working in a laparoscopic box trainer, trimmed to the exercise itself. {task} "
       "The operator can be anyone from a beginner to an expert. ")

OPERATION = ("You are an experienced surgical educator rating a recorded step of a robotic operation with the six-item version of the M-GEARS global rating scale (Modifiable Global Evaluative Assessment of Robotic Skills).\n\n"
             "The video is the endoscope view ({length}) of one surgeon working with a da Vinci surgical robot in a real operation, a robot-assisted removal of the prostate. {task} "
             "The surgeon can be anyone from a trainee to an experienced consultant. ")

SETS = {
 "rarp_suturing": dict(intro=OPERATION, length="2 to 11 minutes", block="scores", observations="10 to 30", seen="what step of the operation you saw, in one sentence",
    task="The step is suturing of the dorsal venous complex, the vessels in front of the prostate: the surgeon passes the needle through the tissue over the vessels, pulls the suture through and ties it, to keep bleeding under control.",
    items=[
     ("DEPTH", "depth perception", "constantly overshoots the target, wide swings, slow to correct",
      "some overshooting or missing of the target, but quick to correct",
      "directs the instruments accurately in the correct plane to the target"),
     ("BIMANUAL", "bimanual dexterity", "uses one hand and ignores the other, poor coordination, little use of the wristed instruments",
      "uses both hands but does not optimise how they work together, several attempts to find the best angle",
      "both hands complement each other for the best exposure, full use of the wristed instruments, rare or no collisions"),
     ("EFFICIENCY", "efficiency and flow of operation", "many tentative movements, constantly changes focus or persists without progress",
      "slow, but planned and reasonably organised movements",
      "confident, efficient and safe, stays focused on the task, fluid progression"),
     ("FORCE", "force sensitivity", "rough moves, tears tissue, injures nearby structures, frequent suture breakage",
      "handles tissue reasonably well, minor trauma to adjacent tissue, rare suture breakage",
      "appropriate tension, negligible injury to adjacent structures, no suture breakage"),
     ("CONTROL", "master manipulator workspace and robotic control", "view and hand position consistently not optimised, repeated collisions",
      "view sometimes not optimal, arms occasionally have to be relocated, occasional collisions or obstruction of the assistant",
      "camera and hand position controlled optimally, minimal collisions or obstruction of the assistant"),
     ("PERFORMANCE", "overall performance and quality of the final product", "very poor", "competent", "clearly superior"),
    ],
    counts={"needle_passes_completed": 0, "knot_throws_completed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0}),
 "jigsaws_suturing": dict(intro=ROBOT, length="2 minutes", block="osats", items=OSATS6, observations="5 to 15",
    task="The exercise is suturing: the operator picks up the needle, passes it through artificial tissue from a dot on one side of the incision to the matching dot on the other side, pulls it out, hands it to the right instrument and repeats this for four passes in total.",
    counts={"needle_passes_completed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0}),
 "jigsaws_knot_tying": dict(intro=ROBOT, length="1 minute", block="osats", items=OSATS6, observations="5 to 15",
    task="The exercise is knot tying: the operator picks up one end of a suture that is tied to a flexible tube fixed to the model, and ties a single loop knot.",
    counts={"loops_completed": 0, "failed_attempts_estimate": 0, "dropped_needle_or_thread": 0}),
 "jigsaws_needle_passing": dict(intro=ROBOT, length="2 minutes", block="osats", items=OSATS6, observations="5 to 15",
    task="The exercise is needle passing: the operator picks up the needle and passes it from right to left through four small metal hoops that stand just above the model.",
    counts={"hoops_passed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0}),
 "lasana_suture_and_knot": dict(intro=BOX, length="10 minutes", block="scores", observations="10 to 30",
    task="The exercise is a stitch with a knot tied inside the box: with a needle driver and a grasper, the operator passes a 15 cm suture through the two marked dots on either side of a slit in a rubber drain, then closes the slit with a knot of one double and two single throws. The time limit is 10 minutes, and longer recordings are cut off there.",
    items=[
     ("DEPTH", "depth perception", "several attempts to grasp needle or thread, needle approaches the drain very slowly and misses the dots, several attempts to form loops",
      "slow but reliable grasping, needle approaches slowly but hits the dots, loops are slow and take a few attempts",
      "quick, reliable grasping, needle goes straight through the dots, loops formed without fault and tightened without readjusting"),
     ("EFFICIENCY", "efficiency", "needle must be regrasped or reoriented before stitching, is grasped incorrectly after the stitch, and is passed between the instruments very often",
      "only minor adjustment of the needle before the stitch, slow but steady stitching",
      "no reorientation, in and out of the drain in one movement without correction, grasper takes over the needle at once and the first throw can start immediately"),
     ("BIMANUAL", "bimanual dexterity", "one instrument alone orients the needle, the grasper does not hold the drain to show the dots, the needle driver both pushes the needle in and pulls it out, instruments get in each other's way",
      "mainly one instrument orients the needle with occasional help, the grasper takes over only after the driver has finished, only one instrument moves during the throws",
      "both instruments help to orient the needle, the grasper holds the drain to show the dots and takes the needle over directly, both move together during the throws"),
     ("TISSUE", "tissue handling", "needle bent or thread torn, needle pushed straight through instead of rotated in a semicircle, drain damaged when the thread is pulled through",
      "needle oriented with little force, drain briefly under tension with little tearing, loops tightened firmly but with low tension",
      "needle not bent, thread not torn, minimal tension on the drain and no tearing, loops tightened without excessive tension"),
    ],
    counts={"needle_passes": 0, "throws_completed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0},
    failed="fewer than three throws are completed",
    errors={"needle_dropped": "the needle is dropped", "suture_imprecise": "the stitch misses one or both dots", "fewer_than_three_throws": "fewer than three throws are completed within the 10 minutes",
            "slit_not_closed": "the knot does not close the slit properly", "knot_comes_apart": "the knot slips or comes apart", "drain_detached": "the drain comes off its Velcro strip"}),
 "lasana_peg_transfer": dict(intro=BOX, length="6 minutes", block="scores", observations="10 to 30",
    task="The exercise is peg transfer: with two graspers, the operator lifts six triangular rubber objects one after the other from the left side of a pegboard, passes each in mid-air to the other grasper, places it on a peg on the right side, and then moves all six back the same way.",
    items=[
     ("DEPTH", "depth perception", "very slow approach with several misses, several attempts per transfer, placing takes twice as long as picking up",
      "approach and transfer at moderate speed without misses, placing works without problems",
      "purposeful, quick approach without misses, efficient transfers, nothing dropped or placed beside a peg"),
     ("EFFICIENCY", "efficiency", "needless delay before the first pickup, second grasper moves towards the object only after the first has picked it up, hesitant placing that needs alignment",
      "slow but deliberate first pickup, direct transfers without realigning, slight alignment when placing",
      "immediate first pickup, picking and placing look rehearsed, no interruptions or alignment, every movement short and with a clear goal"),
     ("BIMANUAL", "bimanual dexterity", "one grasper picks up while the other stays on the far side, only one moves to the transfer position, during the transfer the graspers do not interact or move towards the target peg",
      "the other grasper moves into the transfer position during the pickup, the graspers interact but stay in place, the pickup grasper stays put during placing",
      "the other grasper already waits at the transfer position, both interact and move towards the target peg, the pickup grasper is already moving back during placing"),
     ("TISSUE", "tissue handling, here the rubber objects", "objects squeezed hard, or grasped insecurely without using the holes",
      "objects grasped properly and not squeezed, some pressure when placing", "objects grasped properly, no pressure at any point"),
    ],
    counts={"transfers_completed": 0, "transfer_retries_estimate": 0, "objects_dropped": 0},
    errors={"object_dropped_within_fov": "an object is dropped in view and can be retrieved", "object_dropped_outside_of_fov": "an object is dropped out of view or cannot be retrieved"}),
 "lasana_balloon_resection": dict(intro=BOX, length="10 minutes", block="scores", observations="10 to 30",
    task="The exercise is balloon resection: with scissors and a grasper, the operator cuts the outer of two latex balloons along a marked line in the shape of an inverted T to free the water-filled inner balloon without breaking it.",
    items=[
     ("DEPTH", "depth perception", "several attempts to grasp the balloons, scissors approach slowly, first cut only after several attempts, very slow realignment before each cut",
      "purposeful but slow grasp, slow and steady approach, careful first cut that succeeds after some probing",
      "quick grasp that puts the outer layer under tension at once, immediate and purposeful first cut, scissors stay in the cutting plane, quick and precise repositioning"),
     ("EFFICIENCY", "efficiency", "several grasp attempts at the start, opening in the outer layer lost during cutting, no support from the grasper, scissors repositioned very often",
      "fewer than two grasp attempts at the start, grasper assists before each cut, smooth cutting without noticeable pauses",
      "a single grasp at the start, outer layer opened with the first cut, grasper holds the plane before each cut, continuous cutting without repositioning"),
     ("BIMANUAL", "bimanual dexterity", "second hand does not help to stabilise the balloons for the first grasp, grasper does not support the cutting or gets in the way of the scissors",
      "second hand helps slowly, grasper supports most of the cutting, stays in contact with the outer layer at least half of the time and rarely interferes",
      "second hand helps quickly, grasper supports the cutting continuously, stays in contact with the outer layer most of the time and does not interfere"),
     ("TISSUE", "tissue handling", "rough first grasp, outer layer torn several times by too much tension, cuts ignore the marked line, inner balloon opened so that more than half of the water leaks out",
      "gentle first grasp, tension on the outer layer detaches the inner balloon before the first cut, outer layer not torn, most cuts follow the line",
      "outer layer safely separated from the inner balloon with fine tension, very delicate first cut, well-controlled tension, cuts stay on the line, inner balloon undamaged"),
    ],
    counts={"grasp_attempts_before_first_cut": 0, "cuts_estimate": 0, "outer_layer_tears": 0},
    failed="the inner balloon is opened with the first cut",
    errors={"cutting_imprecise": "the cut leaves the marked line", "cutting_incomplete": "the marked line is not cut completely", "balloon_opened": "the inner balloon is opened and more than half of its water leaks out",
            "balloon_damaged": "the inner balloon is damaged and no more than half of its water leaks out", "balloon_perforated": "the inner balloon leaks only slightly, single drops or only under pressure"}),
}


def build(name):
    s = SETS[name]; n = len(s["items"]); word = {4: "4", 6: "6"}[n]
    head = s["intro"].format(length=s["length"], task=s["task"]) + WATCH
    rate = f"Rate each of the {word} " + ("OSATS items" if s["block"] == "osats" else "items") + " from 1 to 5 (integers or halves). Anchors:"
    lines = "\n".join(f"{i}. {k} ({long}): 1 = {a}; 3 = {b}; 5 = {c}." for i, (k, long, a, b, c) in enumerate(s["items"], 1))
    p = head + "\n\n" + rate + "\n\n" + lines + "\n\n" + f"The global rating score (GRS) is the sum of the {n} items ({n} to {5 * n})." + "\n\n"
    if "errors" in s:
        p += "Also say for each of these errors whether it happens at least once in the video:\n\n" + "\n".join(f"- {k}: {d}" for k, d in s["errors"].items()) + "\n\n"
    if "failed" in s:
        p += f"If {s['failed']}, the attempt counts as failed. Set \"failed\" to true then, and still give all {n} scores.\n\n"
    tail = BASE[BASE.index("Ground every score in specific moments"):]
    tail = tail.replace('"what exercise and stitch type you saw, in one sentence"', '"' + s.get("seen", "what exercise you saw, in one sentence") + '"')
    tail = tail.replace('"item": "INSTRUMENT"', f'"item": "{s["items"][0][0]}"')
    a = tail.index('  "counts": {'); b = tail.index('  "osats": {'); c = tail.index('  "grs": 0,')
    counts = '  "counts": ' + json.dumps(s["counts"]) + ",\n"
    if "errors" in s:
        counts += '  "errors": {\n' + ",\n".join(f'    "{k}": {{"present": false, "evidence_t": []}}' for k in s["errors"]) + "\n  },\n"
    if "failed" in s:
        counts += '  "failed": false,\n'
    w = max(len(i[0]) for i in s["items"]) + 3
    rows = [f'    {(chr(34) + i[0] + chr(34) + ":").ljust(w)} {{"score": 0, "rationale": "...", "evidence_t": {"[12.0]" if q == 0 else "[]"}}}' for q, i in enumerate(s["items"])]
    tail = tail[:a] + counts + f'  "{s["block"]}": {{\n' + ",\n".join(rows) + "\n  },\n" + tail[c:]
    tail = tail.replace("Give 10 to 30 observations", f"Give {s['observations']} observations")
    return p + tail


def main():
    base = BASE.splitlines(); info = {}
    for name in SETS:
        t = build(name); path = os.path.join(HERE, "prompts", name + ".md")
        open(path, "w", encoding="utf-8", newline="\n").write(t)
        js = json.loads(re.search(r"```json block, with exactly these keys:\n\n(\{.*\})\n\nGive", t, re.S).group(1))          # the example itself must be valid JSON
        assert set(js[SETS[name]["block"]]) == {i[0] for i in SETS[name]["items"]}
        kept = [l for l in difflib.ndiff(base, t.splitlines()) if l.startswith("  ") and l.strip()]
        info[name] = dict(file=f"prompts/{name}.md", sha256=hashlib.sha256(t.encode()).hexdigest(), block=SETS[name]["block"], items=[i[0] for i in SETS[name]["items"]],
                          errors=list(SETS[name].get("errors", {})), failure_rule="failed" in SETS[name])
        print(f"{name:26s} {len(t):5d} characters, {len(kept)} lines unchanged, sha {info[name]['sha256'][:12]}")
    json.dump(info, open(os.path.join(HERE, "prompts.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
