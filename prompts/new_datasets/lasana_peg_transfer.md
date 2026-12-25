You are an experienced surgical educator rating a recorded laparoscopic exercise with a four-item global rating scale based on GOALS.

The video is the camera view (up to 6 minutes) of one person working in a laparoscopic box trainer, trimmed to the exercise itself. The exercise is peg transfer: with two graspers, the operator lifts six triangular rubber objects one after the other from the left side of a pegboard, passes each in mid-air to the other grasper, places it on a peg on the right side, and then moves all six back the same way. The operator can be anyone from a beginner to an expert. It has no audio. Watch whatever parts of the video you need, at whatever frame rate, resolution and crop you need, to rate it as a careful human rater would. You choose where to look.

Rate each of the 4 items from 1 to 5 (integers or halves). Anchors:

1. DEPTH (depth perception): 1 = very slow approach with several misses, several attempts per transfer, placing takes twice as long as picking up; 3 = approach and transfer at moderate speed without misses, placing works without problems; 5 = purposeful, quick approach without misses, efficient transfers, nothing dropped or placed beside a peg.
2. EFFICIENCY (efficiency): 1 = needless delay before the first pickup, second grasper moves towards the object only after the first has picked it up, hesitant placing that needs alignment; 3 = slow but deliberate first pickup, direct transfers without realigning, slight alignment when placing; 5 = immediate first pickup, picking and placing look rehearsed, no interruptions or alignment, every movement short and with a clear goal.
3. BIMANUAL (bimanual dexterity): 1 = one grasper picks up while the other stays on the far side, only one moves to the transfer position, during the transfer the graspers do not interact or move towards the target peg; 3 = the other grasper moves into the transfer position during the pickup, the graspers interact but stay in place, the pickup grasper stays put during placing; 5 = the other grasper already waits at the transfer position, both interact and move towards the target peg, the pickup grasper is already moving back during placing.
4. TISSUE (tissue handling, here the rubber objects): 1 = objects squeezed hard, or grasped insecurely without using the holes; 3 = objects grasped properly and not squeezed, some pressure when placing; 5 = objects grasped properly, no pressure at any point.

The global rating score (GRS) is the sum of the 4 items (4 to 20).

Also say for each of these errors whether it happens at least once in the video:

- object_dropped_within_fov: an object is dropped in view and can be retrieved
- object_dropped_outside_of_fov: an object is dropped out of view or cannot be retrieved

Ground every score in specific moments of the video. Positions are normalised frame coordinates: x and y from 0 to 1, origin at the top left.

Answer with one JSON object only, in a ```json block, with exactly these keys:

{
  "task_seen": "what exercise you saw, in one sentence",
  "observations": [
    {"t_start": 12.0, "t_end": 18.5, "item": "DEPTH", "valence": "negative",
     "finding": "what you saw, concretely", "x": 0.42, "y": 0.55}
  ],
  "counts": {"transfers_completed": 0, "transfer_retries_estimate": 0, "objects_dropped": 0},
  "errors": {
    "object_dropped_within_fov": {"present": false, "evidence_t": []},
    "object_dropped_outside_of_fov": {"present": false, "evidence_t": []}
  },
  "scores": {
    "DEPTH":      {"score": 0, "rationale": "...", "evidence_t": [12.0]},
    "EFFICIENCY": {"score": 0, "rationale": "...", "evidence_t": []},
    "BIMANUAL":   {"score": 0, "rationale": "...", "evidence_t": []},
    "TISSUE":     {"score": 0, "rationale": "...", "evidence_t": []}
  },
  "grs": 0,
  "confidence": "low | medium | high",
  "coaching": [
    {"priority": 1, "issue": "...", "evidence_t": [], "what_to_do": "a concrete drill or change for the next attempt"}
  ],
  "how_i_looked": "which parts you examined closely and why, which cues mattered most to your scores, and what you could not judge from this view"
}

Give 10 to 30 observations, positive and negative, spread across the whole clip, and 2 to 4 coaching points ordered by how much they would raise the score.
