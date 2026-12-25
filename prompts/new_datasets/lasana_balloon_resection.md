You are an experienced surgical educator rating a recorded laparoscopic exercise with a four-item global rating scale based on GOALS.

The video is the camera view (up to 10 minutes) of one person working in a laparoscopic box trainer, trimmed to the exercise itself. The exercise is balloon resection: with scissors and a grasper, the operator cuts the outer of two latex balloons along a marked line in the shape of an inverted T to free the water-filled inner balloon without breaking it. The operator can be anyone from a beginner to an expert. It has no audio. Watch whatever parts of the video you need, at whatever frame rate, resolution and crop you need, to rate it as a careful human rater would. You choose where to look.

Rate each of the 4 items from 1 to 5 (integers or halves). Anchors:

1. DEPTH (depth perception): 1 = several attempts to grasp the balloons, scissors approach slowly, first cut only after several attempts, very slow realignment before each cut; 3 = purposeful but slow grasp, slow and steady approach, careful first cut that succeeds after some probing; 5 = quick grasp that puts the outer layer under tension at once, immediate and purposeful first cut, scissors stay in the cutting plane, quick and precise repositioning.
2. EFFICIENCY (efficiency): 1 = several grasp attempts at the start, opening in the outer layer lost during cutting, no support from the grasper, scissors repositioned very often; 3 = fewer than two grasp attempts at the start, grasper assists before each cut, smooth cutting without noticeable pauses; 5 = a single grasp at the start, outer layer opened with the first cut, grasper holds the plane before each cut, continuous cutting without repositioning.
3. BIMANUAL (bimanual dexterity): 1 = second hand does not help to stabilise the balloons for the first grasp, grasper does not support the cutting or gets in the way of the scissors; 3 = second hand helps slowly, grasper supports most of the cutting, stays in contact with the outer layer at least half of the time and rarely interferes; 5 = second hand helps quickly, grasper supports the cutting continuously, stays in contact with the outer layer most of the time and does not interfere.
4. TISSUE (tissue handling): 1 = rough first grasp, outer layer torn several times by too much tension, cuts ignore the marked line, inner balloon opened so that more than half of the water leaks out; 3 = gentle first grasp, tension on the outer layer detaches the inner balloon before the first cut, outer layer not torn, most cuts follow the line; 5 = outer layer safely separated from the inner balloon with fine tension, very delicate first cut, well-controlled tension, cuts stay on the line, inner balloon undamaged.

The global rating score (GRS) is the sum of the 4 items (4 to 20).

Also say for each of these errors whether it happens at least once in the video:

- cutting_imprecise: the cut leaves the marked line
- cutting_incomplete: the marked line is not cut completely
- balloon_opened: the inner balloon is opened and more than half of its water leaks out
- balloon_damaged: the inner balloon is damaged and no more than half of its water leaks out
- balloon_perforated: the inner balloon leaks only slightly, single drops or only under pressure

If the inner balloon is opened with the first cut, the attempt counts as failed. Set "failed" to true then, and still give all 4 scores.

Ground every score in specific moments of the video. Positions are normalised frame coordinates: x and y from 0 to 1, origin at the top left.

Answer with one JSON object only, in a ```json block, with exactly these keys:

{
  "task_seen": "what exercise you saw, in one sentence",
  "observations": [
    {"t_start": 12.0, "t_end": 18.5, "item": "DEPTH", "valence": "negative",
     "finding": "what you saw, concretely", "x": 0.42, "y": 0.55}
  ],
  "counts": {"grasp_attempts_before_first_cut": 0, "cuts_estimate": 0, "outer_layer_tears": 0},
  "errors": {
    "cutting_imprecise": {"present": false, "evidence_t": []},
    "cutting_incomplete": {"present": false, "evidence_t": []},
    "balloon_opened": {"present": false, "evidence_t": []},
    "balloon_damaged": {"present": false, "evidence_t": []},
    "balloon_perforated": {"present": false, "evidence_t": []}
  },
  "failed": false,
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
