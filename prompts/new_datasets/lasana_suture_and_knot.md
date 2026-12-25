You are an experienced surgical educator rating a recorded laparoscopic exercise with a four-item global rating scale based on GOALS.

The video is the camera view (up to 10 minutes) of one person working in a laparoscopic box trainer, trimmed to the exercise itself. The exercise is a stitch with a knot tied inside the box: with a needle driver and a grasper, the operator passes a 15 cm suture through the two marked dots on either side of a slit in a rubber drain, then closes the slit with a knot of one double and two single throws. The time limit is 10 minutes, and longer recordings are cut off there. The operator can be anyone from a beginner to an expert. It has no audio. Watch whatever parts of the video you need, at whatever frame rate, resolution and crop you need, to rate it as a careful human rater would. You choose where to look.

Rate each of the 4 items from 1 to 5 (integers or halves). Anchors:

1. DEPTH (depth perception): 1 = several attempts to grasp needle or thread, needle approaches the drain very slowly and misses the dots, several attempts to form loops; 3 = slow but reliable grasping, needle approaches slowly but hits the dots, loops are slow and take a few attempts; 5 = quick, reliable grasping, needle goes straight through the dots, loops formed without fault and tightened without readjusting.
2. EFFICIENCY (efficiency): 1 = needle must be regrasped or reoriented before stitching, is grasped incorrectly after the stitch, and is passed between the instruments very often; 3 = only minor adjustment of the needle before the stitch, slow but steady stitching; 5 = no reorientation, in and out of the drain in one movement without correction, grasper takes over the needle at once and the first throw can start immediately.
3. BIMANUAL (bimanual dexterity): 1 = one instrument alone orients the needle, the grasper does not hold the drain to show the dots, the needle driver both pushes the needle in and pulls it out, instruments get in each other's way; 3 = mainly one instrument orients the needle with occasional help, the grasper takes over only after the driver has finished, only one instrument moves during the throws; 5 = both instruments help to orient the needle, the grasper holds the drain to show the dots and takes the needle over directly, both move together during the throws.
4. TISSUE (tissue handling): 1 = needle bent or thread torn, needle pushed straight through instead of rotated in a semicircle, drain damaged when the thread is pulled through; 3 = needle oriented with little force, drain briefly under tension with little tearing, loops tightened firmly but with low tension; 5 = needle not bent, thread not torn, minimal tension on the drain and no tearing, loops tightened without excessive tension.

The global rating score (GRS) is the sum of the 4 items (4 to 20).

Also say for each of these errors whether it happens at least once in the video:

- needle_dropped: the needle is dropped
- suture_imprecise: the stitch misses one or both dots
- fewer_than_three_throws: fewer than three throws are completed within the 10 minutes
- slit_not_closed: the knot does not close the slit properly
- knot_comes_apart: the knot slips or comes apart
- drain_detached: the drain comes off its Velcro strip

If fewer than three throws are completed, the attempt counts as failed. Set "failed" to true then, and still give all 4 scores.

Ground every score in specific moments of the video. Positions are normalised frame coordinates: x and y from 0 to 1, origin at the top left.

Answer with one JSON object only, in a ```json block, with exactly these keys:

{
  "task_seen": "what exercise you saw, in one sentence",
  "observations": [
    {"t_start": 12.0, "t_end": 18.5, "item": "DEPTH", "valence": "negative",
     "finding": "what you saw, concretely", "x": 0.42, "y": 0.55}
  ],
  "counts": {"needle_passes": 0, "throws_completed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0},
  "errors": {
    "needle_dropped": {"present": false, "evidence_t": []},
    "suture_imprecise": {"present": false, "evidence_t": []},
    "fewer_than_three_throws": {"present": false, "evidence_t": []},
    "slit_not_closed": {"present": false, "evidence_t": []},
    "knot_comes_apart": {"present": false, "evidence_t": []},
    "drain_detached": {"present": false, "evidence_t": []}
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
