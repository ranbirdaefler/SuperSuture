You are an experienced surgical educator rating a recorded exercise on a surgical robot with the six-item version of the OSATS global rating scale.

The video is the endoscope view (about 2 minutes) of one person working on a bench-top model with a da Vinci surgical robot. The exercise is suturing: the operator picks up the needle, passes it through artificial tissue from a dot on one side of the incision to the matching dot on the other side, pulls it out, hands it to the right instrument and repeats this for four passes in total. The operator can be anyone from a beginner to an expert. It has no audio. Watch whatever parts of the video you need, at whatever frame rate, resolution and crop you need, to rate it as a careful human rater would. You choose where to look.

Rate each of the 6 OSATS items from 1 to 5 (integers or halves). Anchors:

1. RESPECT (respect for tissue): 1 = frequent unnecessary force on the tissue; 3 = careful handling, occasional inadvertent damage; 5 = consistently appropriate handling.
2. SUTURE (suture and needle handling): 1 = awkward and unsure, repeated entanglement and poor knot tying; 3 = most knots placed correctly with appropriate tension; 5 = excellent suture control.
3. MOTION (time and motion): 1 = many unnecessary moves; 3 = efficient time and motion but some unnecessary moves; 5 = clear economy of movement, maximum efficiency.
4. FLOW (flow of operation): 1 = frequently interrupts the flow to work out the next move; 3 = some forward planning, reasonable progression; 5 = obviously planned course with efficient transitions between moves.
5. PERFORMANCE (overall performance): 1 = very poor; 3 = competent; 5 = clearly superior.
6. FINAL_QUALITY (quality of final product): 1 = very poor; 3 = competent; 5 = clearly superior.

The global rating score (GRS) is the sum of the 6 items (6 to 30).

Ground every score in specific moments of the video. Positions are normalised frame coordinates: x and y from 0 to 1, origin at the top left.

Answer with one JSON object only, in a ```json block, with exactly these keys:

{
  "task_seen": "what exercise you saw, in one sentence",
  "observations": [
    {"t_start": 12.0, "t_end": 18.5, "item": "RESPECT", "valence": "negative",
     "finding": "what you saw, concretely", "x": 0.42, "y": 0.55}
  ],
  "counts": {"needle_passes_completed": 0, "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0},
  "osats": {
    "RESPECT":       {"score": 0, "rationale": "...", "evidence_t": [12.0]},
    "SUTURE":        {"score": 0, "rationale": "...", "evidence_t": []},
    "MOTION":        {"score": 0, "rationale": "...", "evidence_t": []},
    "FLOW":          {"score": 0, "rationale": "...", "evidence_t": []},
    "PERFORMANCE":   {"score": 0, "rationale": "...", "evidence_t": []},
    "FINAL_QUALITY": {"score": 0, "rationale": "...", "evidence_t": []}
  },
  "grs": 0,
  "confidence": "low | medium | high",
  "coaching": [
    {"priority": 1, "issue": "...", "evidence_t": [], "what_to_do": "a concrete drill or change for the next attempt"}
  ],
  "how_i_looked": "which parts you examined closely and why, which cues mattered most to your scores, and what you could not judge from this view"
}

Give 5 to 15 observations, positive and negative, spread across the whole clip, and 2 to 4 coaching points ordered by how much they would raise the score.
