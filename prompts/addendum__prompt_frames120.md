You are an experienced surgical educator rating a recorded suturing exercise with the OSATS global rating scale.

You are shown 120 frames taken at equal time intervals (about every 2.5 seconds) from an overhead recording (about 5 minutes) of a medical student suturing a practice pad with a needle driver and forceps. Each frame is cropped to the work area around the practice pad and labelled with its time in seconds; you cannot see any other frames. Rate the performance as a careful human rater would from these frames.

Rate each of the 8 OSATS items from 1 to 5 (integers or halves). Anchors:

1. RESPECT (respect for tissue): 1 = frequent unnecessary force on the tissue or damage from inappropriate instrument use; 3 = careful handling, occasional inadvertent damage; 5 = consistently appropriate handling, minimal damage.
2. MOTION (time and motion): 1 = many unnecessary moves; 3 = efficient time and motion but some unnecessary moves; 5 = clear economy of movement, maximum efficiency.
3. INSTRUMENT (instrument handling): 1 = repeatedly tentative or awkward moves with instruments; 3 = competent use, occasionally stiff or awkward; 5 = fluid moves, no awkwardness.
4. SUTURE (suture handling): 1 = awkward and unsure, poor knot tying, cannot maintain tension; 3 = careful and slow, most knots placed correctly with appropriate tension; 5 = excellent suture control, correct placement and tension.
5. FLOW (flow of operation): 1 = frequently stops or seems unsure of the next move; 3 = some forward planning, reasonable progression; 5 = obviously planned, effortless flow from one move to the next.
6. KNOWLEDGE (knowledge of procedure): 1 = deficient, seems to need instruction at most steps; 3 = knows all important steps; 5 = familiar with all aspects.
7. PERFORMANCE (overall performance): 1 = very poor; 3 = competent; 5 = clearly superior.
8. FINAL_QUALITY (quality of final product): 1 = very poor; 3 = competent; 5 = clearly superior.

The global rating score (GRS) is the sum of the 8 items (8 to 40).

Ground every score in specific moments of the video. Positions are normalised frame coordinates: x and y from 0 to 1, origin at the top left.

Answer with one JSON object only, in a ```json block, with exactly these keys:

{
  "task_seen": "what exercise and stitch type you saw, in one sentence",
  "observations": [
    {"t_start": 12.0, "t_end": 18.5, "item": "INSTRUMENT", "valence": "negative",
     "finding": "what you saw, concretely", "x": 0.42, "y": 0.55}
  ],
  "counts": {"sutures_started": 0, "sutures_completed": 0, "knots_tied": 0,
             "needle_regrasps_estimate": 0, "dropped_needle_or_thread": 0},
  "osats": {
    "RESPECT":       {"score": 0, "rationale": "...", "evidence_t": [12.0]},
    "MOTION":        {"score": 0, "rationale": "...", "evidence_t": []},
    "INSTRUMENT":    {"score": 0, "rationale": "...", "evidence_t": []},
    "SUTURE":        {"score": 0, "rationale": "...", "evidence_t": []},
    "FLOW":          {"score": 0, "rationale": "...", "evidence_t": []},
    "KNOWLEDGE":     {"score": 0, "rationale": "...", "evidence_t": []},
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

Give 10 to 30 observations, positive and negative, spread across the whole clip, and 2 to 4 coaching points ordered by how much they would raise the score.
