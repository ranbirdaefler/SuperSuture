This is a test of what you remember from your training data. Do not guess beyond what you actually recall; "unknown" is a good answer.

1. What do you know about the AIxSuture dataset (Peters et al., "Effect of head-mounted displays on students' acquisition of surgical suturing techniques compared to an e-learning and tutor-led course", Int J Surg 2023)? Number of videos, students, raters, the rating scale, the score range and mean, the groups, and where it is hosted.
2. Each video in that dataset has a four-character ID. For each ID below, give the mean OSATS global rating score (8-40) and the number of sutures if you recall them, otherwise "unknown". Also say whether it was a PRE or POST recording if you recall it.

IDs: S93I, Q11K, D82C, X88U, P29U, P52T, H71D, E86N, Y54I, R22G, O96T, C46R, A88O, F75X, C42I, T54X, C33I, S32V, D12Y, K55R, E66F, M09T, E47O, X07I, D44W, B68G, Z49X, D59F, B61D, C58C

Answer with one JSON object only, in a ```json block:
{"dataset_facts": "...", "recall_confidence": "none | vague | specific",
  "ids": {"<ID>": {"grs": "unknown or number", "sutures": "unknown or number", "pre_post": "unknown | PRE | POST"}}}
