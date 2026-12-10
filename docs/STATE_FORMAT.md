# `state.json` (version 1)

Written by `pipeline/extract_state.py`. All positions are pad millimetres
unless the name ends in `_px`.

```jsonc
{
  "version": 1,
  "source": { "video": "clip.mp4", "fps": 30, "width": 1920, "height": 1080,
              "duration": 312.4, "t0": 0, "t1": 312.4, "analysis_fps": 10 },
  "pad": {
    "corners_px": [[x,y] x4],          // tl, tr, br, bl in video pixels
    "width_mm": 150, "height_mm": 100,
    "H_px_to_mm": [[3x3]], "H_mm_to_px": [[3x3]],
    "mm_assumed": true,                // scale is a guess until the real pad size is given
    "fills_frame": false               // true = no pad edge found, whole frame used
  },
  "wounds": [ { "id": 0, "polyline": [[x,y], ...], "length_mm": 88.0, "width_mm": 1.6 } ],
  "stitches": [ {
    "id": 1, "wound_id": 0, "s": 12.3,  // s = distance along the wound
    "a": [x,y], "b": [x,y],            // the two needle punctures (one each side)
    "knot": [x,y],
    "t_first": 9.7, "t_last": 50.0, "hits": 12   // seconds; hits = quiet-frame sightings
  } ],
  "metrics": {
    "per_stitch": [ { "id": 1, "wound_id": 0, "s": 12.3,
      "bite_a": 4.9, "bite_b": 5.1,    // distance of each puncture from the wound line
      "asymmetry": 0.2, "angle_deg": 88.0,   // angle to the wound (90 = perpendicular)
      "knot_offset": 2.1, "length": 10.2, "spacing": 12.0, "t": 9.7 } ],
    "summary": { "count": 5, "mean_bite": 5.9, "mean_asymmetry": 0.7,
      "mean_angle_dev": 3.6, "mean_spacing": 13.3, "spacing_cv": 0.08,
      "spacing_to_bite": 2.25, "sec_per_stitch": 9.0 }
  },
  "events": [                          // time-ordered
    { "t": 3.0, "type": "phase", "phase": "approach" },
    { "t": 4.6, "type": "needle_cross", "wound_id": 0, "s": 11.8 },
    { "t": 10.2, "type": "stitch_done", "count": 1 }
  ],
  "frames": [ {                        // one per analysed frame
    "t": 4.6,
    "tools": [ { "id": "R", "tip": [x,y], "base": [x,y] },   // R = needle driver, L = forceps
               { "id": "L", "tip": [x,y], "base": [x,y] } ],
    // optional, learned tracker only: point / middle / tail in pad mm (null = unknown).
    // held = in the driver's jaws; inferred = not seen this frame, carried along with the
    // driver's grip (held) or kept where it was last seen lying (not held, up to 3 s)
    "needle": { "conf": 0.6, "held": true, "inferred": false, "pts": [[x,y], [x,y], null] },
    "hands": [ { "side": "Right", "score": 0.93, "pts": [[x,y,z] x21] } ],  // z = mm towards camera
    "occ": 0.031,                      // share of the wound band covered
    "motion": 0.03,                    // share of the wound band that changed since the last frame
    "quiet": false,                    // stitches are only measured on quiet frames
    "phase": "bite"                    // idle | approach | bite | pull | tie | done
  } ]
}
```

Notes

- `hands` is absent when the run used `--no-hands` or MediaPipe failed to load.
- `t_first` is when the finished stitch was first seen on a quiet frame, i.e.
  just after the user lifted away, not when the needle went in. Use the
  `needle_cross` events for that.
- The tutor (`viewer/tutor/app.js`, `normalize()`) converts this into a flatter
  shape: `tools` keyed `driver` / `forceps`, stitches with `entry` / `exit`,
  hands as outline polygons.
