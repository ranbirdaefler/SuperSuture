# Architecture

## Big idea

Don't reconstruct the scene. Estimate a **small structured state** (where the
pad is, where the wounds run, where the instrument tips are, which stitches
exist and what step the user is on) and draw everything from that state. The
replica, the tutorial and the scores all read the same `state.json`.

## Coordinate frame

Pad millimetres, origin at the pad's top-left corner as the camera sees it,
x to the right, y down. The pad is flat, so a single homography
(`pad.H_px_to_mm`) maps any video pixel onto it. Wound-local coordinates are
`s` (distance along the incision) and `d` (signed distance across it); bites,
angles and spacing are measured there.

Scale is **assumed** (`--pad-mm`, default 150 mm long side) until the real pad
size is given. Everything is then off by the same factor, so ratios
(symmetry, spacing ÷ bite) are still right.

## Pipeline (`pipeline/`)

`extract_state.py` drives the modules in `supersuture/`:

1. **Background.** Per-pixel median of ~25 frames from the start of the clip
   wipes out moving hands and tools.
2. **Pad** (`pad.py`). k-means in Lab on a downscaled background. Each colour
   cluster's biggest blob is scored on being central, solid and rectangular.
   The winning quad is then snapped to the real edges at full resolution
   (`refine_quad`). Falls back to "pad fills the frame". Manual corners
   override everything.
3. **Wounds** (`wounds.py`). Black-hat filter (thin dark things, any pad colour)
   on the flattened pad, long thin blobs only, centre-line by binned PCA,
   collinear pieces merged.
4. **Per frame**, at `--fps` (default 10):
   - **Hands** (`hands.py`): MediaPipe hand landmarker, 21 points, mapped to mm
     with a rough height.
   - **Instruments** (`tools.py`): steel-coloured, elongated foreground blobs.
     Tip = end nearest the pad centre. `R` = needle driver (right hand),
     `L` = forceps. Identity kept by proximity. *Weakest part on real video.*
   - **Quiet test**: nothing big over the wound band and little motion for 2
     frames in a row.
   - **Stitches** (`stitches.py`, quiet frames only, every 0.5 s): register the
     frame to the background (ECC), new thin dark pixels = thread. A stitch is
     thread on both sides of the wound. The bar direction is found by voting so
     knot tails don't skew it; endpoints are the ends of the continuous run.
     `StitchTracker` merges sightings; 2 sightings confirm a stitch.
   - **Steps** (`phases.py`): state machine, see below.
5. **Metrics** (`metrics.py`): per stitch bite A/B, asymmetry, angle to the
   wound, knot offset, spacing. Summary: means, spacing evenness,
   spacing ÷ bite (rule of thumb ≈ 1), seconds per stitch.

### Step machine

```
idle ──driver closing in / within 25 mm──► approach
approach ──needle crosses the wound / tip within 5 mm──► bite
bite ──tip > 6 mm away again──► pull
pull ──tips < 30 mm apart near the wound──► tie
any ──new stitch confirmed──► done ──► approach (next stitch)
```

A crossing (`needle_cross` event) is the driver tip changing sides of the
wound while close to it. The user picks the stitch first, so we only confirm
an expected sequence rather than recognise arbitrary actions. The tutor keeps
the step list visible so a missed detection never blocks the user.

## Viewers (`viewer/`)

Both are plain ES modules with three.js r170 bundled in `viewer/vendor/` (no
build step, works offline). Serve the repo root with `serve.py` (it supports
HTTP Range so video seeking works).

- **Replica viewer** (`index.html`, `js/`): toon shading with ink outlines
  (OutlineEffect), Demo / Replay / Live modes, MediaPipe hands in the browser
  for Live, **Set pad corners** (click 4 corners on the inset, get the exact CLI
  command), timeline with stitch markers, closure summary.
- **Tutor** (`tutor.html`, `tutor/`): stitch catalogue (simple interrupted,
  running, vertical/horizontal mattress, subcuticular), a tutorial that advances
  itself from the detected steps, a pulsing next-stitch target placed at the
  recommended bite and spacing, live thread drawn while pulling and tying, graded
  stitch cards with coaching text. It converts the pipeline's state with
  `normalize()` in `tutor/app.js`.

Look and feel: warm pearl white (`#faf6ef`) and red (`#c8102e`), rounded,
slightly cartoon. Not over the top.

## Why classical CV first

It needs no training data, runs on a laptop CPU at 40+ analysed fps, and
gives a working loop now. Each heuristic sits behind a small module boundary
so it can be swapped for a learned model (instrument pose first) without
touching the state format or the viewers.
