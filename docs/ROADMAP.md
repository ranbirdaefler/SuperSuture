# Roadmap

## Now: MVP on recorded clips
- [x] Pad detection for any rectangular pad, no template
- [x] Wound centre-lines, stitch entry/exit/knot, per-stitch scores
- [x] Step machine (approach > bite > pull > tie > done) and needle-crossing events
- [x] Replica viewer (Demo / Replay / Live) and tutor page
- [ ] Validate on AIxSuture clips and tune thresholds (next)

## Next
1. **Instrument pose model.** Replace the steel-blob heuristic: SAM 2 click-to-track
   on 20–30 clips (4070 Ti Super) for auto-labels, then a small YOLO-pose model
   for tip / hinge / handle. Biggest accuracy gain for steps and tool tracking.
2. **Merge the two viewers.** Bring the tutor's catalogue, auto-advancing steps,
   next-stitch target and coaching into the replica viewer and retire the
   separate page.
3. **Real scale.** Printed corner markers or a per-kit pad size so
   `mm_assumed` becomes false.
4. **Live tracking.** Same pipeline in the browser (WebGPU / ONNX) or a local
   server at 15–30 fps. Phone pairing by QR over WebRTC for Windows users.
5. **More stitch types tracked**: running, mattress, subcuticular (tutorials exist).
6. **Photo-only scoring**: one top-down photo of a finished closure → scores.
   The easiest product to ship to kit makers.

## Known limits
- Real video: resting hands hide the wound most of the time. Stitch
  detection on AIxSuture finds about half the stitches (see TESTING.md).
- Instruments are found by colour and shape only; cluttered scenes or
  non-steel tools confuse them.
- Needle and thread are not tracked between quiet frames; stitches appear when
  the user lifts away.
- No depth, tension or eversion (one overhead camera can't see them).
- Scale is assumed until the pad size is given.
- MediaPipe in Python needs a desktop OpenGL/EGL stack; on headless machines it
  switches itself off and the rest still runs.
