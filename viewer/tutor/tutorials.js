// Stitch catalogue + tutorial steps. Each step names the tracker phase that
// completes it, so the tutorial advances by itself as the video/camera shows
// the user doing it. "track" says whether the tracker can follow it yet.
export const STITCHES = [
  {
    id: 'simple_interrupted', name: 'Simple interrupted', track: true,
    use: 'The default closure for most straight or gently curved lacerations. Each stitch is independent, so one failing does not open the whole wound.',
    bite: [3, 5], spacingFactor: 1.0,
    steps: [
      { phase: 'approach', title: 'Load & aim', detail: 'Grip the needle two-thirds back from the tip. Aim for the far edge, a bite of about 4 mm out from the wound.' },
      { phase: 'bite', title: 'Bite through', detail: 'Enter at 90°, rotate the wrist and follow the needle\'s curve through both edges. Exit the same distance out on the near side.' },
      { phase: 'pull', title: 'Pull through', detail: 'Grasp the needle with the driver, follow its curve out and pull until a short tail of 2–3 cm is left.' },
      { phase: 'tie', title: 'Instrument tie', detail: 'Double throw, then two single throws in alternating directions. Lay the knot to one side, off the incision line.' },
      { phase: 'done', title: 'Cut & check', detail: 'Cut the tails to about 5 mm. The edges should just touch and turn slightly outward.' },
    ],
  },
  {
    id: 'running', name: 'Simple running', track: false,
    use: 'Fast closure of long, clean, low-tension wounds. Even tension along the line, but one break loosens everything.',
    bite: [3, 5], spacingFactor: 1.0,
    steps: [
      { phase: 'approach', title: 'Anchor knot', detail: 'Place a simple interrupted stitch at one end and cut only the tail.' },
      { phase: 'bite', title: 'Continuous bites', detail: 'Keep passing the needle at the same angle, spaced evenly, without tying.' },
      { phase: 'pull', title: 'Keep tension', detail: 'Pull each pass snug. Your forceps hand holds the line so it doesn\'t slacken.' },
      { phase: 'tie', title: 'Tie off', detail: 'Leave the last loop, tie the free end to it.' },
      { phase: 'done', title: 'Cut & check', detail: 'Even spacing, no puckering.' },
    ],
  },
  {
    id: 'vertical_mattress', name: 'Vertical mattress', track: false,
    use: 'Wound edges that want to roll inward, or areas needing eversion (e.g. thin or lax skin). "Far-far, near-near".',
    bite: [6, 8], spacingFactor: 1.2,
    steps: [
      { phase: 'approach', title: 'Far bite', detail: 'Enter about 6–8 mm from the edge and go deep to the near side.' },
      { phase: 'bite', title: 'Reverse, near bite', detail: 'Turn the needle around. Re-enter 1–2 mm from the edge on the same side, shallow, back across.' },
      { phase: 'pull', title: 'Pull through', detail: 'Both tails end up on the starting side.' },
      { phase: 'tie', title: 'Tie', detail: 'Instrument tie on the starting side; the edges should evert.' },
      { phase: 'done', title: 'Cut & check', detail: 'Edges raised into a slight ridge.' },
    ],
  },
  {
    id: 'horizontal_mattress', name: 'Horizontal mattress', track: false,
    use: 'Wounds under tension, or to spread tension along the edge. Good for fragile skin.',
    bite: [4, 6], spacingFactor: 1.5,
    steps: [
      { phase: 'approach', title: 'First pass', detail: 'Simple bite across the wound.' },
      { phase: 'bite', title: 'Step along & back', detail: 'Move 5 mm along the wound on the far side and pass back across, parallel to the first.' },
      { phase: 'pull', title: 'Pull through', detail: 'Both tails on the starting side, a "box" of thread.' },
      { phase: 'tie', title: 'Tie', detail: 'Tie without strangling the edges.' },
      { phase: 'done', title: 'Cut & check', detail: 'Edges everted, tension spread.' },
    ],
  },
  {
    id: 'subcuticular', name: 'Running subcuticular', track: false,
    use: 'Cosmetic closure of clean, low-tension linear wounds; no stitch marks on the surface.',
    bite: [2, 3], spacingFactor: 1.0,
    steps: [
      { phase: 'approach', title: 'Anchor', detail: 'Start just beyond the wound end and bury the anchor.' },
      { phase: 'bite', title: 'Horizontal dermal bites', detail: 'Take bites parallel to the surface, alternating sides, each starting opposite where the last ended.' },
      { phase: 'pull', title: 'Snug down', detail: 'Pull gently to bring the edges together like a zipper.' },
      { phase: 'tie', title: 'Secure', detail: 'Exit beyond the far end and secure.' },
      { phase: 'done', title: 'Check', detail: 'A fine, flat line with no visible thread.' },
    ],
  },
];

export const PHASE_ORDER = ['idle', 'approach', 'bite', 'pull', 'tie', 'done'];

// Simple scoring rules (Merck-style rules of thumb): bite 3-5 mm, equal on both
// sides, perpendicular to the wound, spacing about equal to the bite, knot off the line.
export function grade(st, stitchType) {
  const [bmin, bmax] = stitchType.bite;
  const bite = (st.bite_far + st.bite_near) / 2;
  const g = {};
  g.bite = bite >= bmin && bite <= bmax ? 'good' : (bite >= bmin - 1 && bite <= bmax + 1.5 ? 'ok' : 'bad');
  g.asym = st.asym <= 1 ? 'good' : st.asym <= 2 ? 'ok' : 'bad';
  g.angle = st.angle_deg <= 10 ? 'good' : st.angle_deg <= 20 ? 'ok' : 'bad';
  g.knot = st.knot_offset >= 1.5 ? 'good' : st.knot_offset >= 0.8 ? 'ok' : 'bad';
  if (st.spacing_next != null) {
    const r = st.spacing_next / (bite * stitchType.spacingFactor);
    g.spacing = r >= 0.75 && r <= 1.5 ? 'good' : r >= 0.5 && r <= 2.2 ? 'ok' : 'bad';
  }
  return g;
}

export function coach(st, stitchType) {
  const tips = [];
  const g = grade(st, stitchType);
  const bite = (st.bite_far + st.bite_near) / 2;
  if (g.bite !== 'good') tips.push(bite < stitchType.bite[0] ? `Bites are shallow (${bite.toFixed(1)} mm). Enter a little further from the edge.` : `Bites are wide (${bite.toFixed(1)} mm). Come in closer to the edge.`);
  if (g.asym !== 'good') tips.push(`Uneven sides: ${st.bite_far} mm far vs ${st.bite_near} mm near. Aim to exit as far out as you entered.`);
  if (g.angle !== 'good') tips.push(`Stitch is ${st.angle_deg}° off perpendicular. Square up to the wound before you bite.`);
  if (g.knot !== 'good') tips.push('Knot is sitting on the incision. Pull it over to one side.');
  if (g.spacing && g.spacing !== 'good') tips.push(st.spacing_next > bite ? `Gap to the next stitch is ${st.spacing_next} mm, wider than your bite. Place them closer.` : `Stitches are crowded (${st.spacing_next} mm apart).`);
  if (!tips.length) tips.push('Clean stitch. Keep it up.');
  return tips;
}
