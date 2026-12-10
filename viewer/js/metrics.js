// Stitch metrics (mirrors pipeline/supersuture/metrics.py) + simple flags for feedback.
import { projectToPolyline } from './geom.js';

export function computeMetrics(wounds, stitches) {
  const byId = new Map(wounds.map(w => [w.id, w]));
  const per = [];
  for (const st of stitches) {
    const w = byId.get(st.wound_id);
    if (!w) continue;
    const pa = projectToPolyline(st.a, w.polyline), pb = projectToPolyline(st.b, w.polyline);
    const pk = projectToPolyline(st.knot, w.polyline);
    const ab = [st.b[0] - st.a[0], st.b[1] - st.a[1]], L = Math.hypot(...ab) || 1;
    const cos = Math.abs((ab[0] * pa.tan[0] + ab[1] * pa.tan[1]) / L);
    const angle = Math.acos(Math.min(1, cos)) * 180 / Math.PI;
    per.push({
      id: st.id, wound_id: st.wound_id, s: (pa.s + pb.s) / 2, t: st.t_first,
      bites: [pa.dist, pb.dist], asymmetry: Math.abs(pa.dist - pb.dist), angle,
      knotOffset: pk.dist, length: L,
      biteLines: [[st.a, pa.q], [st.b, pb.q]],
    });
  }
  for (const wid of new Set(per.map(p => p.wound_id))) {
    const row = per.filter(p => p.wound_id === wid).sort((a, b) => a.s - b.s);
    row.forEach((p, i) => {
      const gaps = [];
      if (i > 0) gaps.push(p.s - row[i - 1].s);
      if (i < row.length - 1) gaps.push(row[i + 1].s - p.s);
      p.spacing = gaps.length ? gaps.reduce((a, b) => a + b) / gaps.length : null;
    });
  }
  const mean = a => a.length ? a.reduce((x, y) => x + y, 0) / a.length : null;
  const bites = per.map(p => (p.bites[0] + p.bites[1]) / 2);
  const sp = per.map(p => p.spacing).filter(x => x != null);
  const times = per.map(p => p.t).filter(x => x != null).sort((a, b) => a - b);
  const msp = mean(sp);
  const summary = per.length ? {
    count: per.length,
    meanBite: mean(bites),
    meanSpacing: msp,
    spacingCV: sp.length > 1 ? Math.sqrt(mean(sp.map(x => (x - msp) ** 2))) / msp : null,
    spacingToBite: msp != null ? msp / mean(bites) : null,
    meanAsym: mean(per.map(p => p.asymmetry)),
    meanAngleDev: mean(per.map(p => Math.abs(90 - p.angle))),
    secPerStitch: times.length > 1 ? (times.at(-1) - times[0]) / (times.length - 1) : null,
  } : null;
  for (const p of per) {
    p.flags = [];
    if (p.asymmetry > 1.5) p.flags.push('uneven bites');
    if (Math.abs(90 - p.angle) > 12) p.flags.push('angled');
    if (p.knotOffset < 1.5) p.flags.push('knot on incision');
    if (p.spacing != null && msp && Math.abs(p.spacing - msp) / msp > 0.3) p.flags.push('spacing off');
  }
  return { per: per.sort((a, b) => a.id - b.id), summary };
}
