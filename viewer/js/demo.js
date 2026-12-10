// Built-in demo: a synthetic session in the same state format the pipeline writes,
// plus a cartoon "camera feed" so the inset has something to show.
import { homography, applyH } from './geom.js';

const PAD = { width_mm: 150, height_mm: 100 };
const CORNERS = [[300, 110], [1010, 135], [985, 640], [280, 610]];
const WOUND = [[51, 52.5], [63, 51.2], [75, 50.2], [87, 49.8], [99, 50]];
// x along pad, bite A, bite B, tilt (deg)
const PLAN = [[55, 5, 5, 0], [61.5, 5, 5.2, 2], [68, 4.6, 5, 0], [76.5, 3.6, 6.4, 0], [83, 5, 5, 14], [89.5, 5.2, 4.8, -2]];
const CYCLE = 9.5, LEAD = 2.5;
export const PHASES = [
  [0, 'Load the needle'], [1.0, 'Bite: enter side A at 90°'], [2.2, 'Drive across, follow the curve'],
  [3.4, 'Exit side B, same distance from the edge'], [4.2, 'Pull the thread through'],
  [5.4, 'Instrument tie: 2 + 1 + 1 throws'], [7.6, 'Cut the tails'], [8.2, 'Hands off, measuring…'],
];

const woundY = x => {
  for (let i = 0; i < WOUND.length - 1; i++) {
    const [ax, ay] = WOUND[i], [bx, by] = WOUND[i + 1];
    if (x >= ax && x <= bx) return ay + (by - ay) * (x - ax) / (bx - ax);
  }
  return x < WOUND[0][0] ? WOUND[0][1] : WOUND.at(-1)[1];
};

function stitchGeom([x, ba, bb, tilt], id) {
  const y = woundY(x);
  let tx = 1, ty = (woundY(x + 1) - woundY(x - 1)) / 2;
  const tl = Math.hypot(tx, ty); tx /= tl; ty /= tl;
  const nx = -ty, ny = tx;
  const th = tilt * Math.PI / 180;
  const dx = Math.cos(th) * nx + Math.sin(th) * tx, dy = Math.cos(th) * ny + Math.sin(th) * ty;
  const k = 1 / Math.cos(th);
  return {
    id, wound_id: 0,
    a: [x - dx * ba * k, y - dy * ba * k], b: [x + dx * bb * k, y + dy * bb * k],
    knot: [x + dx * 2.8, y + dy * 2.8], dir: [dx, dy],
    t_first: LEAD + (id - 1) * CYCLE + 8.2,
  };
}

// canonical right hand, x = towards fingertips, y = lateral (thumb negative), z = up
const HAND = [[0,0,0],[18,-20,-4],[33,-34,-6],[46,-42,-6],[57,-47,-6],[68,-18,2],[92,-20,0],[106,-21,-3],[117,-21,-6],
  [72,-1,3],[98,-1,1],[114,-1,-3],[126,-1,-7],[68,15,2],[91,16,0],[105,17,-3],[115,17,-6],[60,29,0],[77,33,-1],[88,35,-3],[97,37,-5]];

function handPose(wrist, fwd, mirror, curl, lift) {
  const [fx, fy] = fwd, lx = -fy * (mirror ? -1 : 1), ly = fx * (mirror ? -1 : 1);
  const pts = HAND.map(p => p.slice());
  for (const f of [[1, 2, 3, 4], [5, 6, 7, 8], [9, 10, 11, 12], [13, 14, 15, 16], [17, 18, 19, 20]]) {
    const base = HAND[f[0]];
    f.slice(1).forEach((j, k) => {
      const c = curl * (k + 1) / 3;
      pts[j] = [base[0] + (HAND[j][0] - base[0]) * (1 - 0.42 * c), base[1] + (HAND[j][1] - base[1]) * (1 - 0.2 * c), HAND[j][2] - 14 * c];
    });
  }
  return pts.map(([x, y, z]) => [wrist[0] + 0.92 * (x * fx + y * lx), wrist[1] + 0.92 * (x * fy + y * ly), z + lift]);
}

const lerp = (a, b, t) => [a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t];
const ease = t => t < 0.5 ? 2 * t * t : 1 - (-2 * t + 2) ** 2 / 2;
const norm = v => { const l = Math.hypot(...v) || 1; return [v[0] / l, v[1] / l]; };

function toolsAt(st, u) {
  const A = st.a, B = st.b, K = st.knot, d = st.dir;
  const rest = [178, 86], frest = [-28, 84];
  const approach = [A[0] + 8, A[1] - 6];
  let tip, ftip;
  const seg = (t0, t1) => ease(Math.min(1, Math.max(0, (u - t0) / (t1 - t0))));
  if (u < 1.0) tip = lerp(rest, approach, seg(0, 1.0));
  else if (u < 2.2) tip = lerp(approach, A, seg(1.0, 2.2));
  else if (u < 3.4) { const s = seg(2.2, 3.4); tip = lerp(A, B, s); tip[0] += Math.sin(s * Math.PI) * 2.5; }
  else if (u < 4.2) tip = lerp(B, [B[0] + 4, B[1] - 3], seg(3.4, 4.2));
  else if (u < 5.4) tip = lerp([B[0] + 4, B[1] - 3], [B[0] + d[0] * 24, B[1] + d[1] * 24], seg(4.2, 5.4));
  else if (u < 7.6) { const s = (u - 5.4) / 2.2, a = s * Math.PI * 5; tip = [K[0] + Math.cos(a) * 7 + 4, K[1] + Math.sin(a) * 5 + 3]; }
  else tip = lerp([K[0] + 6, K[1] + 3], rest, seg(7.6, 8.2));
  if (u < 2.2) ftip = lerp(frest, [A[0] - 3, A[1] - 3], seg(0, 2.2));
  else if (u < 4.2) ftip = lerp([A[0] - 3, A[1] - 3], [B[0] - 1, B[1] + 2], seg(2.2, 4.2));
  else if (u < 7.6) ftip = [B[0] + d[0] * 14 - 8, B[1] + d[1] * 14 + Math.sin(u * 3) * 1.5];
  else ftip = lerp([B[0] + d[0] * 14 - 8, B[1] + d[1] * 14], frest, seg(7.6, 8.2));
  const rdir = norm([1, 0.62 + 0.12 * Math.sin(u)]), ldir = norm([-1, 0.55]);
  const base = [tip[0] + rdir[0] * 100, tip[1] + rdir[1] * 100];
  const fbase = [ftip[0] + ldir[0] * 90, ftip[1] + ldir[1] * 90];
  const curl = 0.55 + (u > 5.4 && u < 7.6 ? 0.2 * Math.sin(u * 9) : 0);
  return {
    tools: [{ id: 'R', tip, base }, { id: 'L', tip: ftip, base: fbase }],
    hands: [
      { side: 'Right', pts: handPose([tip[0] + rdir[0] * 158, tip[1] + rdir[1] * 158], [-rdir[0], -rdir[1]], false, curl, -10) },
      { side: 'Left', pts: handPose([ftip[0] + ldir[0] * 140, ftip[1] + ldir[1] * 140], [-ldir[0], -ldir[1]], true, 0.6, -12) },
    ],
  };
}

export function makeDemoState() {
  const stitches = PLAN.map((p, i) => stitchGeom(p, i + 1));
  const duration = LEAD + PLAN.length * CYCLE + 2.5;
  const frames = [];
  for (let t = 0; t <= duration; t += 1 / 20) {
    const k = Math.floor((t - LEAD) / CYCLE), u = t - LEAD - k * CYCLE;
    const fr = { t: +t.toFixed(3) };
    if (t >= LEAD && k < PLAN.length && u < 8.2) {
      Object.assign(fr, toolsAt(stitches[k], u));
      fr.phase = PHASES.filter(p => p[0] <= u).at(-1)[1];
      fr.step = PHASES.findIndex(p => p[1] === fr.phase);
      fr.quiet = false;
    } else {
      fr.tools = []; fr.hands = []; fr.quiet = true;
      fr.phase = t < LEAD ? 'Ready: pick a wound and a stitch' : (k >= PLAN.length ? 'Closure complete' : 'Hands off, measuring…');
      fr.step = 7;
    }
    fr.stitch = Math.min(PLAN.length, Math.max(1, k + 1));
    frames.push(fr);
  }
  const padRect = [[0, 0], [PAD.width_mm, 0], [PAD.width_mm, PAD.height_mm], [0, PAD.height_mm]];
  return {
    version: 1, demo: true,
    source: { video: 'demo (synthetic)', width: 1280, height: 720, fps: 20, duration },
    pad: { ...PAD, corners_px: CORNERS, H_mm_to_px: homography(padRect, CORNERS), H_px_to_mm: homography(CORNERS, padRect), mm_assumed: true },
    wounds: [{ id: 0, polyline: WOUND, length_mm: 48, width_mm: 1.6 }],
    stitches: stitches.map(({ dir, ...s }) => s),
    frames,
  };
}

// Cartoon top-down "camera" for the inset in demo mode (drawn in video pixel space).
export function drawDemoFeed(ctx, state, frame, t, cw, ch) {
  const sx = cw / 1280, sy = ch / 720, H = state.pad.H_mm_to_px;
  const P = (x, y) => { const [u, v] = applyH(H, x, y); return [u * sx, v * sy]; };
  const g = ctx.createLinearGradient(0, 0, cw, ch);
  g.addColorStop(0, '#495361'); g.addColorStop(1, '#353d48');
  ctx.fillStyle = g; ctx.fillRect(0, 0, cw, ch);
  const pad = [[0, 0], [150, 0], [150, 100], [0, 100]].map(p => P(...p));
  ctx.fillStyle = 'rgba(0,0,0,0.25)';
  ctx.beginPath(); pad.forEach(([x, y], i) => (i ? ctx.lineTo(x + 6 * sx, y + 9 * sy) : ctx.moveTo(x + 6 * sx, y + 9 * sy))); ctx.fill();
  ctx.fillStyle = '#ecbfa9';
  ctx.beginPath(); pad.forEach(([x, y], i) => (i ? ctx.lineTo(x, y) : ctx.moveTo(x, y))); ctx.fill();
  const path = pts => { ctx.beginPath(); pts.forEach((p, i) => { const [x, y] = P(...p); i ? ctx.lineTo(x, y) : ctx.moveTo(x, y); }); };
  ctx.lineCap = 'round';
  for (const w of state.wounds) {
    path(w.polyline); ctx.strokeStyle = '#d98d95'; ctx.lineWidth = 7 * sx; ctx.stroke();
    path(w.polyline); ctx.strokeStyle = '#5d1322'; ctx.lineWidth = 3 * sx; ctx.stroke();
  }
  for (const st of state.stitches) {
    if (t < st.t_first) continue;
    path([st.a, st.b]); ctx.strokeStyle = '#1e2638'; ctx.lineWidth = 2.6 * sx; ctx.stroke();
    const [kx, ky] = P(...st.knot); ctx.fillStyle = '#1e2638'; ctx.beginPath(); ctx.arc(kx, ky, 4 * sx, 0, 7); ctx.fill();
  }
  for (const tl of frame?.tools || []) {
    const [ax, ay] = P(...tl.tip), [bx, by] = P(...tl.base);
    const nx = -(by - ay), ny = bx - ax, nl = Math.hypot(nx, ny) || 1;
    ctx.fillStyle = '#c9ced3';
    ctx.beginPath();
    ctx.moveTo(ax + nx / nl * 2 * sx, ay + ny / nl * 2 * sx); ctx.lineTo(bx + nx / nl * 6 * sx, by + ny / nl * 6 * sx);
    ctx.lineTo(bx - nx / nl * 6 * sx, by - ny / nl * 6 * sx); ctx.lineTo(ax - nx / nl * 2 * sx, ay - ny / nl * 2 * sx); ctx.fill();
  }
  const bones = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[9,10],[10,11],[11,12],[13,14],[14,15],[15,16],[0,17],[17,18],[18,19],[19,20],[5,9],[9,13],[13,17]];
  for (const h of frame?.hands || []) {
    const pts = h.pts.map(p => P(p[0], p[1]));
    ctx.strokeStyle = '#7fa6d9'; ctx.lineWidth = 15 * sx; ctx.lineJoin = 'round';
    for (const [a, b] of bones) { ctx.beginPath(); ctx.moveTo(...pts[a]); ctx.lineTo(...pts[b]); ctx.stroke(); }
    ctx.fillStyle = '#7fa6d9';
    ctx.beginPath(); [0, 5, 9, 13, 17].forEach((i, k) => (k ? ctx.lineTo(...pts[i]) : ctx.moveTo(...pts[i]))); ctx.fill();
  }
}
