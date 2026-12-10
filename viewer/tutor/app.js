import { Replica } from './scene.js';
import { STITCHES, PHASE_ORDER, grade, coach } from './tutorials.js';

const $ = id => document.getElementById(id);
const replica = new Replica($('three'));
const video = $('video');
const overlay = $('overlay');
const octx = overlay.getContext('2d');

let S = null;          // loaded state
let stitchType = STITCHES[0];
let woundId = 0;
let selected = null;
let playing = false, curT = 0, live = false;
let woundCum = [];     // cumulative arc length per wound
let currentSrc = null; // recorded video, restored after live mode

// ---------------------------------------------------------------- loading
async function loadFromUrl(stateUrl, videoUrl) {
  const r = await fetch(stateUrl);
  if (!r.ok) throw new Error(`${stateUrl}: ${r.status}`);
  const st = await r.json();
  const base = stateUrl.slice(0, stateUrl.lastIndexOf('/') + 1);
  setSession(st, videoUrl || base + (st.meta?.video || st.source?.video), stateUrl);
}

// The pipeline (pipeline/extract_state.py) writes the "v1" state format. The tutor
// works on a flatter shape, so convert once on load.
function hull(pts) {
  const P = pts.map(p => [p[0], p[1]]).sort((a, b) => a[0] - b[0] || a[1] - b[1]);
  const cross = (o, a, b) => (a[0] - o[0]) * (b[1] - o[1]) - (a[1] - o[1]) * (b[0] - o[0]);
  const lo = [], up = [];
  for (const p of P) { while (lo.length >= 2 && cross(lo.at(-2), lo.at(-1), p) <= 0) lo.pop(); lo.push(p); }
  for (const p of P.slice().reverse()) { while (up.length >= 2 && cross(up.at(-2), up.at(-1), p) <= 0) up.pop(); up.push(p); }
  return lo.slice(0, -1).concat(up.slice(0, -1));
}

export function normalize(st) {
  if (!st.pad) return st; // already in tutor shape
  const per = new Map((st.metrics?.per_stitch || []).map(m => [m.id, m]));
  const stitches = st.stitches.map((s, i) => {
    const m = per.get(s.id) || {};
    return {
      id: i, wound: s.wound_id, s: m.s ?? s.s, entry: s.a, exit: s.b, knot: s.knot,
      bite_far: m.bite_a, bite_near: m.bite_b, asym: m.asymmetry,
      angle_deg: m.angle_deg != null ? Math.round(Math.abs(90 - m.angle_deg) * 10) / 10 : 0,
      knot_offset: m.knot_offset, t_first: s.t_first, t_confirm: s.t_first,
    };
  });
  for (const a of stitches) {
    const next = stitches.filter(b => b.wound === a.wound && b.s > a.s).sort((x, y) => x.s - y.s)[0];
    a.spacing_next = next ? Math.round((next.s - a.s) * 10) / 10 : null;
  }
  let path = 0, idle = 0, prev = null;
  const frames = st.frames.map(f => {
    const tools = {};
    for (const tl of f.tools || []) tools[tl.id === 'R' ? 'driver' : 'forceps'] = { tip: tl.tip, tail: tl.base, vis: true };
    if (prev && tools.driver && prev.tools.driver) path += Math.hypot(tools.driver.tip[0] - prev.tools.driver.tip[0], tools.driver.tip[1] - prev.tools.driver.tip[1]);
    const phase = f.phase || 'idle';
    if (prev && phase === 'idle') idle += f.t - prev.t;
    const out = { t: f.t, tools, hands: (f.hands || []).map(h => hull(h.pts)), occ: f.occ, clean: f.quiet, phase };
    prev = out;
    return out;
  });
  const sm = st.metrics?.summary || {};
  const dur = st.source?.t1 || frames.at(-1)?.t || 0;
  return {
    version: 'tutor', meta: {
      video: st.source?.video, fps_in: st.source?.fps, frame_size: [st.source?.width, st.source?.height], source_scale: 1,
      pad_mm: [st.pad.width_mm, st.pad.height_mm], H_mm2px: st.pad.H_mm_to_px, mm_assumed: st.pad.mm_assumed,
    },
    wounds: st.wounds.map(w => ({ id: w.id, polyline: w.polyline, length_mm: w.length_mm, width_mm: w.width_mm })),
    frames, stitches, events: (st.events || []).map(e => e.type === 'needle_cross' ? { ...e, wound: e.wound_id } : e),
    summary: {
      duration_s: Math.round(dur * 10) / 10, n_stitches: stitches.length, sec_per_stitch: sm.sec_per_stitch ?? null,
      mean_bite_mm: sm.mean_bite ?? null, mean_asym_mm: sm.mean_asymmetry ?? null, mean_angle_deg: sm.mean_angle_dev ?? null,
      mean_spacing_mm: sm.mean_spacing ?? null, instrument_path_mm: { driver: path }, idle_s: Math.round(idle * 10) / 10,
    },
  };
}

function setSession(st, videoSrc, label) {
  S = normalize(st);
  woundCum = S.wounds.map(w => {
    const c = [0];
    for (let i = 1; i < w.polyline.length; i++) c.push(c[i - 1] + Math.hypot(w.polyline[i][0] - w.polyline[i - 1][0], w.polyline[i][1] - w.polyline[i - 1][1]));
    return c;
  });
  replica.build(S);
  if (videoSrc) { video.src = videoSrc; video.load(); currentSrc = videoSrc; }
  $('session').textContent = `${label || S.meta.video} · pad ${Math.round(S.meta.pad_mm[0])}×${Math.round(S.meta.pad_mm[1])} mm · ${S.summary.duration_s}s`;
  $('dropnote').classList.remove('show');
  renderWounds(); renderSummary(); renderStitchList(); renderTimeline(); renderSteps();
  seek(0);
}

$('files').addEventListener('change', e => handleFiles([...e.target.files]));
document.addEventListener('dragover', e => e.preventDefault());
document.addEventListener('drop', e => { e.preventDefault(); handleFiles([...e.dataTransfer.files]); });
async function handleFiles(files) {
  const js = files.find(f => f.name.endsWith('.json'));
  const vid = files.find(f => f.type.startsWith('video/'));
  if (!js) return alertish('Pick the .state.json (and optionally its video)');
  const st = JSON.parse(await js.text());
  setSession(st, vid ? URL.createObjectURL(vid) : null, js.name);
}
function alertish(msg) { $('session').textContent = msg; }

// ---------------------------------------------------------------- geometry helpers
function woundPoint(wid, s) {
  const w = S.wounds[wid], c = woundCum[wid], P = w.polyline;
  let i = c.findIndex(v => v >= s); if (i <= 0) i = 1; if (i < 0) i = P.length - 1;
  const f = Math.max(0, Math.min(1, (s - c[i - 1]) / ((c[i] - c[i - 1]) || 1)));
  const p = [P[i - 1][0] + (P[i][0] - P[i - 1][0]) * f, P[i - 1][1] + (P[i][1] - P[i - 1][1]) * f];
  let tx = P[i][0] - P[i - 1][0], ty = P[i][1] - P[i - 1][1]; const L = Math.hypot(tx, ty) || 1; tx /= L; ty /= L;
  let n = [ty, -tx]; if (n[1] > 0) n = [-n[0], -n[1]];   // "far" side = towards the top of the pad
  return { p, n };
}

function frameAt(t) {
  const F = S.frames;
  let lo = 0, hi = F.length - 1;
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (F[m].t <= t) lo = m; else hi = m; }
  const a = F[lo], b = F[hi];
  const f = b.t > a.t ? Math.max(0, Math.min(1, (t - a.t) / (b.t - a.t))) : 0;
  const tools = {};
  for (const k of ['driver', 'forceps']) {
    const ta = a.tools[k], tb = b.tools[k];
    if (ta && tb) tools[k] = { tip: lerp2(ta.tip, tb.tip, f), tail: lerp2(ta.tail, tb.tail, f), vis: ta.vis };
    else if (ta) tools[k] = ta;
  }
  return { ...a, t, tools };
}
const lerp2 = (p, q, f) => [p[0] + (q[0] - p[0]) * f, p[1] + (q[1] - p[1]) * f];

function context(t, fr) {
  // the last needle crossing since the previous finished stitch = where the live thread starts
  let lastCross = null, lastDone = -1;
  for (const e of S.events) {
    if (e.t > t) break;
    if (!S.wounds.length) break;
    if (e.type === 'stitch_done') { lastDone = e.t; lastCross = null; }
    if (e.type === 'needle_cross' && e.t > lastDone) lastCross = woundPoint(e.wound ?? 0, e.s).p;
  }
  // next suggested stitch along the chosen wound
  let target = null;
  if (S.wounds[woundId] && !live) {
    const done = S.stitches.filter(s => s.wound === woundId && s.t_confirm <= t).map(s => s.s).sort((a, b) => a - b);
    const bite = (stitchType.bite[0] + stitchType.bite[1]) / 2;
    const spacing = bite * stitchType.spacingFactor;
    const len = woundCum[woundId].at(-1);
    let s = done.length ? done.at(-1) + spacing : bite;
    if (done.length && done.at(-1) + spacing > len - bite / 2) s = null;
    if (s != null && fr.phase !== 'tie') {
      const { p, n } = woundPoint(woundId, s);
      target = { entry: [p[0] + n[0] * bite, p[1] + n[1] * bite], exit: [p[0] - n[0] * bite, p[1] - n[1] * bite] };
    }
  }
  return { lastCross, target, selected };
}

// ---------------------------------------------------------------- UI pieces
function renderCatalog() {
  $('catalog').innerHTML = '';
  for (const s of STITCHES) {
    const b = document.createElement('button');
    b.innerHTML = `${s.name}${s.track ? '' : '<span class="tag">guide only</span>'}`;
    b.className = s === stitchType ? 'on' : '';
    b.onclick = () => { stitchType = s; renderCatalog(); renderSteps(); renderStitchList(); };
    $('catalog').append(b);
  }
  $('stitchUse').textContent = stitchType.use;
}

function renderWounds() {
  $('wounds').innerHTML = '';
  S.wounds.forEach(w => {
    const b = document.createElement('button');
    b.className = 'chip' + (w.id === woundId ? ' on' : '');
    b.textContent = `Wound ${w.id + 1} · ${Math.round(w.length_mm)} mm`;
    b.onclick = () => { woundId = w.id; renderWounds(); };
    $('wounds').append(b);
  });
  if (!S.wounds.length) $('wounds').innerHTML = '<span class="muted small">none detected</span>';
}

let lastPhase = null;
function renderSteps(phase = 'idle') {
  const idx = stitchType.steps.findIndex(s => s.phase === phase);
  $('steps').innerHTML = stitchType.steps.map((s, i) =>
    `<li class="${i === idx ? 'now' : (idx >= 0 && i < idx ? 'done' : '')}"><b>${s.title}</b><span>${s.detail}</span></li>`).join('');
  if (phase === 'idle') $('steps').firstElementChild?.classList.add('now');
}

function renderSummary() {
  const s = S.summary;
  const cells = [
    ['Stitches', s.n_stitches], ['Sec / stitch', s.sec_per_stitch ?? '–'],
    ['Avg bite', s.mean_bite_mm != null ? s.mean_bite_mm + ' mm' : '–'], ['Avg asymmetry', s.mean_asym_mm != null ? s.mean_asym_mm + ' mm' : '–'],
    ['Avg angle', s.mean_angle_deg != null ? s.mean_angle_deg + '°' : '–'], ['Avg spacing', s.mean_spacing_mm != null ? s.mean_spacing_mm + ' mm' : '–'],
    ['Driver travel', (s.instrument_path_mm.driver / 10).toFixed(0) + ' cm'], ['Idle', s.idle_s + ' s'],
  ];
  $('summary').innerHTML = cells.map(([k, v]) => `<div><b>${v}</b><small>${k}</small></div>`).join('');
}

function renderStitchList() {
  if (!S) return;
  $('stitchList').innerHTML = S.stitches.map(st => {
    const g = grade(st, stitchType);
    const d = k => `<span class="dot ${g[k]}"></span>`;
    return `<div class="st" data-id="${st.id}">
      <div class="hd"><span>#${st.id + 1}</span><span class="muted">${st.t_confirm.toFixed(1)}s</span></div>
      <div class="row"><span>${d('bite')}bite ${st.bite_far} / ${st.bite_near} mm</span><span>${d('asym')}Δ ${st.asym}</span></div>
      <div class="row"><span>${d('angle')}${st.angle_deg}° off</span><span>${g.spacing ? d('spacing') + 'gap ' + st.spacing_next : ''}</span></div>
    </div>`;
  }).join('') || '<span class="muted small">no stitches detected yet</span>';
  $('stitchList').querySelectorAll('.st').forEach(el => el.onclick = () => {
    selected = +el.dataset.id;
    const st = S.stitches[selected];
    $('coach').innerHTML = coach(st, stitchType).map(t => `<p>${t}</p>`).join('');
    seek(Math.max(curT, st.t_confirm));
  });
}

function renderTimeline() {
  const T = S.summary.duration_s || 1;
  const bands = [];
  let cur = null;
  for (const f of S.frames) {
    if (!cur || cur.p !== f.phase) { if (cur) cur.t1 = f.t; cur = { p: f.phase, t0: f.t }; bands.push(cur); }
  }
  if (cur) cur.t1 = T;
  $('bands').innerHTML = bands.filter(b => b.p !== 'idle').map(b => `<div class="ph-${b.p}" style="left:${b.t0 / T * 100}%;width:${(b.t1 - b.t0) / T * 100}%"></div>`).join('');
  $('ticks').innerHTML = S.stitches.map(s => `<div style="left:${s.t_confirm / T * 100}%" title="stitch ${s.id + 1}"></div>`).join('');
}

const tl = $('timeline');
tl.addEventListener('pointerdown', e => {
  const move = ev => { const r = tl.getBoundingClientRect(); seek(Math.max(0, Math.min(1, (ev.clientX - r.left) / r.width)) * S.summary.duration_s); };
  move(e);
  window.addEventListener('pointermove', move);
  window.addEventListener('pointerup', () => window.removeEventListener('pointermove', move), { once: true });
});
$('play').onclick = () => togglePlay();
$('speed').onchange = e => { video.playbackRate = +e.target.value; };
document.addEventListener('keydown', e => { if (e.code === 'Space' && e.target === document.body) { e.preventDefault(); togglePlay(); } });
function togglePlay() {
  if (!S || live) return;
  playing = !playing;
  $('play').textContent = playing ? '❚❚' : '▶';
  if (playing) { if (curT >= S.summary.duration_s - 0.05) seek(0); video.play().catch(() => {}); } else video.pause();
  lastWall = performance.now();
}
function seek(t) {
  curT = t;
  if (video.src && !live && Math.abs(video.currentTime - t) > 0.05) video.currentTime = t;
  draw();
}

let topDown = false;
$('topBtn').onclick = e => { topDown = !topDown; e.target.classList.toggle('on', topDown); replica.setTopDown(topDown); };
$('handsBtn').onclick = e => { replica.showHands = !replica.showHands; e.target.classList.toggle('on', replica.showHands); };

// ---------------------------------------------------------------- live camera (inset only for now)
$('liveBtn').onclick = async () => {
  if (live) {
    video.srcObject?.getTracks().forEach(t => t.stop());
    video.srcObject = null; live = false; $('liveBtn').classList.remove('on'); $('insetLabel').textContent = 'recording';
    if (currentSrc) { video.src = currentSrc; video.load(); seek(curT); }
    return;
  }
  try {
    const stream = await navigator.mediaDevices.getUserMedia({ video: { width: 1920, height: 1080, facingMode: 'environment' } });
    playing = false; $('play').textContent = '▶';
    video.srcObject = stream; await video.play();
    live = true; $('liveBtn').classList.add('on'); $('insetLabel').textContent = 'live camera · tracking runs offline for now';
  } catch (err) { alertish('Camera not available: ' + err.message); }
};

// ---------------------------------------------------------------- video overlay
function mm2px(p) {
  const H = S.meta.H_mm2px, sc = S.meta.source_scale || 1;
  const x = H[0][0] * p[0] + H[0][1] * p[1] + H[0][2];
  const y = H[1][0] * p[0] + H[1][1] * p[1] + H[1][2];
  const w = H[2][0] * p[0] + H[2][1] * p[1] + H[2][2];
  return [x / w / sc, y / w / sc];
}
function drawOverlay(fr) {
  const r = overlay.getBoundingClientRect();
  overlay.width = r.width * devicePixelRatio; overlay.height = r.height * devicePixelRatio;
  octx.clearRect(0, 0, overlay.width, overlay.height);
  if (!$('ovl').checked || live || !S || !video.videoWidth) return;
  const vw = video.videoWidth, vh = video.videoHeight;
  const k = Math.min(overlay.width / vw, overlay.height / vh);
  const ox = (overlay.width - vw * k) / 2, oy = (overlay.height - vh * k) / 2;
  const P = p => { const q = mm2px(p); return [ox + q[0] * k, oy + q[1] * k]; };
  octx.lineWidth = 2 * devicePixelRatio;
  octx.strokeStyle = 'rgba(255,255,255,.8)'; octx.setLineDash([6, 5]);
  octx.beginPath(); [[0, 0], [S.meta.pad_mm[0], 0], S.meta.pad_mm, [0, S.meta.pad_mm[1]]].forEach((p, i) => { const q = P(p); i ? octx.lineTo(...q) : octx.moveTo(...q); }); octx.closePath(); octx.stroke();
  octx.setLineDash([]);
  for (const st of S.stitches) if (st.t_confirm <= fr.t) {
    const e = P(st.entry), x = P(st.exit);
    octx.strokeStyle = '#ff5470'; octx.beginPath(); octx.arc(...e, 4 * devicePixelRatio, 0, 7); octx.stroke();
    octx.strokeStyle = '#6fb6ff'; octx.beginPath(); octx.arc(...x, 4 * devicePixelRatio, 0, 7); octx.stroke();
  }
  for (const [name, col] of [['driver', '#c8102e'], ['forceps', '#2b3a8f']]) {
    const t = fr.tools[name]; if (!t || !t.vis) continue;
    const q = P(t.tip);
    octx.fillStyle = col; octx.beginPath(); octx.arc(...q, 5 * devicePixelRatio, 0, 7); octx.fill();
  }
}

// ---------------------------------------------------------------- main loop
let lastWall = performance.now();
function draw() {
  if (!S) return;
  const fr = frameAt(curT);
  const ctx = context(curT, fr);
  replica.update(fr, ctx);
  if (fr.phase !== lastPhase) {
    renderSteps(fr.phase);
    const b = $('phaseBadge'); b.textContent = fr.phase; b.classList.add('pop'); setTimeout(() => b.classList.remove('pop'), 200);
    lastPhase = fr.phase;
  }
  const T = S.summary.duration_s || 1;
  $('head').style.left = (curT / T * 100) + '%';
  $('time').textContent = `${fmt(curT)} / ${fmt(T)}`;
  document.querySelectorAll('.st').forEach(el => {
    const st = S.stitches[+el.dataset.id];
    el.classList.toggle('live', st.t_confirm <= curT);
    el.classList.toggle('sel', st.id === selected);
  });
  drawOverlay(fr);
}
const fmt = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

function loop() {
  requestAnimationFrame(loop);
  const now = performance.now();
  if (playing && S) {
    if (video.src && !video.paused && video.readyState >= 2) curT = video.currentTime;
    else curT += (now - lastWall) / 1000 * (+$('speed').value);
    if (curT >= S.summary.duration_s) { curT = S.summary.duration_s; playing = false; $('play').textContent = '▶'; video.pause(); }
    draw();
  } else if (S) drawOverlay(frameAt(curT));
  lastWall = now;
}
loop();
renderCatalog();

// ---------------------------------------------------------------- boot
const q = new URLSearchParams(location.search);
const stateUrl = q.get('state') || '../samples/steps_demo.state.json';
loadFromUrl(stateUrl, q.get('video')).catch(err => { $('dropnote').classList.add('show'); alertish(`Could not load ${stateUrl} (${err.message}). Open a session instead.`); });
window.__ss = { get state() { return S; }, seek, replica };
