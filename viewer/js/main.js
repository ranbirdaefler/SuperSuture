// SuperSuture viewer: wires the state (demo / replay / live) to the 3D replica, inset, panel and timeline.
import { ReplicaScene } from './scene.js';
import { makeDemoState, drawDemoFeed, PHASES } from './demo.js';
import { computeMetrics } from './metrics.js';
import { applyH, orderCorners } from './geom.js';
import { LiveSource } from './live.js';

const $ = s => document.querySelector(s);
const esc = s => String(s).replace(/[&<>"']/g, c => ({ '&': '&amp;', '<': '&lt;', '>': '&gt;', '"': '&quot;', "'": '&#39;' }[c]));
const fmt = (v, d = 1) => (v == null || Number.isNaN(v) ? '–' : v.toFixed(d));
const mmss = t => `${Math.floor(t / 60)}:${String(Math.floor(t % 60)).padStart(2, '0')}`;

const els = {
  stage: $('#stage'), gl: $('#gl'), labels: $('#labels'), inset: $('#inset'), video: $('#vid'),
  feed: $('#feed'), overlay: $('#overlay'), phase: $('#phase'), steps: $('#steps'), toast: $('#toast'),
  play: $('#play'), time: $('#time'), track: $('#track'), speed: $('#speed'),
  summary: $('#summary'), list: $('#stitches'), source: $('#source'), status: $('#status'),
  insetLabel: $('#insetLabel'), corners: $('#cornersBtn'), dialog: $('#dialog'),
};

const scene = new ReplicaScene(els.gl, els.labels);
const live = new LiveSource(els.video);
const app = { mode: 'demo', state: null, metrics: null, t: 0, prevT: 0, playing: true, speed: 1,
  duration: 1, video: null, cornerPick: null, frame: null };

// ---------- loading ----------
function loadState(state, mode) {
  if (!state?.pad || !Array.isArray(state.frames)) throw new Error('Not a SuperSuture state file');
  app.state = state;
  app.mode = mode;
  state.wounds = state.wounds || [];
  state.stitches = (state.stitches || []).slice().sort((a, b) => a.t_first - b.t_first);
  scene.setPad(state.pad, state.wounds);
  scene.setStitches(state.stitches);
  app.metrics = computeMetrics(state.wounds, state.stitches);
  app.duration = Math.max(state.source?.duration || 0, state.frames.at(-1)?.t || 0, 1);
  app.t = app.prevT = state.source?.t0 || 0;
  scene.select(null);
  els.inset.style.aspectRatio = `${state.source?.width || 16} / ${state.source?.height || 9}`;
  renderPanel();
  drawTrack();
  setTabs();
}

function setTabs() {
  document.querySelectorAll('[data-mode]').forEach(b => b.setAttribute('aria-pressed', String(b.dataset.mode === app.mode)));
  document.body.dataset.mode = app.mode;
  const s = app.state?.source;
  els.source.textContent = app.mode === 'live' ? 'Live camera'
    : app.mode === 'demo' ? 'Demo session (synthetic data)'
      : `${s?.video || 'state file'}${app.video ? '' : ' · no video loaded'}`;
  els.insetLabel.textContent = app.mode === 'demo' ? 'Demo feed · synthetic' : app.mode === 'live' ? 'Camera · live' : 'Camera · recorded';
  els.feed.hidden = app.mode !== 'demo';
  els.video.hidden = app.mode === 'demo';
}

function status(msg, warn = false) {
  els.status.textContent = msg;
  els.status.classList.toggle('warn', warn);
}

async function loadVideoFile(file) {
  const url = URL.createObjectURL(file);
  setVideo(url, file.name);
}
function setVideo(url, name) {
  live.stop();
  els.video.srcObject = null;
  els.video.src = url;
  els.video.muted = true;
  els.video.playsInline = true;
  app.video = { url, name };
  els.video.onloadedmetadata = () => {
    els.inset.style.aspectRatio = `${els.video.videoWidth} / ${els.video.videoHeight}`;
    const want = app.state?.source?.video;
    if (app.mode === 'replay' && want && name && !name.endsWith(want) && !want.endsWith(name))
      status(`Video "${name}" doesn't match the state file (made from "${want}")`, true);
    els.video.currentTime = app.t;
    if (app.playing) els.video.play().catch(() => {});
  };
  if (app.mode === 'demo') { app.mode = 'replay'; }
  setTabs();
}

async function loadStateFile(file) {
  try {
    const st = JSON.parse(await file.text());
    loadState(st, 'replay');
    status(`Loaded ${file.name}: ${st.stitches.length} stitches, ${st.frames.length} frames`);
  } catch (e) { status(`Could not read ${file.name}: ${e.message}`, true); }
}

$('#fileVideo').addEventListener('change', e => e.target.files[0] && loadVideoFile(e.target.files[0]));
$('#fileState').addEventListener('change', e => e.target.files[0] && loadStateFile(e.target.files[0]));
window.addEventListener('dragover', e => e.preventDefault());
window.addEventListener('drop', e => {
  e.preventDefault();
  for (const f of e.dataTransfer.files) {
    if (f.name.endsWith('.json')) loadStateFile(f);
    else if (f.type.startsWith('video/') || /\.(mp4|mov|webm|m4v)$/i.test(f.name)) loadVideoFile(f);
  }
});

document.querySelectorAll('[data-mode]').forEach(b => b.addEventListener('click', async () => {
  const m = b.dataset.mode;
  if (m === 'demo') { live.stop(); app.video = null; els.video.removeAttribute('src'); loadState(makeDemoState(), 'demo'); app.playing = true; status('Demo session loaded'); }
  if (m === 'replay') { app.mode = 'replay'; setTabs(); $('#fileState').click(); }
  if (m === 'live') startLive();
}));

async function startLive() {
  try {
    if (!navigator.mediaDevices?.getUserMedia) throw new Error('no camera API');
    app.video = null;
    els.video.removeAttribute('src');
    const sel = $('#camSel');
    await live.start(sel.value || undefined);
    const cams = await live.cameras();
    sel.innerHTML = cams.map((c, i) => `<option value="${esc(c.deviceId)}">${esc(c.label || 'Camera ' + (i + 1))}</option>`).join('');
    const active = live.stream?.getVideoTracks()[0]?.getSettings()?.deviceId;
    if (active) sel.value = active;
    loadState({ version: 1, pad: { ...live.pad }, wounds: [], stitches: [], frames: [{ t: 0 }],
      source: { width: els.video.videoWidth, height: els.video.videoHeight, duration: 1 } }, 'live');
    els.inset.style.aspectRatio = `${els.video.videoWidth} / ${els.video.videoHeight}`;
    status('Camera on. Click "Set pad corners" and tap the 4 corners of your pad for an accurate replica.');
    live.initHands(msg => status(msg));
  } catch (e) {
    status('Camera is blocked here. In the claude.ai preview the camera is off by design; run the viewer from your computer (see README) for live mode.', true);
  }
}
$('#camSel').addEventListener('change', () => app.mode === 'live' && startLive());

// ---------- panel ----------
function renderPanel() {
  const m = app.metrics, s = m.summary;
  const unit = app.state.pad.mm_assumed ? 'mm*' : 'mm';
  const cell = (label, value, hint = '') => `<div class="stat"><span>${label}</span><b>${value}</b>${hint ? `<i>${hint}</i>` : ''}</div>`;
  els.summary.innerHTML = s ? [
    cell('Stitches', s.count),
    cell('Avg bite', `${fmt(s.meanBite)} ${unit}`),
    cell('Avg spacing', `${fmt(s.meanSpacing)} ${unit}`),
    cell('Spacing ÷ bite', fmt(s.spacingToBite, 2), 'aim ≈ 1'),
    cell('Evenness', s.spacingCV == null ? '–' : `${Math.round((1 - s.spacingCV) * 100)}%`, 'spacing consistency'),
    cell('Bite symmetry', `±${fmt(s.meanAsym)} ${unit}`, 'A vs B side'),
    cell('Angle off 90°', `${fmt(s.meanAngleDev, 0)}°`),
    cell('Time / stitch', s.secPerStitch == null ? '–' : `${fmt(s.secPerStitch, 0)} s`),
  ].join('') : `<p class="empty">${app.mode === 'live' ? 'Live mode tracks hands only for now. Stitches are measured from recorded clips.' : 'No stitches detected yet.'}</p>`;
  els.list.innerHTML = m.per.map(p => `
    <button class="st" data-id="${p.id}" aria-pressed="false">
      <span class="num">${p.id}</span>
      <span class="body"><b>Bite ${fmt(p.bites[0])} / ${fmt(p.bites[1])} ${unit}</b>
      <small>${fmt(p.angle, 0)}° to wound · spacing ${fmt(p.spacing)} · ${p.t != null ? mmss(p.t) : ''}</small>
      ${p.flags.length ? `<span class="flags">${p.flags.map(f => `<em>${esc(f)}</em>`).join('')}</span>` : '<span class="flags ok">looks clean</span>'}</span>
    </button>`).join('');
  els.list.querySelectorAll('.st').forEach(b => b.addEventListener('click', () => {
    const id = +b.dataset.id;
    const p = app.metrics.per.find(x => x.id === id);
    const on = scene.selected !== id;
    scene.select(on ? id : null, on ? p : null);
    els.list.querySelectorAll('.st').forEach(x => x.setAttribute('aria-pressed', String(on && +x.dataset.id === id)));
    if (on && p.t != null) seek(Math.min(app.duration, p.t + 0.8));
  }));
  $('#scaleNote').hidden = !app.state.pad.mm_assumed;
}

// ---------- timeline ----------
// CSS light-dark() colours only resolve on real properties, so probe them through an element
const probe = document.createElement('i'); probe.hidden = true; document.body.appendChild(probe);
const cssColor = v => { probe.style.color = `var(${v})`; return getComputedStyle(probe).color; };
function drawTrack() {
  const c = els.track, r = c.getBoundingClientRect(), dpr = Math.min(2, devicePixelRatio || 1);
  c.width = Math.max(10, r.width * dpr); c.height = Math.max(10, r.height * dpr);
  const g = c.getContext('2d'); g.scale(dpr, dpr);
  const W = r.width, H = r.height;
  const cs = { getPropertyValue: v => ({ trim: () => cssColor(v) }) };
  const x = t => 8 + (W - 16) * (t / app.duration);
  g.clearRect(0, 0, W, H);
  g.fillStyle = cs.getPropertyValue('--track').trim();
  g.beginPath(); g.roundRect(8, H / 2 - 5, W - 16, 10, 5); g.fill();
  if (app.state && app.mode !== 'live') {
    g.fillStyle = cs.getPropertyValue('--red-soft').trim();
    let start = null;
    for (const f of app.state.frames) {
      if (!f.quiet && start == null) start = f.t;
      if (f.quiet && start != null) { g.fillRect(x(start), H / 2 - 5, Math.max(1, x(f.t) - x(start)), 10); start = null; }
    }
    if (start != null) g.fillRect(x(start), H / 2 - 5, x(app.duration) - x(start), 10);
    g.font = '700 10px "M PLUS Rounded 1c", system-ui';
    g.textAlign = 'center';
    for (const st of app.state.stitches) {
      const px = x(st.t_first);
      g.fillStyle = cs.getPropertyValue('--red').trim();
      g.beginPath(); g.moveTo(px, H / 2 - 9); g.lineTo(px + 5, H / 2 - 15); g.lineTo(px - 5, H / 2 - 15); g.fill();
      g.fillText(String(st.id), px, H / 2 - 18);
    }
  }
  const px = x(app.t);
  g.fillStyle = cs.getPropertyValue('--ink').trim();
  g.fillRect(px - 1, H / 2 - 12, 2, 24);
  g.fillStyle = cs.getPropertyValue('--red').trim();
  g.beginPath(); g.arc(px, H / 2, 7, 0, 7); g.fill();
  g.strokeStyle = '#fff'; g.lineWidth = 2; g.stroke();
}

function seek(t) {
  app.t = Math.max(0, Math.min(app.duration, t));
  app.prevT = app.t;
  if (app.video && app.mode === 'replay' && els.video.readyState >= 1) els.video.currentTime = app.t;
}
let scrubbing = false;
const scrubAt = e => { const r = els.track.getBoundingClientRect(); seek(((e.clientX - r.left - 8) / (r.width - 16)) * app.duration); };
els.track.addEventListener('pointerdown', e => { scrubbing = true; els.track.setPointerCapture(e.pointerId); scrubAt(e); });
els.track.addEventListener('pointermove', e => scrubbing && scrubAt(e));
els.track.addEventListener('pointerup', () => { scrubbing = false; });
els.play.addEventListener('click', () => setPlaying(!app.playing));
function setPlaying(on) {
  app.playing = on;
  els.play.setAttribute('aria-label', on ? 'Pause' : 'Play');
  els.play.classList.toggle('paused', !on);
  if (app.video && app.mode === 'replay') on ? els.video.play().catch(() => {}) : els.video.pause();
}
els.speed.addEventListener('change', () => { app.speed = +els.speed.value; els.video.playbackRate = app.speed; });
window.addEventListener('keydown', e => {
  if (e.target.closest('input,select,textarea')) return;
  if (e.code === 'Space') { e.preventDefault(); setPlaying(!app.playing); }
  if (e.code === 'ArrowRight') seek(app.t + 2);
  if (e.code === 'ArrowLeft') seek(app.t - 2);
});

// ---------- toggles ----------
document.querySelectorAll('[data-opt]').forEach(cb => cb.addEventListener('change', () => { scene.opts[cb.dataset.opt] = cb.checked; }));
$('#viewReset').addEventListener('click', () => scene.resetView());
$('#viewTop').addEventListener('click', () => scene.topView());
$('#overlayToggle').addEventListener('change', e => { els.overlay.hidden = !e.target.checked; });

// ---------- frame interpolation ----------
const lerp2 = (a, b, u) => [a[0] + (b[0] - a[0]) * u, a[1] + (b[1] - a[1]) * u];
function frameAt(frames, t) {
  if (!frames?.length) return null;
  if (t <= frames[0].t) return frames[0];
  let lo = 0, hi = frames.length - 1;
  if (t >= frames[hi].t) return frames[hi];
  while (hi - lo > 1) { const m = (lo + hi) >> 1; if (frames[m].t <= t) lo = m; else hi = m; }
  const a = frames[lo], b = frames[hi];
  if (b.t - a.t > 0.6) return a;
  const u = (t - a.t) / (b.t - a.t || 1);
  const tools = (a.tools || []).map(ta => {
    const tb = (b.tools || []).find(x => x.id === ta.id);
    return tb ? { id: ta.id, tip: lerp2(ta.tip, tb.tip, u), base: ta.base && tb.base ? lerp2(ta.base, tb.base, u) : ta.base } : ta;
  });
  const hands = (a.hands || []).map(ha => {
    const hb = (b.hands || []).find(x => x.side === ha.side);
    return hb ? { ...ha, pts: ha.pts.map((p, j) => p.map((v, k) => v + ((hb.pts[j]?.[k] ?? v) - v) * u)) } : ha;
  }).sort((x, y) => (x.side > y.side ? 1 : -1));
  return { ...a, tools, hands };
}

// ---------- inset (camera + overlay) ----------
function insetGeom() {
  const r = els.inset.getBoundingClientRect();
  const vw = app.mode === 'demo' ? 1280 : (els.video.videoWidth || app.state?.source?.width || 1280);
  const vh = app.mode === 'demo' ? 720 : (els.video.videoHeight || app.state?.source?.height || 720);
  const k = Math.min(r.width / vw, r.height / vh);
  return { r, vw, vh, k, ox: (r.width - vw * k) / 2, oy: (r.height - vh * k) / 2 };
}
function drawInset(frame) {
  const g0 = insetGeom(), dpr = Math.min(2, devicePixelRatio || 1);
  for (const c of [els.overlay, els.feed]) {
    const w = Math.round(g0.r.width * dpr), h = Math.round(g0.r.height * dpr);
    if (c.width !== w || c.height !== h) { c.width = w; c.height = h; }
  }
  if (app.mode === 'demo') {
    const f = els.feed.getContext('2d');
    f.setTransform(dpr, 0, 0, dpr, 0, 0);
    f.save(); f.translate(g0.ox, g0.oy);
    drawDemoFeed(f, app.state, frame, app.t, g0.vw * g0.k, g0.vh * g0.k);
    f.restore();
  }
  const g = els.overlay.getContext('2d');
  g.setTransform(dpr, 0, 0, dpr, 0, 0);
  g.clearRect(0, 0, g0.r.width, g0.r.height);
  if (els.overlay.hidden && !app.cornerPick) return;
  const toC = ([x, y]) => [g0.ox + x * g0.k, g0.oy + y * g0.k];
  const Hm = app.mode === 'live' ? live.Hinv : app.state?.pad?.H_mm_to_px;
  const P = (x, y) => toC(applyH(Hm, x, y));
  if (Hm && !app.cornerPick) {
    const pad = app.state.pad;
    g.setLineDash([6, 5]); g.strokeStyle = '#d62839'; g.lineWidth = 2;
    g.beginPath(); [[0, 0], [pad.width_mm, 0], [pad.width_mm, pad.height_mm], [0, pad.height_mm]].forEach((p, i) => { const [x, y] = P(...p); i ? g.lineTo(x, y) : g.moveTo(x, y); });
    g.closePath(); g.stroke(); g.setLineDash([]);
    for (const w of app.state.wounds) {
      g.beginPath(); w.polyline.forEach((p, i) => { const [x, y] = P(...p); i ? g.lineTo(x, y) : g.moveTo(x, y); });
      g.strokeStyle = 'rgba(255,248,240,0.9)'; g.lineWidth = 2; g.stroke();
    }
    for (const st of app.state.stitches) {
      if (app.t < st.t_first) continue;
      const a = P(...st.a), b = P(...st.b);
      g.strokeStyle = '#d62839'; g.lineWidth = 2; g.beginPath(); g.moveTo(...a); g.lineTo(...b); g.stroke();
      for (const q of [a, b]) { g.fillStyle = '#fff'; g.beginPath(); g.arc(q[0], q[1], 3.5, 0, 7); g.fill(); g.strokeStyle = '#d62839'; g.stroke(); }
    }
    for (const tl of frame?.tools || []) {
      const [x, y] = P(...tl.tip);
      g.strokeStyle = '#d62839'; g.lineWidth = 2;
      g.beginPath(); g.arc(x, y, 7, 0, 7); g.moveTo(x - 11, y); g.lineTo(x + 11, y); g.moveTo(x, y - 11); g.lineTo(x, y + 11); g.stroke();
    }
    for (const h of frame?.hands || []) {
      g.fillStyle = 'rgba(255,250,244,0.95)';
      for (const p of h.pts) { const [x, y] = P(p[0], p[1]); g.beginPath(); g.arc(x, y, 2.4, 0, 7); g.fill(); }
    }
  }
  if (app.cornerPick) {
    g.fillStyle = 'rgba(43,30,33,0.35)'; g.fillRect(0, 0, g0.r.width, g0.r.height);
    g.fillStyle = '#fff'; g.font = '700 13px "M PLUS Rounded 1c", system-ui'; g.textAlign = 'center';
    g.fillText(`Tap pad corner ${app.cornerPick.length + 1} of 4`, g0.r.width / 2, 22);
    app.cornerPick.forEach(p => { const [x, y] = toC(p); g.fillStyle = '#d62839'; g.beginPath(); g.arc(x, y, 6, 0, 7); g.fill(); });
  }
}
els.corners.addEventListener('click', () => { app.cornerPick = []; els.overlay.hidden = false; $('#overlayToggle').checked = true; });
els.overlay.addEventListener('pointerdown', e => {
  if (!app.cornerPick) return;
  const g0 = insetGeom();
  const x = (e.clientX - g0.r.left - g0.ox) / g0.k, y = (e.clientY - g0.r.top - g0.oy) / g0.k;
  app.cornerPick.push([Math.round(x), Math.round(y)]);
  if (app.cornerPick.length === 4) {
    const c = orderCorners(app.cornerPick);
    app.cornerPick = null;
    if (app.mode === 'live') { live.setCorners(c); status('Pad corners set. The replica now matches your camera.'); }
    else showCornersCommand(c);
  }
});
function showCornersCommand(c) {
  const arg = c.map(p => p.join(',')).join(';');
  const vid = app.state?.source?.video || 'your_clip.mp4';
  const cmd = `python pipeline/extract_state.py --video "data/${vid}" --out "outputs/${vid.replace(/\.[^.]+$/, '')}.state.json" --pad-corners "${arg}" --debug-dir outputs/debug`;
  $('#cmd').value = cmd;
  els.dialog.hidden = false;
}
$('#copyCmd').addEventListener('click', async () => {
  const inp = $('#cmd'); inp.select();
  try { await navigator.clipboard.writeText(inp.value); $('#copyCmd').textContent = 'Copied'; }
  catch { $('#copyCmd').textContent = 'Selected, press Ctrl+C'; }
  setTimeout(() => { $('#copyCmd').textContent = 'Copy'; }, 1800);
});
$('#closeDialog').addEventListener('click', () => { els.dialog.hidden = true; });

// ---------- toast + phase ----------
let toastTimer = null;
function toast(html) {
  els.toast.innerHTML = html;
  els.toast.classList.remove('show'); void els.toast.offsetWidth; els.toast.classList.add('show');
  clearTimeout(toastTimer);
  toastTimer = setTimeout(() => els.toast.classList.remove('show'), 2600);
}
els.steps.innerHTML = PHASES.map((p, i) => `<i title="${esc(p[1])}" data-i="${i}"></i>`).join('');
let lastPhase = '';
// tutorial phases written by the pipeline's step machine -> label + step dot
const PIPE_PHASE = { approach: ['Load the needle and aim', 0], bite: ['Bite: drive across the wound', 1],
  pull: ['Pull the thread through', 4], tie: ['Instrument tie', 5], done: ['Stitch done: measuring…', 7] };
function showPhase(frame) {
  if (frame && PIPE_PHASE[frame.phase] && frame.step == null) {
    frame = { ...frame, phase: PIPE_PHASE[frame.phase][0], step: PIPE_PHASE[frame.phase][1] };
  } else if (frame?.phase === 'idle') frame = { ...frame, phase: null };
  let text = frame?.phase;
  if (!text) text = app.mode === 'live' ? 'Live' : frame?.quiet ? 'Hands clear: measuring stitches' : 'Suturing…';
  if (text !== lastPhase) { els.phase.textContent = text; lastPhase = text; }
  const step = frame?.step;
  els.steps.hidden = step == null;
  if (step != null) els.steps.querySelectorAll('i').forEach((d, i) => d.classList.toggle('on', i <= step));
}

// ---------- loop ----------
let last = performance.now();
function loop(now) {
  const dt = Math.min(0.1, (now - last) / 1000);
  last = now;
  let frame;
  if (app.mode === 'live') {
    frame = live.step(now);
    app.t = 0;
  } else if (app.state) {
    if (app.video && app.mode === 'replay' && els.video.readyState >= 2 && !scrubbing) app.t = els.video.currentTime;
    else if (app.playing && !scrubbing) {
      app.t += dt * app.speed;
      if (app.t > app.duration) { app.t = app.mode === 'demo' ? 0 : app.duration; app.prevT = app.t; if (app.mode !== 'demo') setPlaying(false); }
    }
    frame = frameAt(app.state.frames, app.t);
  }
  const events = scene.update(app.t, app.prevT, frame, dt);
  for (const st of events) {
    const p = app.metrics.per.find(x => x.id === st.id);
    toast(`<b>Stitch ${st.id} placed!</b>${p?.flags?.length ? `<span>${esc(p.flags.join(' · '))}</span>` : '<span>Nice and even</span>'}`);
  }
  app.prevT = app.t;
  showPhase(frame);
  drawInset(frame);
  drawTrack();
  els.time.textContent = app.mode === 'live' ? 'live' : `${mmss(app.t)} / ${mmss(app.duration)}`;
  scene.render();
  requestAnimationFrame(loop);
}

new ResizeObserver(() => { scene.resize(); drawTrack(); }).observe(els.gl);

// ---------- boot ----------
(async () => {
  const q = new URLSearchParams(location.search);
  if (q.get('state')) {
    try {
      const st = await (await fetch(q.get('state'))).json();
      loadState(st, 'replay');
      if (q.get('video')) setVideo(q.get('video'), q.get('video').split('/').pop());
      status(`Loaded ${q.get('state')}`);
    } catch (e) { loadState(makeDemoState(), 'demo'); status(`Could not load ${q.get('state')}: ${e.message}`, true); }
  } else {
    loadState(makeDemoState(), 'demo');
    status('Demo session. Load your own clip + state file under Replay.');
  }
  setPlaying(true);
  if (q.get('t')) seek(+q.get('t'));
  if (q.get('paused')) setPlaying(false);
  requestAnimationFrame(loop);
  window.__ss = { app, scene, seek, setPlaying };
})();
