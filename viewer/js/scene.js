// SuperSuture 3D replica: toon-shaded, outlined, driven only by the state (pad mm coordinates).
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';
import { OutlineEffect } from 'three/addons/effects/OutlineEffect.js';
import { RoundedBoxGeometry } from 'three/addons/geometries/RoundedBoxGeometry.js';
import { CSS2DRenderer, CSS2DObject } from 'three/addons/renderers/CSS2DRenderer.js';

const INK = 0x2b1e21;
const PAL = {
  epidermis: 0xf3bea8, dermis: 0xe98f95, fat: 0xf6e0a8,
  steel: 0xdfe6ec, red: 0xd62839, redDeep: 0x9e1b2e,
  glove: 0xfffbf4, thread: 0x26304d, needle: 0xc9d1d9,
};
const LAYERS = [ // bottom -> top, thickness mm
  { t: 6, c: PAL.fat }, { t: 5, c: PAL.dermis }, { t: 2.5, c: PAL.epidermis },
];
export const PAD_TOP = LAYERS.reduce((a, l) => a + l.t, 0);
const HAND_BONES = [[0,1],[1,2],[2,3],[3,4],[0,5],[5,6],[6,7],[7,8],[5,9],[9,10],[10,11],[11,12],
  [9,13],[13,14],[14,15],[15,16],[13,17],[0,17],[17,18],[18,19],[19,20]];

function toonGradient() {
  const tex = new THREE.DataTexture(new Uint8Array([95, 175, 255]), 3, 1, THREE.RedFormat);
  tex.minFilter = tex.magFilter = THREE.NearestFilter;
  tex.needsUpdate = true;
  return tex;
}
const GRAD = toonGradient();
const toon = (color, extra = {}) => new THREE.MeshToonMaterial({ color, gradientMap: GRAD, ...extra });
const noOutline = (m) => { m.userData.outlineParameters = { visible: false }; return m; };
const thinOutline = (m, t = 0.0022) => { m.userData.outlineParameters = { thickness: t, color: [0.17, 0.12, 0.13] }; return m; };

export class ReplicaScene {
  constructor(container, labelLayer) {
    this.container = container;
    this.renderer = new THREE.WebGLRenderer({ antialias: true, alpha: true, preserveDrawingBuffer: true });
    this.renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
    this.renderer.outputColorSpace = THREE.SRGBColorSpace;
    container.appendChild(this.renderer.domElement);
    this.effect = new OutlineEffect(this.renderer, { defaultThickness: 0.0038, defaultColor: [0.17, 0.12, 0.13] });
    this.labels = new CSS2DRenderer({ element: labelLayer });

    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(32, 1, 1, 6000);
    this.camera.position.set(0, 300, 250);
    this.controls = new OrbitControls(this.camera, this.renderer.domElement);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    this.controls.minDistance = 80;
    this.controls.maxDistance = 900;
    this.controls.addEventListener('start', () => { this.userMoved = true; });

    this.scene.add(new THREE.HemisphereLight(0xfff7ef, 0xe6c6bb, 1.15));
    const key = new THREE.DirectionalLight(0xffffff, 2.2);
    key.position.set(140, 320, 180);
    this.scene.add(key);
    const rim = new THREE.DirectionalLight(0xffd6da, 1.1);
    rim.position.set(-180, 140, -220);
    this.scene.add(rim);

    this.root = new THREE.Group();
    this.scene.add(this.root);
    this._buildFloor();
    this.stitchViews = new Map();
    this.hands = [new HandView(this.root), new HandView(this.root)];
    this.tools = { R: new ToolView(this.root, 'driver'), L: new ToolView(this.root, 'forceps') };
    this.needleView = new NeedleView(this.root);
    this.sparkles = new Sparkles(this.root);
    this.selected = null;
    this.opts = { hands: true, tools: true, points: true, trails: true, labels: true };
    this.pad = null;
    this.resize();
  }

  _buildFloor() {
    const c = document.createElement('canvas');
    c.width = c.height = 1024;
    const g = c.getContext('2d');
    const grd = g.createRadialGradient(512, 512, 40, 512, 512, 512);
    grd.addColorStop(0, 'rgba(255,253,249,1)');
    grd.addColorStop(0.7, 'rgba(250,243,234,0.85)');
    grd.addColorStop(1, 'rgba(250,243,234,0)');
    g.fillStyle = grd;
    g.fillRect(0, 0, 1024, 1024);
    // manga screentone: faint dot grid fading out
    for (let y = 0; y < 1024; y += 14) for (let x = (y / 14) % 2 ? 7 : 0; x < 1024; x += 14) {
      const r = Math.hypot(x - 512, y - 512) / 512;
      if (r > 0.95 || r < 0.42) continue;
      g.fillStyle = `rgba(214,40,57,${0.10 * (1 - Math.abs(r - 0.7) / 0.3)})`;
      g.beginPath(); g.arc(x, y, 1.6, 0, Math.PI * 2); g.fill();
    }
    g.strokeStyle = 'rgba(214,40,57,0.18)'; g.lineWidth = 3;
    g.beginPath(); g.arc(512, 512, 380, 0, Math.PI * 2); g.stroke();
    const tex = new THREE.CanvasTexture(c);
    tex.colorSpace = THREE.SRGBColorSpace;
    const floor = new THREE.Mesh(new THREE.PlaneGeometry(900, 900),
      noOutline(new THREE.MeshBasicMaterial({ map: tex, transparent: true, depthWrite: false })));
    floor.rotation.x = -Math.PI / 2;
    floor.position.y = -0.2;
    this.scene.add(floor);
    this.floor = floor;
  }

  setPad(pad, wounds) {
    if (this.padGroup) this.root.remove(this.padGroup);
    for (const v of this.stitchViews.values()) v.dispose();
    this.stitchViews.clear();
    this.pad = pad;
    this.wounds = wounds;
    const W = pad.width_mm, H = pad.height_mm;
    const g = new THREE.Group();
    // soft contact shadow
    const sc = document.createElement('canvas'); sc.width = sc.height = 256;
    const sg = sc.getContext('2d');
    const sr = sg.createRadialGradient(128, 128, 10, 128, 128, 128);
    sr.addColorStop(0, 'rgba(90,40,45,0.32)'); sr.addColorStop(1, 'rgba(90,40,45,0)');
    sg.fillStyle = sr; sg.fillRect(0, 0, 256, 256);
    const shadow = new THREE.Mesh(new THREE.PlaneGeometry(W * 1.35, H * 1.5),
      noOutline(new THREE.MeshBasicMaterial({ map: new THREE.CanvasTexture(sc), transparent: true, depthWrite: false })));
    shadow.rotation.x = -Math.PI / 2; shadow.position.set(6, 0.05, 8);
    g.add(shadow);
    let y = 0;
    for (const l of LAYERS) {
      const m = new THREE.Mesh(new RoundedBoxGeometry(W, l.t, H, 3, Math.min(2.2, l.t / 2 - 0.05)), toon(l.c));
      m.position.y = y + l.t / 2;
      y += l.t;
      g.add(m);
    }
    this.decalCanvas = document.createElement('canvas');
    this.decalPpm = Math.min(8, 2048 / Math.max(W, H));
    this.decalCanvas.width = Math.round(W * this.decalPpm);
    this.decalCanvas.height = Math.round(H * this.decalPpm);
    this.decalTex = new THREE.CanvasTexture(this.decalCanvas);
    this.decalTex.colorSpace = THREE.SRGBColorSpace;
    this.decalTex.anisotropy = 4;
    const decal = new THREE.Mesh(new THREE.PlaneGeometry(W, H), noOutline(new THREE.MeshBasicMaterial({
      map: this.decalTex, transparent: true, depthWrite: false, polygonOffset: true, polygonOffsetFactor: -2 })));
    decal.rotation.x = -Math.PI / 2;
    decal.position.y = PAD_TOP + 0.02;
    g.add(decal);
    g.position.set(0, 0, 0);
    this.padGroup = g;
    this.root.add(g);
    this._paintDecal();
    this.resetView();
    this.controls.update();
  }

  w(x, y, h = PAD_TOP) { return new THREE.Vector3(x - this.pad.width_mm / 2, h, y - this.pad.height_mm / 2); }

  _paintDecal() {
    const g = this.decalCanvas.getContext('2d');
    const k = this.decalPpm;
    g.clearRect(0, 0, this.decalCanvas.width, this.decalCanvas.height);
    // anime-style soft highlight band across the pad top
    const hl = g.createLinearGradient(0, 0, this.decalCanvas.width, this.decalCanvas.height);
    hl.addColorStop(0, 'rgba(255,255,255,0.20)'); hl.addColorStop(0.35, 'rgba(255,255,255,0)');
    g.fillStyle = hl; g.fillRect(0, 0, this.decalCanvas.width, this.decalCanvas.height);
    for (const w of this.wounds || []) {
      const pts = w.polyline;
      const path = () => { g.beginPath(); pts.forEach(([x, y], i) => (i ? g.lineTo(x * k, y * k) : g.moveTo(x * k, y * k))); };
      g.lineCap = 'round'; g.lineJoin = 'round';
      path(); g.strokeStyle = '#f2a1aa'; g.lineWidth = 3.0 * k; g.stroke();
      path(); g.strokeStyle = '#b52238'; g.lineWidth = 1.7 * k; g.stroke();
      path(); g.strokeStyle = '#5a0f1d'; g.lineWidth = 0.6 * k; g.stroke();
      // small highlight on the upper lip
      g.save(); g.translate(0, -1.0 * k); path(); g.strokeStyle = 'rgba(255,255,255,0.55)'; g.lineWidth = 0.35 * k; g.stroke(); g.restore();
    }
    if (this.selected && this.selectedMetrics) {
      const m = this.selectedMetrics;
      g.setLineDash([0.8 * k, 0.6 * k]);
      g.strokeStyle = 'rgba(214,40,57,0.9)'; g.lineWidth = 0.35 * k;
      for (const [p, q] of m.biteLines) { g.beginPath(); g.moveTo(p[0] * k, p[1] * k); g.lineTo(q[0] * k, q[1] * k); g.stroke(); }
      g.setLineDash([]);
    }
    this.decalTex.needsUpdate = true;
  }

  setStitches(stitches) {
    const seen = new Set();
    for (const st of stitches) {
      seen.add(st.id);
      let v = this.stitchViews.get(st.id);
      if (!v) { v = new StitchView(this, st); this.stitchViews.set(st.id, v); }
      else v.update(st);
    }
    for (const [id, v] of this.stitchViews) if (!seen.has(id)) { v.dispose(); this.stitchViews.delete(id); }
  }

  select(id, metrics) {
    this.selected = id;
    this.selectedMetrics = metrics || null;
    for (const [sid, v] of this.stitchViews) v.setSelected(sid === id, metrics);
    this._paintDecal();
  }

  // t: current time, prevT: previous time (for event triggers), frame: interpolated frame
  update(t, prevT, frame, dt) {
    if (!this.pad) return [];
    const events = [];
    for (const v of this.stitchViews.values()) {
      const tf = v.st.t_first ?? 0;
      if (prevT < tf && t >= tf && t - prevT < 0.75) { events.push(v.st); this.sparkles.burst(v.knotPos); }
      v.setProgress(t < tf ? 0 : Math.min(1, (t - tf) / 0.55), t - tf);
      v.markers.visible = this.opts.points && t >= tf;
      v.badge.visible = this.opts.labels && t >= tf;
    }
    const hands = frame?.hands || [];
    this.hands.forEach((h, i) => h.update(this.opts.hands ? hands[i] : null, this, dt));
    const tools = frame?.tools || [];
    for (const id of ['R', 'L']) this.tools[id].update(this.opts.tools ? tools.find(x => x.id === id) : null, this, t, dt);
    for (const id of ['R', 'L']) this.tools[id].trail.visible = this.opts.trails && this.opts.tools;
    // a tracked needle (seen, or carried along in the driver's grip) replaces the driver's decorative one
    const nd = this.opts.tools ? frame?.needle : null;
    this.needleView.update(nd, this);
    if (this.tools.R.needleMesh) this.tools.R.needleMesh.visible = !(nd && nd.pts.filter(Boolean).length >= 2);
    this.sparkles.update(dt);
    return events;
  }

  render() {
    this.controls.update();
    this.effect.render(this.scene, this.camera);
    this.labels.render(this.scene, this.camera);
  }

  resize() {
    const r = this.container.getBoundingClientRect();
    const w = Math.max(10, r.width), h = Math.max(10, r.height);
    this.renderer.setSize(w, h);
    this.labels.setSize(w, h);
    this.camera.aspect = w / h;
    this.camera.updateProjectionMatrix();
    if (this.pad && !this.userMoved) this.resetView();
  }

  resetView() {
    if (!this.pad) return;
    const span = Math.max(this.pad.width_mm, this.pad.height_mm);
    // aim at the wounds (where the action is), from the operator's side, fairly high up
    let cx = 0, cz = 0, n = 0;
    for (const w of this.wounds || []) for (const [x, y] of w.polyline) { cx += x - this.pad.width_mm / 2; cz += y - this.pad.height_mm / 2; n++; }
    if (n) { cx /= n; cz /= n; }
    const k = Math.max(1, 1.25 / this.camera.aspect); // back off on tall/narrow screens so the pad fits
    this.controls.target.set(cx * 0.6, PAD_TOP, cz * 0.6 + 4);
    this.camera.position.set(cx * 0.6, span * 1.42 * k, cz * 0.6 + span * 0.78 * k);
    this.userMoved = false;
  }
  topView() {
    if (!this.pad) return;
    const span = Math.max(this.pad.width_mm, this.pad.height_mm);
    this.camera.position.set(0, span * 2.6, 0.01);
    this.controls.target.set(0, PAD_TOP, 0);
  }
}

class StitchView {
  constructor(scene, st) {
    this.s = scene;
    this.group = new THREE.Group();
    scene.root.add(this.group);
    this.threadMat = thinOutline(toon(PAL.thread), 0.0016);
    this.knotMat = thinOutline(toon(PAL.thread), 0.002);
    this.markMat = noOutline(new THREE.MeshBasicMaterial({ color: PAL.red }));
    const el = document.createElement('div');
    el.className = 'badge';
    this.badge = new CSS2DObject(el);
    this.group.add(this.badge);
    this.markers = new THREE.Group();
    this.group.add(this.markers);
    this.update(st);
  }
  update(st) {
    this.st = st;
    for (const c of [...this.group.children]) if (c !== this.badge && c !== this.markers) { this.group.remove(c); c.geometry?.dispose(); }
    for (const c of [...this.markers.children]) { this.markers.remove(c); c.geometry?.dispose(); }
    const s = this.s;
    const A = s.w(st.a[0], st.a[1], PAD_TOP + 0.25);
    const B = s.w(st.b[0], st.b[1], PAD_TOP + 0.25);
    const ab = new THREE.Vector3().subVectors(B, A);
    const K0 = s.w(st.knot[0], st.knot[1], PAD_TOP);
    const tK = THREE.MathUtils.clamp(new THREE.Vector3().subVectors(K0, A).dot(ab) / ab.lengthSq(), 0.15, 0.85);
    const K = A.clone().addScaledVector(ab, tK); K.y = PAD_TOP + 1.25;
    const P1 = A.clone().lerp(K, 0.45); P1.y = PAD_TOP + 0.95;
    const P3 = K.clone().lerp(B, 0.55); P3.y = PAD_TOP + 0.85;
    this.curve = new THREE.CatmullRomCurve3([A, P1, K, P3, B]);
    this.tube = new THREE.Mesh(new THREE.TubeGeometry(this.curve, 48, 0.34, 8, false), this.threadMat);
    this.group.add(this.tube);
    this.knot = new THREE.Group();
    const k1 = new THREE.Mesh(new THREE.TorusGeometry(0.85, 0.36, 8, 16), this.knotMat);
    k1.rotation.x = Math.PI / 2;
    const k2 = new THREE.Mesh(new THREE.SphereGeometry(0.75, 12, 10), this.knotMat);
    k2.position.y = 0.45;
    this.knot.add(k1, k2);
    this.knot.position.copy(K);
    this.group.add(this.knot);
    this.knotPos = K.clone();
    const side = new THREE.Vector3(-ab.z, 0, ab.x).normalize();
    const along = ab.clone().normalize();
    const seed = (st.id * 9301 + 49297) % 233280 / 233280;
    for (const sgn of [1, -1]) {
      const dir = side.clone().multiplyScalar(sgn).addScaledVector(along, 0.6 * (seed - 0.3)).normalize();
      const pts = [K.clone(), K.clone().addScaledVector(dir, 2.2).setY(PAD_TOP + 0.9), K.clone().addScaledVector(dir, 4.2).addScaledVector(along, 0.8 * sgn).setY(PAD_TOP + 0.4)];
      this.group.add(new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(pts), 12, 0.3, 6, false), this.threadMat));
    }
    for (const P of [A, B]) {
      const ring = new THREE.Mesh(new THREE.RingGeometry(0.75, 1.15, 20), this.markMat);
      ring.rotation.x = -Math.PI / 2;
      ring.position.set(P.x, PAD_TOP + 0.06, P.z);
      this.markers.add(ring);
    }
    this.badge.element.textContent = st.id;
    this.badge.position.copy(K).add(new THREE.Vector3(0, 5.5, 0));
    this.tailMeshes = this.group.children.filter(c => c.isMesh && c !== this.tube);
    this.indexCount = this.tube.geometry.index.count;
  }
  setProgress(p, since) {
    this.group.visible = p > 0;
    if (p <= 0) return;
    const n = Math.max(6, Math.floor((this.indexCount * p) / 6) * 6);
    this.tube.geometry.setDrawRange(0, n);
    const kp = THREE.MathUtils.clamp((since - 0.35) / 0.35, 0, 1);
    const pop = kp < 1 ? (kp < 0.7 ? kp / 0.7 * 1.35 : 1.35 - (kp - 0.7) / 0.3 * 0.35) : 1;
    this.knot.scale.setScalar(Math.max(0.001, pop));
    for (const m of this.tailMeshes) if (m !== this.knot) m.visible = kp > 0.5;
    this.knot.visible = kp > 0;
  }
  setSelected(on, metrics) {
    this.threadMat.color.set(on ? PAL.red : PAL.thread);
    this.knotMat.color.set(on ? PAL.red : PAL.thread);
    this.badge.element.classList.toggle('on', on);
    for (const c of this.group.children) if (c.userData.chip) { this.group.remove(c); c.element.remove(); }
    if (on && metrics) {
      for (const [p, q, txt] of metrics.biteLines.map((l, i) => [...l, `${metrics.bites[i].toFixed(1)} mm`])) {
        const el = document.createElement('div'); el.className = 'chip'; el.textContent = txt;
        const o = new CSS2DObject(el); o.userData.chip = true;
        // park each chip just beyond its entry/exit point so the two never overlap
        const dx = p[0] - q[0], dy = p[1] - q[1], L = Math.hypot(dx, dy) || 1;
        o.position.copy(this.s.w(p[0] + dx / L * 4.5, p[1] + dy / L * 4.5, PAD_TOP + 2));
        this.group.add(o);
      }
    }
  }
  dispose() {
    for (const c of this.group.children) if (c.isCSS2DObject) c.element.remove();
    this.s.root.remove(this.group);
  }
}

class HandView {
  constructor(root) {
    this.group = new THREE.Group();
    root.add(this.group);
    this.mat = toon(PAL.glove);
    this.tipMat = toon(0xffe9e6);
    this.joints = [];
    for (let i = 0; i < 21; i++) {
      const r = i === 0 ? 5.5 : [4, 8, 12, 16, 20].includes(i) ? 3.6 : 4.1;
      const m = new THREE.Mesh(new THREE.SphereGeometry(r, 16, 12), [4, 8, 12, 16, 20].includes(i) ? this.tipMat : this.mat);
      this.joints.push(m); this.group.add(m);
    }
    this.bones = HAND_BONES.map(([a, b]) => {
      const r = (a === 0 || (a === 5 && b === 9) || (a === 9 && b === 13) || (a === 13 && b === 17)) ? 5 : 3.7;
      const m = new THREE.Mesh(new THREE.CylinderGeometry(r, r, 1, 14), this.mat);
      this.group.add(m);
      return { a, b, m };
    });
    this.palm = new THREE.Mesh(new THREE.SphereGeometry(1, 24, 16), this.mat);
    this.palm.matrixAutoUpdate = false;
    this.group.add(this.palm);
    this.cuff = new THREE.Mesh(new THREE.TorusGeometry(10, 2.6, 10, 28), toon(PAL.red));
    this.group.add(this.cuff);
    this.alpha = 0;
    this.group.visible = false;
    this.pts = Array.from({ length: 21 }, () => new THREE.Vector3());
  }
  update(hand, s, dt) {
    const target = hand ? 1 : 0;
    this.alpha += (target - this.alpha) * Math.min(1, dt * 10);
    this.group.visible = this.alpha > 0.03;
    if (!hand) { this.group.scale.setScalar(Math.max(0.001, this.alpha)); return; }
    this.group.scale.setScalar(1);
    const lift = 26;
    hand.pts.forEach((p, i) => this.pts[i].copy(s.w(p[0], p[1], PAD_TOP + lift + THREE.MathUtils.clamp(p[2] ?? 0, -25, 45))));
    this.pts.forEach((p, i) => this.joints[i].position.copy(p));
    const up = new THREE.Vector3(0, 1, 0);
    for (const { a, b, m } of this.bones) {
      const pa = this.pts[a], pb = this.pts[b];
      const d = new THREE.Vector3().subVectors(pb, pa);
      const len = d.length();
      m.position.copy(pa).addScaledVector(d, 0.5);
      m.scale.set(1, Math.max(len, 0.01), 1);
      m.quaternion.setFromUnitVectors(up, d.normalize());
    }
    const w = this.pts[0], i5 = this.pts[5], m9 = this.pts[9], p17 = this.pts[17];
    const u = new THREE.Vector3().subVectors(i5, p17);
    const v = new THREE.Vector3().subVectors(m9, w);
    const n = new THREE.Vector3().crossVectors(u, v).normalize();
    const uN = u.clone().normalize(), vN = new THREE.Vector3().crossVectors(n, uN).normalize();
    const c = new THREE.Vector3().add(w).add(i5).add(p17).add(m9).multiplyScalar(0.25);
    this.palm.matrix.makeBasis(uN.multiplyScalar(u.length() / 2 + 5), n.clone().multiplyScalar(7), vN.multiplyScalar(v.length() / 2 + 3)).setPosition(c);
    const wrDir = new THREE.Vector3().subVectors(w, m9).normalize();
    this.cuff.position.copy(w).addScaledVector(wrDir, 7);
    this.cuff.quaternion.setFromUnitVectors(new THREE.Vector3(0, 0, 1), wrDir);
  }
}

class ToolView {
  constructor(root, kind) {
    this.kind = kind;
    this.group = new THREE.Group();
    root.add(this.group);
    const steel = toon(PAL.steel), red = toon(PAL.red);
    const add = (geo, mat, x, y, z, rx = 0, ry = 0, rz = 0) => {
      const m = new THREE.Mesh(geo, mat); m.position.set(x, y, z); m.rotation.set(rx, ry, rz); this.group.add(m); return m;
    };
    if (kind === 'driver') {
      add(new THREE.BoxGeometry(12, 1.3, 1.3), steel, 6, 0, 0.75, 0, 0.05);
      add(new THREE.BoxGeometry(12, 1.3, 1.3), steel, 6, 0, -0.75, 0, -0.05);
      add(new THREE.CylinderGeometry(2.6, 2.6, 3.4, 18), steel, 14, 0, 0);
      add(new THREE.BoxGeometry(86, 2.2, 2.4), steel, 58, 0, 3.2, 0, -0.055);
      add(new THREE.BoxGeometry(86, 2.2, 2.4), steel, 58, 0, -3.2, 0, 0.055);
      add(new THREE.TorusGeometry(8.5, 2, 10, 28), red, 108, 0, 11.5, Math.PI / 2);
      add(new THREE.TorusGeometry(8.5, 2, 10, 28), red, 108, 0, -11.5, Math.PI / 2);
      const needle = add(new THREE.TorusGeometry(6, 0.45, 8, 28, Math.PI * 0.75), toon(PAL.needle), 1.2, -1.5, 0, 0, Math.PI / 2, -Math.PI * 0.62);
      needle.userData.outlineParameters = { thickness: 0.0016, color: [0.17, 0.12, 0.13] };
      this.needleMesh = needle;
    } else {
      const blade = new THREE.BoxGeometry(92, 1.5, 3); blade.translate(46, 0, 0);
      add(blade, steel, 0, 0, 0.5, 0, 0.045);
      add(blade, steel, 0, 0, -0.5, 0, -0.045);
      const grip = new THREE.BoxGeometry(22, 1.9, 3.4); grip.translate(11, 0, 0);
      add(grip, red, 38, 0, 2.8, 0, 0.045);
      add(grip, red, 38, 0, -2.8, 0, -0.045);
      add(new THREE.CylinderGeometry(2.4, 2.4, 9, 14), steel, 92, 0, 0, Math.PI / 2);
    }
    this.group.visible = false;
    this.alpha = 0;
    this.history = [];
    const N = 48;
    const g = new THREE.BufferGeometry();
    g.setAttribute('position', new THREE.BufferAttribute(new Float32Array(N * 3), 3));
    g.setAttribute('color', new THREE.BufferAttribute(new Float32Array(N * 4), 4));
    this.trail = new THREE.Line(g, new THREE.LineBasicMaterial({ vertexColors: true, transparent: true }));
    this.trail.frustumCulled = false;
    root.add(this.trail);
    this.N = N;
    this.dir = new THREE.Vector3(1, 0.4, 0).normalize();
  }
  update(tool, s, t, dt) {
    this.alpha += ((tool ? 1 : 0) - this.alpha) * Math.min(1, dt * 10);
    this.group.visible = this.alpha > 0.03;
    if (tool) {
      const tip = s.w(tool.tip[0], tool.tip[1], PAD_TOP + 2.5);
      if (tool.base) {
        const base = s.w(tool.base[0], tool.base[1], PAD_TOP + 50);
        const d = base.sub(tip);
        if (d.length() > 5) this.dir.lerp(d.normalize(), 0.5).normalize();
      }
      this.group.position.copy(tip);
      this.group.quaternion.setFromUnitVectors(new THREE.Vector3(1, 0, 0), this.dir);
      this.history.push({ t, p: tip.clone() });
    }
    this.group.scale.setScalar(Math.max(0.001, 0.6 + 0.4 * this.alpha));
    this.history = this.history.filter(h => t - h.t < 1.4 && h.t <= t);
    const pos = this.trail.geometry.attributes.position, col = this.trail.geometry.attributes.color;
    const hs = this.history.slice(-this.N);
    for (let i = 0; i < this.N; i++) {
      const h = hs[Math.max(0, hs.length - this.N + i)] || hs[0];
      const p = h ? h.p : new THREE.Vector3();
      pos.setXYZ(i, p.x, p.y, p.z);
      const a = h ? Math.max(0, 1 - (t - h.t) / 1.4) * 0.85 : 0;
      col.setXYZ(i, 0.84, 0.16, 0.22); col.setW(i, i < this.N - hs.length ? 0 : a);
    }
    pos.needsUpdate = col.needsUpdate = true;
  }
}

// The tracked needle: an arc through point / middle / tail (pad mm), drawn as a thin steel tube.
// Points the tracker inferred from the driver's grip are drawn the same way, slightly see-through.
class NeedleView {
  constructor(root) {
    this.mat = thinOutline(toon(PAL.needle), 0.0016);
    this.mat.transparent = true;
    this.mesh = new THREE.Mesh(new THREE.BufferGeometry(), this.mat);
    this.mesh.visible = false;
    root.add(this.mesh);
  }
  static arc(a, b, c, n = 24) {
    // circle through three 2D points; straight line if they are (nearly) collinear
    const d = 2 * (a[0] * (b[1] - c[1]) + b[0] * (c[1] - a[1]) + c[0] * (a[1] - b[1]));
    if (Math.abs(d) < 1e-6) return [a, b, c];
    const sq = p => p[0] * p[0] + p[1] * p[1];
    const ux = (sq(a) * (b[1] - c[1]) + sq(b) * (c[1] - a[1]) + sq(c) * (a[1] - b[1])) / d;
    const uy = (sq(a) * (c[0] - b[0]) + sq(b) * (a[0] - c[0]) + sq(c) * (b[0] - a[0])) / d;
    const r = Math.hypot(a[0] - ux, a[1] - uy);
    if (r > 60) return [a, b, c];
    const ang = p => Math.atan2(p[1] - uy, p[0] - ux);
    let t0 = ang(a), t1 = ang(b), t2 = ang(c);
    // go from a to c the way that passes b
    const norm = x => ((x % (2 * Math.PI)) + 2 * Math.PI) % (2 * Math.PI);
    let span = norm(t2 - t0);
    if (norm(t1 - t0) > span) span -= 2 * Math.PI;
    return Array.from({ length: n + 1 }, (_, i) => { const t = t0 + span * i / n; return [ux + r * Math.cos(t), uy + r * Math.sin(t)]; });
  }
  update(nd, s) {
    const pts = nd ? nd.pts.filter(Boolean) : [];
    if (pts.length < 2) { this.mesh.visible = false; return; }
    const line = pts.length === 3 ? NeedleView.arc(nd.pts[0], nd.pts[1], nd.pts[2]) : pts;
    const curve = new THREE.CatmullRomCurve3(line.map(p => s.w(p[0], p[1], PAD_TOP + 3)));
    this.mesh.geometry.dispose();
    this.mesh.geometry = new THREE.TubeGeometry(curve, 32, 0.45, 6, false);
    this.mat.opacity = nd.inferred ? 0.65 : 1;
    this.mesh.visible = true;
  }
}

class Sparkles {
  constructor(root) {
    const c = document.createElement('canvas'); c.width = c.height = 64;
    const g = c.getContext('2d');
    g.translate(32, 32);
    g.fillStyle = '#ffffff';
    g.beginPath();
    for (let i = 0; i < 8; i++) { const r = i % 2 ? 7 : 30; const a = i * Math.PI / 4; g.lineTo(Math.cos(a) * r, Math.sin(a) * r); }
    g.closePath(); g.fill();
    this.tex = new THREE.CanvasTexture(c);
    this.root = root;
    this.parts = [];
  }
  burst(at) {
    for (let i = 0; i < 9; i++) {
      const m = new THREE.SpriteMaterial({ map: this.tex, color: i % 3 ? 0xd62839 : 0xfff3e6, transparent: true, depthWrite: false });
      const sp = new THREE.Sprite(m);
      sp.position.copy(at).add(new THREE.Vector3(0, 2, 0));
      const a = (i / 9) * Math.PI * 2;
      this.parts.push({ sp, v: new THREE.Vector3(Math.cos(a) * 18, 14 + (i % 3) * 6, Math.sin(a) * 18), life: 0 });
      this.root.add(sp);
    }
  }
  update(dt) {
    for (const p of this.parts) {
      p.life += dt;
      p.sp.position.addScaledVector(p.v, dt);
      p.v.multiplyScalar(0.9);
      const k = p.life / 0.7;
      p.sp.scale.setScalar(4.5 * Math.sin(Math.min(1, k) * Math.PI));
      p.sp.material.opacity = 1 - k;
      p.sp.material.rotation += dt * 4;
    }
    for (const p of this.parts.filter(p => p.life > 0.7)) { this.root.remove(p.sp); p.sp.material.dispose(); }
    this.parts = this.parts.filter(p => p.life <= 0.7);
  }
}
