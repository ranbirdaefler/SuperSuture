// Anime-style 3D replica of the pad, driven entirely by the tracker state.
// Toon shading (3-step ramp) + inverted-hull ink outlines + a few sparkles.
// Pad mm (x right, y down) maps to three.js (x, -, z); the pad's top is y = 0.
import * as THREE from 'three';
import { OrbitControls } from 'three/addons/controls/OrbitControls.js';

const INK = 0x3b2628;
const COLORS = {
  pad: 0xf3c7ab, padSide: 0xe3a78a, wound: 0x9c1c2e, woundInner: 0x5e0d1a,
  thread: 0x2b3a8f, metal: 0xd3d6e2, metalDark: 0x8d93a8, glove: 0x8ec5ff,
  target: 0xd3122f, needle: 0xeef0f7,
};

function ramp() {
  const data = new Uint8Array([90, 170, 255]);
  const t = new THREE.DataTexture(data, 3, 1, THREE.RedFormat);
  t.minFilter = t.magFilter = THREE.NearestFilter;
  t.needsUpdate = true;
  return t;
}
const RAMP = ramp();
const toon = (color, extra = {}) => new THREE.MeshToonMaterial({ color, gradientMap: RAMP, ...extra });
const inkMat = (w = 1) => new THREE.MeshBasicMaterial({ color: INK, side: THREE.BackSide });

// inverted hull outline: same geometry, pushed out along normals, back faces only
function outlined(geom, mat, thickness = 0.6) {
  const g = new THREE.Group();
  const m = new THREE.Mesh(geom, mat);
  const og = geom.clone();
  const pos = og.attributes.position, nor = og.attributes.normal;
  for (let i = 0; i < pos.count; i++) {
    pos.setXYZ(i, pos.getX(i) + nor.getX(i) * thickness, pos.getY(i) + nor.getY(i) * thickness, pos.getZ(i) + nor.getZ(i) * thickness);
  }
  const o = new THREE.Mesh(og, inkMat());
  g.add(o, m);
  g.userData.main = m; g.userData.ink = o;
  return g;
}

const v3 = (p, y = 0) => new THREE.Vector3(p[0], y, p[1]);

export class Replica {
  constructor(canvas) {
    this.renderer = new THREE.WebGLRenderer({ canvas, antialias: true, alpha: true });
    this.renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    this.scene = new THREE.Scene();
    this.camera = new THREE.PerspectiveCamera(35, 1, 1, 5000);
    this.controls = new OrbitControls(this.camera, canvas);
    this.controls.enableDamping = true;
    this.controls.maxPolarAngle = Math.PI * 0.47;
    const hemi = new THREE.HemisphereLight(0xfff6ee, 0xd9c2c2, 1.4);
    const sun = new THREE.DirectionalLight(0xffffff, 2.2);
    sun.position.set(-120, 300, -80);
    this.scene.add(hemi, sun);
    this.root = new THREE.Group();
    this.scene.add(this.root);
    this.stitchObjs = [];
    this.sparkles = [];
    this.clock = new THREE.Clock();
    this.showHands = true;
    new ResizeObserver(() => this.resize()).observe(canvas.parentElement);
    this.resize();
    const loop = () => { requestAnimationFrame(loop); this.tick(); };
    loop();
  }

  resize() {
    const el = this.renderer.domElement.parentElement;
    const w = el.clientWidth, h = el.clientHeight;
    this.renderer.setSize(w, h, false);
    this.camera.aspect = w / Math.max(h, 1);
    this.camera.updateProjectionMatrix();
  }

  build(state) {
    this.root.clear();
    this.stitchObjs = [];
    this.state = state;
    const [W, H] = state.meta.pad_mm;
    this.W = W; this.H = H;
    // ---- pad: rounded slab with a darker side band, ink outline
    const r = Math.min(W, H) * 0.05, depth = 8;
    const sh = new THREE.Shape();
    sh.moveTo(r, 0); sh.lineTo(W - r, 0); sh.quadraticCurveTo(W, 0, W, r); sh.lineTo(W, H - r);
    sh.quadraticCurveTo(W, H, W - r, H); sh.lineTo(r, H); sh.quadraticCurveTo(0, H, 0, H - r);
    sh.lineTo(0, r); sh.quadraticCurveTo(0, 0, r, 0);
    const g = new THREE.ExtrudeGeometry(sh, { depth, bevelEnabled: true, bevelSize: 1.2, bevelThickness: 1.2, bevelSegments: 3, curveSegments: 10 });
    g.rotateX(Math.PI / 2); // shape y -> z, extrude goes down
    g.translate(0, -1.2, 0); // bevel pokes 1.2 mm up; put the top surface at y = 0
    const pad = outlined(g, [toon(COLORS.pad), toon(COLORS.padSide)], 0.9);
    this.root.add(pad);
    // subtle skin speckle (anime texture feel)
    const dots = new THREE.Group();
    const dg = new THREE.CircleGeometry(0.35, 8); dg.rotateX(-Math.PI / 2);
    const dm = new THREE.MeshBasicMaterial({ color: 0xefbca0 });
    for (let i = 0; i < 160; i++) {
      const d = new THREE.Mesh(dg, dm);
      d.position.set(5 + Math.random() * (W - 10), 0.05, 5 + Math.random() * (H - 10));
      d.scale.setScalar(0.5 + Math.random());
      dots.add(d);
    }
    this.root.add(dots);

    // ---- wounds: a red lip + dark groove
    for (const w of state.wounds) {
      const pts = w.polyline.map(p => v3(p, 0.15));
      const curve = new THREE.CatmullRomCurve3(pts);
      const wid = Math.max(0.8, Math.min(w.width_mm || 1.5, 3));
      const lip = outlined(new THREE.TubeGeometry(curve, pts.length * 3, wid * 0.45, 8), toon(COLORS.wound), 0.35);
      lip.scale.y = 0.35;
      const inner = new THREE.Mesh(new THREE.TubeGeometry(new THREE.CatmullRomCurve3(w.polyline.map(p => v3(p, 0.4))), pts.length * 3, wid * 0.2, 6), new THREE.MeshBasicMaterial({ color: COLORS.woundInner }));
      inner.scale.y = 0.3;
      this.root.add(lip, inner);
    }

    // ---- stitches (hidden until their time)
    for (const st of state.stitches) this.stitchObjs.push(this.makeStitch(st));

    // ---- instruments
    this.driver = this.makeDriver();
    this.forceps = this.makeForceps();
    this.needle = this.makeNeedle();
    this.root.add(this.driver, this.forceps);
    this.driver.userData.jaw.add(this.needle);

    // ---- live thread (from the last bite to the driver), hands, next-target marker
    this.liveThread = new THREE.Mesh(new THREE.BufferGeometry(), toon(COLORS.thread));
    this.root.add(this.liveThread);
    this.hands = new THREE.Group(); this.root.add(this.hands);
    this.target = this.makeTarget(); this.root.add(this.target);

    this.root.position.set(-W / 2, 0, -H / 2);
    this.camera.position.set(0, Math.max(W, H) * 1.1, H * 0.95);
    this.controls.target.set(0, 0, 0);
    this.controls.update();
  }

  makeStitch(st) {
    const e = v3(st.entry), x = v3(st.exit), k = v3(st.knot, 0.9);
    const mid = e.clone().lerp(x, 0.5);
    const len = e.distanceTo(x);
    const g = new THREE.Group();
    // visible bridge over the wound
    const top = new THREE.QuadraticBezierCurve3(e.clone().setY(0.2), mid.clone().setY(1.1 + len * 0.05), x.clone().setY(0.2));
    const tube = outlined(new THREE.TubeGeometry(top, 24, 0.6, 8), toon(COLORS.thread), 0.3);
    g.add(tube);
    // ghost path under the surface (what the needle did)
    const under = new THREE.QuadraticBezierCurve3(e.clone(), mid.clone().setY(-len * 0.45), x.clone());
    const ghost = new THREE.Mesh(new THREE.TubeGeometry(under, 24, 0.25, 5), new THREE.MeshBasicMaterial({ color: COLORS.thread, transparent: true, opacity: 0.22, depthTest: false }));
    g.add(ghost);
    // knot + two short tails
    const knot = outlined(new THREE.SphereGeometry(1.3, 12, 8), toon(COLORS.thread), 0.25);
    knot.position.copy(k);
    g.add(knot);
    const dir = x.clone().sub(e).normalize();
    const side = new THREE.Vector3(dir.z, 0, -dir.x);
    for (const s of [1, -1]) {
      const end = k.clone().add(side.clone().multiplyScalar(4.5 * s)).add(dir.clone().multiplyScalar(2.5)).setY(0.6);
      const tail = outlined(new THREE.TubeGeometry(new THREE.LineCurve3(k, end), 4, 0.3, 5), toon(COLORS.thread), 0.2);
      g.add(tail);
    }
    // entry/exit pips
    for (const p of [e, x]) {
      const pip = new THREE.Mesh(new THREE.CircleGeometry(0.9, 12).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: 0xa04d5a }));
      pip.position.copy(p).setY(0.08); g.add(pip);
    }
    g.visible = false;
    g.userData = { st, shownAt: null };
    this.root.add(g);
    return g;
  }

  makeDriver() {
    // tip at local origin, shaft along +x, rings at the end
    const g = new THREE.Group();
    const shaft = outlined(new THREE.CylinderGeometry(1.4, 1.9, 110, 10).rotateZ(Math.PI / 2).translate(55 + 14, 0, 0), toon(COLORS.metal), 0.5);
    const jaw = new THREE.Group();
    const jawMesh = outlined(new THREE.BoxGeometry(14, 2.2, 3.2).translate(7, 0, 0), toon(COLORS.metalDark), 0.45);
    jaw.add(jawMesh);
    const ringG = new THREE.TorusGeometry(7, 1.5, 8, 20).rotateX(Math.PI / 2);
    for (const s of [1, -1]) {
      const ring = outlined(ringG, toon(COLORS.metal), 0.5);
      ring.position.set(124 + 8, 0, s * 8);
      g.add(ring);
    }
    g.add(shaft, jaw);
    g.userData.jaw = jaw;
    return g;
  }

  makeForceps() {
    const g = new THREE.Group();
    for (const s of [1, -1]) {
      const prong = outlined(new THREE.BoxGeometry(100, 1.4, 3).translate(50, 0, 0), toon(COLORS.metal), 0.45);
      prong.rotation.y = s * 0.035;
      g.add(prong);
    }
    const teeth = outlined(new THREE.BoxGeometry(3, 1.6, 4.2).translate(1.5, 0, 0), toon(COLORS.metalDark), 0.35);
    g.add(teeth);
    return g;
  }

  makeNeedle() {
    const n = outlined(new THREE.TorusGeometry(6, 0.45, 6, 24, Math.PI).rotateX(Math.PI / 2).translate(0, 0, 0), toon(COLORS.needle), 0.25);
    n.position.set(0, -1.5, 0);
    n.rotation.z = 0.5;
    n.visible = false;
    return n;
  }

  makeTarget() {
    const g = new THREE.Group();
    const ring = new THREE.Mesh(new THREE.RingGeometry(1.6, 2.4, 28).rotateX(-Math.PI / 2), new THREE.MeshBasicMaterial({ color: COLORS.target, transparent: true }));
    const ring2 = ring.clone(); ring2.material = ring.material.clone(); ring2.material.color.set(0x2b3a8f);
    const dash = new THREE.Mesh(new THREE.BufferGeometry(), new THREE.MeshBasicMaterial({ color: COLORS.target, transparent: true, opacity: 0.5 }));
    g.add(ring, ring2, dash);
    g.userData = { ring, ring2, dash };
    g.visible = false;
    return g;
  }

  placeTool(obj, tool, tipY, tilt) {
    if (!tool) { obj.visible = false; return; }
    obj.visible = true;
    const tip = v3(tool.tip, tipY);
    const tail = v3(tool.tail);
    const yaw = Math.atan2(-(tail.z - tip.z), tail.x - tip.x);
    obj.position.copy(tip);
    obj.rotation.set(0, yaw, tilt);
    obj.traverse(m => { if (m.material && !m.material.side) m.material.transparent = !tool.vis; if (m.material) m.material.opacity = tool.vis ? 1 : 0.45; });
  }

  // called by app with the interpolated frame + context
  update(fr, ctx) {
    if (!this.state) return;
    const t = fr.t;
    this.placeTool(this.driver, fr.tools.driver, 3, 0.32);
    this.placeTool(this.forceps, fr.tools.forceps, 2, 0.3);
    this.needle.visible = !!fr.tools.driver && ['approach', 'bite', 'pull'].includes(fr.phase);

    // stitches appear (with a pop) once confirmed
    for (const g of this.stitchObjs) {
      const show = t >= g.userData.st.t_confirm;
      if (show && !g.visible) { g.userData.shownAt = performance.now(); this.burst(v3(g.userData.st.knot, 2)); }
      g.visible = show;
      const sel = ctx.selected === g.userData.st.id;
      g.children.forEach(c => c.userData?.main && (c.userData.ink.material.color.set(sel ? 0xd3122f : INK)));
    }

    // live thread while pulling / tying
    const drv = fr.tools.driver;
    if (drv && ctx.lastCross && ['pull', 'tie'].includes(fr.phase)) {
      const a = v3(ctx.lastCross, 0.3), b = v3(drv.tip, 3);
      const m = a.clone().lerp(b, 0.5).setY(6);
      this.liveThread.geometry.dispose();
      this.liveThread.geometry = new THREE.TubeGeometry(new THREE.QuadraticBezierCurve3(a, m, b), 16, 0.35, 5);
      this.liveThread.visible = true;
    } else this.liveThread.visible = false;

    // gloved hands: translucent soft blobs floating above the pad
    this.hands.clear();
    if (this.showHands) for (const poly of fr.hands || []) {
      if (poly.length < 3) continue;
      const s = new THREE.Shape(poly.map(p => new THREE.Vector2(p[0], p[1])));
      const geo = new THREE.ShapeGeometry(s).rotateX(Math.PI / 2);
      const m = new THREE.Mesh(geo, new THREE.MeshBasicMaterial({ color: COLORS.glove, transparent: true, opacity: 0.28, side: THREE.DoubleSide, depthWrite: false }));
      m.position.y = 45;
      this.hands.add(m);
    }

    // next target (tutorial guidance)
    const tg = ctx.target;
    this.target.visible = !!tg;
    if (tg) {
      const { ring, ring2, dash } = this.target.userData;
      ring.position.copy(v3(tg.entry, 0.3)); ring2.position.copy(v3(tg.exit, 0.3));
      dash.geometry.dispose();
      dash.geometry = new THREE.TubeGeometry(new THREE.LineCurve3(v3(tg.entry, 0.3), v3(tg.exit, 0.3)), 2, 0.18, 4);
    }
  }

  burst(at) {
    for (let i = 0; i < 10; i++) {
      const s = new THREE.Mesh(new THREE.OctahedronGeometry(0.9, 0), new THREE.MeshBasicMaterial({ color: i % 2 ? 0xffd2dc : 0xd3122f, transparent: true }));
      s.position.copy(at);
      const a = (i / 10) * Math.PI * 2;
      s.userData = { v: new THREE.Vector3(Math.cos(a) * 18, 14 + Math.random() * 8, Math.sin(a) * 18), born: performance.now() };
      this.root.add(s); this.sparkles.push(s);
    }
  }

  setTopDown(on) {
    const d = Math.max(this.W, this.H) * 1.6;
    if (on) this.camera.position.set(0, d, 0.01); else this.camera.position.set(0, d * 0.85, this.H * 0.95);
    this.controls.target.set(0, 0, 0); this.controls.update();
  }

  tick() {
    const dt = this.clock.getDelta();
    const now = performance.now();
    this.sparkles = this.sparkles.filter(s => {
      const age = (now - s.userData.born) / 1000;
      if (age > 0.7) { this.root.remove(s); return false; }
      s.position.addScaledVector(s.userData.v, dt);
      s.userData.v.y -= 40 * dt;
      s.rotation.y += dt * 8;
      s.material.opacity = 1 - age / 0.7;
      return true;
    });
    // pop-in scale for fresh stitches
    for (const g of this.stitchObjs) {
      const a = g.userData.shownAt ? (now - g.userData.shownAt) / 350 : 1;
      const sc = a >= 1 ? 1 : 1 + 0.35 * Math.sin(a * Math.PI);
      g.scale.set(1, sc, 1);
    }
    if (this.target && this.target.visible) {
      const p = 1 + 0.25 * Math.sin(now / 180);
      this.target.userData.ring.scale.setScalar(p);
      this.target.userData.ring2.scale.setScalar(p);
    }
    this.controls.update();
    this.renderer.render(this.scene, this.camera);
  }
}
