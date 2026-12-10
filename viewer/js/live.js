// Live mode: phone camera (e.g. iPhone via Continuity Camera) + in-browser hand tracking.
// Instruments and stitches are not tracked live yet: that needs the trained models (milestone 3).
import { homography, applyH } from './geom.js';

const TV = '0.10.14';
const MODEL = 'https://storage.googleapis.com/mediapipe-models/hand_landmarker/hand_landmarker/float16/1/hand_landmarker.task';

export class LiveSource {
  constructor(video) {
    this.video = video;
    this.stream = null;
    this.lm = null;
    this.frame = { t: 0, hands: [], tools: [] };
    this.pad = { width_mm: 150, height_mm: 100 };
    this.corners = null;
    this.H = null;
    this.lastTs = -1;
  }
  async cameras() {
    const devs = await navigator.mediaDevices.enumerateDevices();
    return devs.filter(d => d.kind === 'videoinput');
  }
  async start(deviceId) {
    this.stop();
    const video = deviceId ? { deviceId: { exact: deviceId }, width: { ideal: 1920 }, height: { ideal: 1080 } }
      : { facingMode: 'environment', width: { ideal: 1920 }, height: { ideal: 1080 } };
    this.stream = await navigator.mediaDevices.getUserMedia({ video, audio: false });
    this.video.srcObject = this.stream;
    this.video.muted = true;
    await this.video.play();
    if (!this.corners) this.defaultCorners();
  }
  stop() {
    if (this.stream) this.stream.getTracks().forEach(t => t.stop());
    this.stream = null;
    this.video.srcObject = null;
  }
  defaultCorners() {
    // until the user clicks the pad corners, assume the pad fills the middle 80% of the frame
    const vw = this.video.videoWidth || 1920, vh = this.video.videoHeight || 1080;
    let w = vw * 0.8, h = w / 1.5;
    if (h > vh * 0.85) { h = vh * 0.85; w = h * 1.5; }
    const x0 = (vw - w) / 2, y0 = (vh - h) / 2;
    this.setCorners([[x0, y0], [x0 + w, y0], [x0 + w, y0 + h], [x0, y0 + h]], true);
  }
  setCorners(c, assumed = false) {
    this.corners = c;
    this.cornersAssumed = assumed;
    const W = this.pad.width_mm, H = this.pad.height_mm;
    this.H = homography(c, [[0, 0], [W, 0], [W, H], [0, H]]);
    this.Hinv = homography([[0, 0], [W, 0], [W, H], [0, H]], c);
  }
  async initHands(status) {
    try {
      const vision = await import(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TV}/vision_bundle.mjs`);
      const files = await vision.FilesetResolver.forVisionTasks(`https://cdn.jsdelivr.net/npm/@mediapipe/tasks-vision@${TV}/wasm`);
      const make = delegate => vision.HandLandmarker.createFromOptions(files, {
        baseOptions: { modelAssetPath: MODEL, delegate }, runningMode: 'VIDEO', numHands: 2 });
      try { this.lm = await make('GPU'); } catch { this.lm = await make('CPU'); }
      status('Live hand tracking on');
      return true;
    } catch (e) {
      status('Hand tracking could not load here (' + (e.message || e) + '). Camera still works.');
      return false;
    }
  }
  step(now) {
    const v = this.video;
    if (!this.lm || v.readyState < 2 || !this.H) return this.frame;
    const ts = Math.max(now, this.lastTs + 1);
    this.lastTs = ts;
    let res;
    try { res = this.lm.detectForVideo(v, ts); } catch { return this.frame; }
    const vw = v.videoWidth, vh = v.videoHeight;
    const mmpp = this.pad.width_mm / Math.hypot(this.corners[1][0] - this.corners[0][0], this.corners[1][1] - this.corners[0][1]);
    const hands = (res.landmarks || []).map((lms, i) => ({
      side: res.handednesses?.[i]?.[0]?.categoryName || res.handedness?.[i]?.[0]?.categoryName || 'Hand',
      pts: lms.map(l => [...applyH(this.H, l.x * vw, l.y * vh), -l.z * vw * mmpp]),
      px: lms.map(l => [l.x * vw, l.y * vh]),
    }));
    this.frame = { t: now / 1000, hands, tools: [], phase: hands.length ? 'Live: hands tracked' : 'Live: show your hands to the camera' };
    return this.frame;
  }
}
