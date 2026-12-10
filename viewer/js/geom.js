// Small geometry helpers shared by the viewer (pad mm coordinates).

export function homography(src, dst) {
  // 4-point DLT: solve 8x8 for h (h33 = 1). src/dst: [[x,y] x4]
  const A = [], b = [];
  for (let i = 0; i < 4; i++) {
    const [x, y] = src[i], [u, v] = dst[i];
    A.push([x, y, 1, 0, 0, 0, -u * x, -u * y]); b.push(u);
    A.push([0, 0, 0, x, y, 1, -v * x, -v * y]); b.push(v);
  }
  const n = 8;
  for (let c = 0; c < n; c++) {
    let p = c;
    for (let r = c + 1; r < n; r++) if (Math.abs(A[r][c]) > Math.abs(A[p][c])) p = r;
    [A[c], A[p]] = [A[p], A[c]]; [b[c], b[p]] = [b[p], b[c]];
    for (let r = 0; r < n; r++) {
      if (r === c) continue;
      const f = A[r][c] / A[c][c];
      for (let k = c; k < n; k++) A[r][k] -= f * A[c][k];
      b[r] -= f * b[c];
    }
  }
  const h = b.map((v, i) => v / A[i][i]);
  return [[h[0], h[1], h[2]], [h[3], h[4], h[5]], [h[6], h[7], 1]];
}

export function applyH(H, x, y) {
  const w = H[2][0] * x + H[2][1] * y + H[2][2];
  return [(H[0][0] * x + H[0][1] * y + H[0][2]) / w, (H[1][0] * x + H[1][1] * y + H[1][2]) / w];
}

export function orderCorners(pts) {
  const s = pts.map(p => p[0] + p[1]), d = pts.map(p => p[1] - p[0]);
  const at = (arr, f) => pts[arr.indexOf(f(...arr))];
  return [at(s, Math.min), at(d, Math.min), at(s, Math.max), at(d, Math.max)];
}

export function projectToPolyline(p, poly) {
  let best = null, cum = 0;
  for (let i = 0; i < poly.length - 1; i++) {
    const [ax, ay] = poly[i], [bx, by] = poly[i + 1];
    const dx = bx - ax, dy = by - ay, L2 = dx * dx + dy * dy || 1e-9, L = Math.sqrt(L2);
    const t = Math.max(0, Math.min(1, ((p[0] - ax) * dx + (p[1] - ay) * dy) / L2));
    const qx = ax + t * dx, qy = ay + t * dy;
    const dist = Math.hypot(p[0] - qx, p[1] - qy);
    if (!best || dist < best.dist) {
      const tx = dx / L, ty = dy / L;
      best = { dist, s: cum + t * L, d: (p[0] - qx) * -ty + (p[1] - qy) * tx, q: [qx, qy], tan: [tx, ty] };
    }
    cum += L;
  }
  return best;
}
