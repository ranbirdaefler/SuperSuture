"""SutureGraph: whole-clip structured estimation of tool and needle keypoints from detector dumps.

Offline (sees the whole clip, both directions). Two estimators share the same machinery, so the
comparison isolates the effect of structure:

* ``solve_points``  - "RTS" baseline: every keypoint smoothed on its own (batch MAP with a
  second-difference motion prior = a constant-velocity RTS smoother), with the same
  max-mixture data association over the detector's top-k candidates.
* ``solve_tool``    - SutureGraph tool model: tip p_t, shaft angle phi_t, slowly varying lengths
  L1_t (tip->joint) and L2_t (joint->back), per-clip lateral offset of the back.
  joint = p + L1 u, back = p + (L1 + L2) u + d L2 n. When the back is not seen (detector keypoint
  confidence low), it stays on the shaft at the length carried over from frames where it was seen,
  instead of collapsing onto the joint.

Both alternate (1) pick, for every frame and keypoint, the candidate closest to the current
estimate (confidence-weighted, gated) and (2) a sparse robust least-squares solve.
Emission (abstention) is decided by ``support``: how well detections back the estimate near t.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np
from scipy.optimize import least_squares

# ----------------------------------------------------------------------------- measurements


def tool_measurements(frames: list[dict], tool: str, use_refined: bool = True):
    """-> list over frames of candidates: arrays (n, 3, 3) = per candidate, per keypoint (x, y, w)
    with w = box conf * keypoint conf, and box confs (n,)."""
    out = []
    for fr in frames:
        cs = [list(c) for c in fr.get("c", {}).get(tool, [])]
        r = fr.get("r", {}).get(tool) if use_refined else None
        if cs and r:
            # the close-up refiner re-reads the best candidate's tip (and joint): add it as its own candidate
            c = list(cs[0])
            for j in range(min(3, len(r) // 2)):
                if r[2 * j] is not None:
                    c[1 + 3 * j], c[2 + 3 * j] = r[2 * j], r[2 * j + 1]
                    c[3 + 3 * j] = max(c[3 + 3 * j], 0.9)
            cs.insert(0, c)
        if not cs:
            out.append((np.zeros((0, 3, 3)), np.zeros(0)))
            continue
        a = np.array(cs, float)
        conf = a[:, 0]
        kp = a[:, 1:].reshape(-1, 3, 3).copy()
        kp[:, :, 2] = conf[:, None] * np.clip(kp[:, :, 2], 0.0, 1.0)
        out.append((kp, conf))
    return out


def needle_measurements(frames: list[dict], nh_thresh: float = 0.5):
    out = []
    for fr in frames:
        cs = []
        for c in fr.get("c", {}).get("needle", []):
            cs.append([c[0], c[1], c[2], c[3], c[4], c[5], c[6], c[7], c[8], c[9]])
        r = fr.get("r", {}).get("needle")
        if r and all(v is not None for v in r[:6]):
            nc = fr.get("r", {}).get("needle_conf", 0.6)
            cs.insert(0, [nc, r[0], r[1], nc, r[2], r[3], nc, r[4], r[5], nc])
        nh = fr.get("nh")
        if nh and nh[0] >= nh_thresh:
            cs.append(list(nh[:10]))
        if not cs:
            out.append((np.zeros((0, 3, 3)), np.zeros(0)))
            continue
        a = np.array(cs, float)
        conf = a[:, 0]
        kp = a[:, 1:].reshape(-1, 3, 3).copy()
        kp[:, :, 2] = conf[:, None] * np.clip(kp[:, :, 2], 0.0, 1.0)
        out.append((kp, conf))
    return out


# ----------------------------------------------------------------------------- parameters


@dataclass
class Params:
    sig0: tuple = (4.0, 6.0, 10.0)   # px, measurement std of tip / joint / back at weight 1
    w_min: float = 0.05              # weights below this are ignored (keypoint rated invisible)
    gates: tuple = (120.0, 60.0, 35.0, 25.0)   # association gate per outer iteration, px
    q_pos: float = 8.0               # px / step^2, second-difference std of positions (10 fps)
    q_phi: float = 0.08              # rad / step^2
    q_len: float = 1.5               # px / step^2, tip->joint length
    q_len2: float = 3.0              # px / step^2, joint->back length
    sig_l2: float = 0.15             # weak prior: log joint->back length around its clip median
    sig_lat: float = 0.05            # prior std of the lateral back offset (in units of L)
    back_gate_mult: float = 2.5     # the back is far from the tip: wider association gate
    cauchy: float = 2.5              # robust loss scale (in sigmas)
    back_conf: float = 0.3           # detector back keypoint conf below which the back is "not seen"
    extra: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- association


def _associate(meas, est, gate, sig0, w_min):
    """est (T, 3, 2) -> chosen measurement per (t, k): xy (T, 3, 2), w (T, 3), 0 where none."""
    T = len(meas)
    xy = np.zeros((T, 3, 2)); w = np.zeros((T, 3))
    for t, (kp, conf) in enumerate(meas):
        if not len(kp):
            continue
        for k in range(3):
            cand = kp[:, k, :]
            ok = cand[:, 2] >= w_min
            if not ok.any():
                continue
            c = cand[ok]
            d = np.hypot(c[:, 0] - est[t, k, 0], c[:, 1] - est[t, k, 1])
            score = (d / sig0[k]) ** 2 - 2 * np.log(c[:, 2])
            score[d > (gate[k] if np.ndim(gate) else gate)] = np.inf
            i = int(np.argmin(score))
            if np.isfinite(score[i]):
                xy[t, k] = c[i, :2]; w[t, k] = c[i, 2]
    return xy, w


def _init_track(meas, conf_min=0.2):
    """best candidate per frame, linearly interpolated over gaps -> (T, 3, 2), has (T,)"""
    T = len(meas)
    est = np.full((T, 3, 2), np.nan)
    for t, (kp, conf) in enumerate(meas):
        if len(kp) and conf.max() >= conf_min:
            est[t] = kp[int(np.argmax(conf)), :, :2]
    has = ~np.isnan(est[:, 0, 0])
    if not has.any():
        return None, has
    idx = np.arange(T)
    for k in range(3):
        for d in range(2):
            v = est[:, k, d]
            est[:, k, d] = np.interp(idx, idx[has], v[has])
    return est, has


def _d2_rows(n, T, col0, stride=1):
    """sparsity rows of a second-difference over a variable block"""
    rows = []
    for t in range(1, T - 1):
        rows.append([col0 + (t - 1) * stride, col0 + t * stride, col0 + (t + 1) * stride])
    return rows


# ----------------------------------------------------------------------------- RTS baseline


def solve_points(meas, P: Params, nkp: int = 3):
    """independent keypoints, constant-velocity batch smoother + max-mixture association"""
    est, has = _init_track(meas)
    if est is None:
        return None
    T = len(meas)
    sig0 = np.array(P.sig0)
    for gate in P.gates:
        mxy, mw = _associate(meas, est, gate, sig0, P.w_min)
        for k in range(nkp):
            for d in range(2):
                est[:, k, d] = _smooth_1d(est[:, k, d], mxy[:, k, d], mw[:, k], sig0[k], P.q_pos, P.cauchy)
    return est


def _smooth_1d(x0, m, w, s0, q, cauchy):
    """robust 1-D batch smoother: sum w_t ((x_t - m_t)/s)^2 + sum (d2 x / q)^2, IRLS with Cauchy weights"""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    T = len(x0)
    if T < 3:
        return x0
    D = diags([np.ones(T - 2), -2 * np.ones(T - 2), np.ones(T - 2)], [0, 1, 2], shape=(T - 2, T)) / q
    DtD = (D.T @ D).tocsc()
    x = x0.copy()
    base = w / s0 ** 2
    for _ in range(3):
        r = (x - m) * np.sqrt(np.maximum(base, 0)) / cauchy
        rw = base / (1 + r ** 2)
        A = DtD + diags(rw + 1e-9)
        x = spsolve(A.tocsc(), rw * m + 1e-9 * x)
    return x


# ----------------------------------------------------------------------------- SutureGraph tool model


def _tool_kps(X, T):
    px, py, phi, L1, L2 = (X[i * T:(i + 1) * T] for i in range(5))
    lat = X[5 * T + 1]
    ux, uy = np.cos(phi), np.sin(phi)
    kps = np.empty((T, 3, 2))
    kps[:, 0, 0], kps[:, 0, 1] = px, py
    kps[:, 1, 0], kps[:, 1, 1] = px + L1 * ux, py + L1 * uy
    s = L1 + L2
    kps[:, 2, 0] = px + s * ux - lat * L2 * uy
    kps[:, 2, 1] = py + s * uy + lat * L2 * ux
    return kps


def solve_tool(meas, P: Params, est0=None):
    """SutureGraph shaft model over a whole clip: tip, joint and back on one straight shaft
    (small per-clip lateral offset), tip->joint length L1_t and joint->back length L2_t vary slowly
    (foreshortening as the hand tilts the tool), with a weak pull of L2_t towards its clip median.
    The 13 Dec geometry check on the labels showed a per-clip constant length or ratio does NOT hold
    (CV 10-17%, 49 px median error predicting the back), while the shaft is straight (bend ~2 deg).
    Returns (T, 3, 2) and info."""
    if est0 is None:
        est0 = solve_points(meas, P)
    if est0 is None:
        return None, {}
    T = len(meas)
    sig0 = np.array(P.sig0)
    v = est0[:, 1] - est0[:, 0]
    L10 = np.maximum(np.hypot(v[:, 0], v[:, 1]), 5.0)
    phi0 = np.unwrap(np.arctan2(v[:, 1], v[:, 0]))
    # clip median of joint->back from frames where the detector sees the back well
    ll = []
    for t, (kp, conf) in enumerate(meas):
        if len(kp) and conf.max() >= 0.5:
            c = kp[int(np.argmax(conf))]
            if c[2, 2] >= 0.5 * conf.max():
                ll.append(np.hypot(*(c[2, :2] - c[1, :2])))
    L2bar = float(np.median(ll)) if len(ll) >= 5 else P.extra.get("L2_default", 450.0)
    X = np.concatenate([est0[:, 0, 0], est0[:, 0, 1], phi0, L10, np.full(T, L2bar), [np.log(L2bar), 0.0]])
    sp = _tool_sparsity(T)

    kps = est0.copy()        # first association from the point solution, then from the shaft model
    for gate in P.gates:
        mxy, mw = _associate(meas, kps, gate * np.array([1.0, 1.0, P.back_gate_mult]), sig0, P.w_min)
        # the back measurement only counts when the detector says it sees it
        mw[:, 2] = np.where(_back_seen(meas, mxy, P.back_conf), mw[:, 2], 0.0)
        sw = np.sqrt(mw) / sig0[None, :]          # (T, 3)
        X = _gauss_newton_tool(X, T, mxy, sw, P)
        kps = _tool_kps(X, T)
    info = {"L2bar": float(np.exp(X[5 * T])), "lat": float(X[5 * T + 1]), "L1": X[3 * T:4 * T].copy(),
            "L2": X[4 * T:5 * T].copy(), "n_len_frames": len(ll)}
    return kps, info


def _solve_arrow(A, b, nb, u):
    """Solve SPD A x = b where A[:nb, :nb] is banded (half-bandwidth u) and the last rows/cols are dense
    (global variables): banded Cholesky + Schur complement."""
    from scipy.linalg import solveh_banded
    A = A.tocoo()
    m = A.shape[0] - nb
    inB = (A.row < nb) & (A.col < nb) & (A.row <= A.col)
    ab = np.zeros((u + 1, nb))
    np.add.at(ab, (u + A.row[inB] - A.col[inB], A.col[inB]), A.data[inB])
    Ad = A.tocsr()
    C = Ad[:nb, nb:].toarray(); D = Ad[nb:, nb:].toarray()
    rhs = np.column_stack([b[:nb], C])
    sol = solveh_banded(ab, rhs, lower=False, check_finite=False)
    z, Y = sol[:, 0], sol[:, 1:]
    S = D - C.T @ Y
    x2 = np.linalg.solve(S, b[nb:] - C.T @ z) if m else np.zeros(0)
    return np.concatenate([z - Y @ x2, x2])


def _tool_resid_jac(X, T, mxy, sw, P):
    """residuals and sparse Jacobian of the shaft model (analytic)."""
    from scipy.sparse import coo_matrix
    px, py, phi, L1, L2 = (X[i * T:(i + 1) * T] for i in range(5))
    g0, lat = X[5 * T], X[5 * T + 1]
    ux, uy = np.cos(phi), np.sin(phi)
    k = _tool_kps(X, T)
    t = np.arange(T)
    rows, cols, vals, res = [], [], [], []

    def add(r, c, v):
        rows.append(np.broadcast_to(r, np.shape(v)).ravel() if np.ndim(r) else np.full(np.size(v), r))
        cols.append(np.broadcast_to(c, np.shape(v)).ravel() if np.ndim(c) else np.full(np.size(v), c))
        vals.append(np.ravel(v))

    # data rows: 6 per frame (kp0 x,y, kp1 x,y, kp2 x,y)
    rd = (k - mxy) * sw[:, :, None]
    res.append(rd.reshape(T, 6).ravel())
    base = 6 * t
    w0, w1, w2 = sw[:, 0], sw[:, 1], sw[:, 2]
    PX, PY, PH, A1, A2 = t, T + t, 2 * T + t, 3 * T + t, 4 * T + t
    for j, w in ((0, w0), (1, w1), (2, w2)):
        add(base + 2 * j, PX, w); add(base + 2 * j + 1, PY, w)
    add(base + 2, PH, -w1 * L1 * uy); add(base + 3, PH, w1 * L1 * ux)
    add(base + 2, A1, w1 * ux); add(base + 3, A1, w1 * uy)
    s_ = L1 + L2
    add(base + 4, PH, w2 * (-s_ * uy - lat * L2 * ux)); add(base + 5, PH, w2 * (s_ * ux - lat * L2 * uy))
    add(base + 4, A1, w2 * ux); add(base + 5, A1, w2 * uy)
    add(base + 4, A2, w2 * (ux - lat * uy)); add(base + 5, A2, w2 * (uy + lat * ux))
    add(base + 4, 5 * T + 1, w2 * (-L2 * uy)); add(base + 5, 5 * T + 1, w2 * (L2 * ux))
    r0 = 6 * T
    tt = np.arange(T - 2)
    for b, (arr, q) in enumerate(((px, P.q_pos), (py, P.q_pos), (phi, P.q_phi), (L1, P.q_len), (L2, P.q_len2))):
        res.append((arr[:-2] - 2 * arr[1:-1] + arr[2:]) / q)
        rr = r0 + b * (T - 2) + tt
        add(rr, b * T + tt, np.full(T - 2, 1 / q)); add(rr, b * T + tt + 1, np.full(T - 2, -2 / q))
        add(rr, b * T + tt + 2, np.full(T - 2, 1 / q))
    r0 += 5 * (T - 2)
    L2c = np.maximum(L2, 1.0)
    res.append((np.log(L2c) - g0) / P.sig_l2)
    add(r0 + t, A2, 1 / (L2c * P.sig_l2)); add(r0 + t, 5 * T, np.full(T, -1 / P.sig_l2))
    r0 += T
    res.append(np.array([lat / P.sig_lat]))
    add(r0, 5 * T + 1, np.array([1 / P.sig_lat]))
    r = np.concatenate(res)
    J = coo_matrix((np.concatenate(vals), (np.concatenate(rows), np.concatenate(cols))), shape=(len(r), 5 * T + 2)).tocsr()
    return r, J


def _gauss_newton_tool(X, T, mxy, sw, P, iters=25):
    """Levenberg-Marquardt with IRLS Cauchy weights on the data rows; sparse direct solves."""
    from scipy.sparse import diags
    from scipy.sparse.linalg import spsolve
    nd = 6 * T
    c = P.cauchy

    def cost(r):
        d = r[:nd]
        return float(np.sum(c ** 2 * np.log1p((d / c) ** 2)) + np.sum(r[nd:] ** 2))

    from scipy.sparse.linalg import splu
    n = 5 * T + 2
    perm = np.concatenate([(np.arange(5)[None, :] * T + np.arange(T)[:, None]).ravel(), [5 * T, 5 * T + 1]])
    r, J = _tool_resid_jac(X, T, mxy, sw, P)
    f = cost(r); mu = 1e-3
    for _ in range(iters):
        w = np.ones(len(r)); w[:nd] = 1.0 / (1.0 + (r[:nd] / c) ** 2)
        Jp = J[:, perm]
        JW = Jp.T.multiply(w).tocsr()
        A = (JW @ Jp).tocsc(); g = JW @ r
        dA = A.diagonal()
        while True:
            # frame-interleaved order: A is banded plus two dense global rows/cols
            dxp = _solve_arrow(A + diags(mu * (dA + 1e-6)), -g, 5 * T, 14)
            dx = np.empty(n); dx[perm] = dxp
            Xn = X + dx
            Xn[3 * T:5 * T] = np.maximum(Xn[3 * T:5 * T], 5.0)
            rn, Jn = _tool_resid_jac(Xn, T, mxy, sw, P)
            fn = cost(rn)
            if fn < f:
                X, r, J = Xn, rn, Jn
                done = (f - fn) < 1e-6 * f
                f = fn; mu = max(mu / 3, 1e-7)
                break
            mu *= 10
            if mu > 1e6:
                return X
        if done:
            break
    return X


def _back_seen(meas, mxy, back_conf):
    T = len(meas)
    seen = np.zeros(T, bool)
    for t, (kp, conf) in enumerate(meas):
        if len(kp):
            # relative keypoint confidence of the back in the candidate that was picked
            d = np.hypot(kp[:, 2, 0] - mxy[t, 2, 0], kp[:, 2, 1] - mxy[t, 2, 1])
            i = int(np.argmin(d))
            seen[t] = kp[i, 2, 2] >= back_conf * max(conf[i], 1e-6)
    return seen


def _tool_sparsity(T):
    """rows: 6 data residuals per frame, 5 second-difference blocks, T length priors, 1 lateral prior"""
    from scipy.sparse import coo_matrix
    nvar = 5 * T + 2
    nres = 6 * T + 5 * (T - 2) + T + 1
    R, C = [], []
    t = np.arange(T)
    for j in range(6):
        for b in range(5):
            R.append(6 * t + j); C.append(b * T + t)
        if j >= 4:
            R.append(6 * t + j); C.append(np.full(T, 5 * T + 1))
    r0 = 6 * T
    tt = np.arange(T - 2)
    for b in range(5):
        for o in range(3):
            R.append(r0 + b * (T - 2) + tt); C.append(b * T + tt + o)
    r0 += 5 * (T - 2)
    R.append(r0 + t); C.append(4 * T + t)
    R.append(r0 + t); C.append(np.full(T, 5 * T))
    R.append(np.array([r0 + T])); C.append(np.array([5 * T + 1]))
    R = np.concatenate(R); C = np.concatenate(C)
    return coo_matrix((np.ones(len(R), np.int8), (R, C)), shape=(nres, nvar)).tocsr()


# ----------------------------------------------------------------------------- emission


def support(meas, kps, gate=25.0, sig0=(4.0, 6.0, 10.0), win=2):
    """per frame: best box confidence among candidates whose tip lies within gate px of the estimate,
    max-pooled over +-win frames. A simple predicted-quality score for abstention."""
    T = len(meas)
    s = np.zeros(T)
    for t, (kp, conf) in enumerate(meas):
        if len(kp):
            d = np.hypot(kp[:, 0, 0] - kps[t, 0, 0], kp[:, 0, 1] - kps[t, 0, 1])
            ok = d <= gate
            if ok.any():
                s[t] = conf[ok].max()
    if win > 0:
        from scipy.ndimage import maximum_filter1d
        s = maximum_filter1d(s, 2 * win + 1)
    return s


# ----------------------------------------------------------------------------- needle grip modes


@dataclass
class NeedleParams:
    q_rel: float = 1.5        # px / step^2, how fast the grip may drift in the tool frame
    q_static: float = 0.5     # px / step^2, needle lying still
    sig: float = 12.0         # px, emission scale (mean keypoint distance)
    gate: float = 60.0        # px, a candidate further than this from a mode's prediction does not explain it
    absent_cost: float = 10.0 # cost of calling "absent" per unit of best candidate confidence
    miss_cost: float = 0.4    # cost of a present needle with no candidate (occluded / missed)
    switch_cost: float = 3.0  # cost of a mode change
    snap: float = 20.0        # px, use the matched candidate itself when it is this close to the prediction
    emit_win: int = 3         # frames: emit only if some candidate supported the mode within +-emit_win


def _tool_frame(kps):
    """origin = tip, x axis = tip->joint. kps (T,3,2) -> origin (T,2), u (T,2), n (T,2)"""
    p = kps[:, 0]; v = kps[:, 1] - kps[:, 0]
    u = v / np.maximum(np.linalg.norm(v, axis=1, keepdims=True), 1e-6)
    n = np.stack([-u[:, 1], u[:, 0]], 1)
    return p, u, n


def solve_needle(meas, tools: dict, NP: NeedleParams = NeedleParams()):
    """Needle as a rigid 3-point body that is held in the driver (D), held in the forceps (F), lies still (S)
    or is absent/hidden (O). For each held mode the needle's position in that tool's frame is smoothed
    over the clip; Viterbi picks the mode per frame. Returns kps (T,3,2) or None per frame, mode (T,), emit (T,)."""
    T = len(meas)
    modes = []
    frames = {}
    for name in ("driver", "forceps"):
        if tools.get(name) is not None:
            frames[name] = _tool_frame(tools[name])
            modes.append(name)
    modes.append("static")
    M = len(modes)
    # best candidate per frame (highest confidence) as the first association
    best = np.full((T, 3, 2), np.nan); bw = np.zeros(T)
    for t, (kp, conf) in enumerate(meas):
        if len(kp):
            i = int(np.argmax(conf)); best[t] = kp[i, :, :2]; bw[t] = conf[i]
    if not (bw > 0).any():
        return [None] * T, np.full(T, -1), np.zeros(T, bool)

    def to_rel(xy, fr):
        p, u, n = fr
        d = xy - p[:, None, :]
        return np.stack([(d * u[:, None, :]).sum(-1), (d * n[:, None, :]).sum(-1)], -1)

    def from_rel(rel, fr):
        p, u, n = fr
        return p[:, None, :] + rel[..., :1] * u[:, None, :] + rel[..., 1:] * n[:, None, :]

    preds = np.zeros((M, T, 3, 2))
    assoc = [best.copy() for _ in range(M)]
    aw = [bw.copy() for _ in range(M)]
    for it in range(3):
        for m, name in enumerate(modes):
            obs = assoc[m]; w = aw[m]
            has = w > 0
            if has.sum() < 2:
                preds[m] = np.nan; continue
            rel = to_rel(np.nan_to_num(obs), frames[name]) if name != "static" else np.nan_to_num(obs)
            sm = np.empty_like(rel)
            idx = np.arange(T)
            for k in range(3):
                for d in range(2):
                    x0 = np.interp(idx, idx[has], rel[has, k, d])
                    sm[:, k, d] = _smooth_1d(x0, rel[:, k, d], np.where(has, w, 0.0), NP.sig,
                                             NP.q_static if name == "static" else NP.q_rel, 2.0)
            preds[m] = from_rel(sm, frames[name]) if name != "static" else sm
        # re-associate each mode with its nearest candidate
        for m in range(M):
            a = np.full((T, 3, 2), np.nan); ww = np.zeros(T)
            for t, (kp, conf) in enumerate(meas):
                if len(kp) and np.isfinite(preds[m, t]).all():
                    d = np.linalg.norm(kp[:, :, :2] - preds[m, t][None], axis=2).mean(1)
                    i = int(np.argmin(d))
                    if d[i] <= NP.gate:
                        a[t] = kp[i, :, :2]; ww[t] = conf[i]
            assoc[m] = a; aw[m] = ww
    # emission costs: M held/static modes + absent
    C = np.zeros((T, M + 1))
    dist = np.full((T, M), np.inf)
    for t, (kp, conf) in enumerate(meas):
        cmax = conf.max() if len(conf) else 0.0
        for m in range(M):
            if not np.isfinite(preds[m, t]).all():
                C[t, m] = 1e3; continue
            if len(kp):
                d = np.linalg.norm(kp[:, :, :2] - preds[m, t][None], axis=2).mean(1)
                j = int(np.argmin(d - 0 * conf)); dist[t, m] = d[j]
                C[t, m] = np.log1p((d[j] / NP.sig) ** 2) - np.log(max(conf[j], 1e-3)) if d[j] <= NP.gate else NP.miss_cost + 2.0
            else:
                C[t, m] = NP.miss_cost
        C[t, M] = NP.absent_cost * cmax
    # Viterbi
    K = M + 1
    D = np.zeros((T, K)); B = np.zeros((T, K), int)
    D[0] = C[0]
    sw = NP.switch_cost * (1 - np.eye(K))
    for t in range(1, T):
        tot = D[t - 1][:, None] + sw
        B[t] = np.argmin(tot, 0); D[t] = tot[B[t], np.arange(K)] + C[t]
    path = np.zeros(T, int); path[-1] = int(np.argmin(D[-1]))
    for t in range(T - 1, 0, -1):
        path[t - 1] = B[t, path[t]]
    out = [None] * T
    supported = np.zeros(T, bool)
    for t in range(T):
        m = path[t]
        if m < M:
            supported[t] = dist[t, m] <= NP.gate
    from scipy.ndimage import maximum_filter1d
    emit = maximum_filter1d(supported.astype(np.uint8), 2 * NP.emit_win + 1).astype(bool) & (path < M)
    for t in range(T):
        m = path[t]
        if m < M and emit[t]:
            p = preds[m, t].copy()
            kp, conf = meas[t]
            if len(kp):
                d = np.linalg.norm(kp[:, :, :2] - p[None], axis=2).mean(1)
                j = int(np.argmin(d))
                if d[j] <= NP.snap:
                    p = kp[j, :, :2].copy()
            out[t] = p
    return out, path, emit
