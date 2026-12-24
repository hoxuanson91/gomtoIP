/* Gom Tờ – DocDetect: tìm 4 góc tờ giấy trong ảnh chụp.  Bản quyền © Hồ Xuân Sơn / 1991 / Huế.
   Pure JavaScript (no OpenCV needed), so it behaves the same on iPhone, Android and desktop.

   find(rgba,w,h,opts)    -> {q:[[x,y]x4 TL,TR,BR,BL], score} | null      (work on a ~480 px image)
     1. luminance + chroma, light blur, Sobel gradient, thin to edge pixels
     2. Hough transform where every edge pixel votes only near its own gradient direction
     3. every pair of "parallel" lines x every pair of "crossing" lines -> candidate quad
        (image borders are candidates too: sheet partly outside the frame)
     4. each quad is scored on the picture itself: along every side the gradient must be strong,
        point across the side, and be a STEP (inside differs from outside). A table border printed
        on the sheet is a thin line with paper on both sides -> no step -> rejected.
   refine(rgba,w,h,q)     -> q   (work on a big image: ~1600 px)
        every side is re-fitted to the real edge with sub-pixel search + robust line fit;
        corners = intersections of the fitted lines, so a dog-eared or covered corner still lands
        where the sheet's corner really is. */
(function (G) {
  'use strict';
  const DEG = Math.PI / 180;

  function channels(d, w, h) {
    const N = w * h, L = new Float32Array(N), C = new Float32Array(N);
    for (let i = 0, j = 0; i < N; i++, j += 4) {
      const r = d[j], g = d[j + 1], b = d[j + 2];
      L[i] = 0.299 * r + 0.587 * g + 0.114 * b;
      C[i] = Math.max(r, g, b) - Math.min(r, g, b);
    }
    return { L, C };
  }
  function blur(a, w, h, passes) {          // separable [1 2 1]/4
    let s = a, t = new Float32Array(a.length);
    for (let p = 0; p < passes; p++) {
      for (let y = 0; y < h; y++) { const o = y * w; t[o] = (3 * s[o] + s[o + 1]) / 4; for (let x = 1; x < w - 1; x++) t[o + x] = (s[o + x - 1] + 2 * s[o + x] + s[o + x + 1]) / 4; t[o + w - 1] = (s[o + w - 2] + 3 * s[o + w - 1]) / 4; }
      const u = new Float32Array(a.length);
      for (let x = 0; x < w; x++) { u[x] = (3 * t[x] + t[w + x]) / 4; for (let y = 1; y < h - 1; y++) { const i = y * w + x; u[i] = (t[i - w] + 2 * t[i] + t[i + w]) / 4; } const l = (h - 1) * w + x; u[l] = (t[l - w] + 3 * t[l]) / 4; }
      s = u;
    }
    return s;
  }
  function gradient(L, C, w, h) {
    const N = w * h, gx = new Float32Array(N), gy = new Float32Array(N), mag = new Float32Array(N);
    for (let y = 1; y < h - 1; y++) for (let x = 1; x < w - 1; x++) {
      const i = y * w + x;
      let ax = L[i - w + 1] + 2 * L[i + 1] + L[i + w + 1] - L[i - w - 1] - 2 * L[i - 1] - L[i + w - 1];
      let ay = L[i + w - 1] + 2 * L[i + w] + L[i + w + 1] - L[i - w - 1] - 2 * L[i - w] - L[i - w + 1];
      const bx = 1.6 * (C[i - w + 1] + 2 * C[i + 1] + C[i + w + 1] - C[i - w - 1] - 2 * C[i - 1] - C[i + w - 1]);
      const by = 1.6 * (C[i + w - 1] + 2 * C[i + w] + C[i + w + 1] - C[i - w - 1] - 2 * C[i - w] - C[i - w + 1]);
      if (bx * bx + by * by > ax * ax + ay * ay) { ax = bx; ay = by; }
      gx[i] = ax; gy[i] = ay; mag[i] = Math.sqrt(ax * ax + ay * ay) / 4;
    }
    return { gx, gy, mag };
  }
  function percentile(a, p) {
    const hist = new Uint32Array(1024); let n = 0;
    for (let i = 0; i < a.length; i++) { const v = a[i]; if (v > 0) { hist[Math.min(1023, v * 4 | 0)]++; n++; } }
    let t = n * p, s = 0; for (let i = 0; i < 1024; i++) { s += hist[i]; if (s >= t) return i / 4; } return 255;
  }
  function prepare(d, w, h) {
    const ch = channels(d, w, h);
    const L = blur(ch.L, w, h, 2), C = blur(ch.C, w, h, 2);
    const g = gradient(L, C, w, h);
    return { w, h, L, C, gx: g.gx, gy: g.gy, mag: g.mag, tEdge: Math.max(3.5, percentile(g.mag, 0.80)) };
  }

  /* ---------- Hough with gradient-direction voting ---------- */
  function houghLines(P, maxLines) {
    const { w, h, gx, gy, mag } = P, D = Math.ceil(Math.hypot(w, h)), NT = 180, NR = 2 * D + 1;
    const acc = new Float32Array(NT * NR), cs = new Float32Array(NT), sn = new Float32Array(NT);
    for (let t = 0; t < NT; t++) { cs[t] = Math.cos(t * DEG); sn[t] = Math.sin(t * DEG); }
    const T = P.tEdge;
    for (let y = 2; y < h - 2; y++) for (let x = 2; x < w - 2; x++) {
      const i = y * w + x, m = mag[i]; if (m < T) continue;
      const ux = gx[i] / (4 * m), uy = gy[i] / (4 * m);
      // non-maximum suppression across the edge: keep the ridge only
      const m1 = mag[Math.round(y + uy) * w + Math.round(x + ux)], m2 = mag[Math.round(y - uy) * w + Math.round(x - ux)];
      if (m < m1 || m < m2) continue;
      let th = Math.atan2(uy, ux) / DEG; if (th < 0) th += 180; if (th >= 180) th -= 180;
      const wv = Math.min(m, 4 * T);
      for (let dt = -3; dt <= 3; dt++) {
        let t = Math.round(th) + dt; if (t < 0) t += 180; else if (t >= 180) t -= 180;
        const r = Math.round(x * cs[t] + y * sn[t]) + D;
        acc[t * NR + r] += wv * (1 - Math.abs(dt) * 0.12);
      }
    }
    // peaks: local maxima in a (±4°, ±5 px) window (theta wraps with rho mirrored)
    const cand = [];
    let amax = 0; for (let i = 0; i < acc.length; i++) if (acc[i] > amax) amax = acc[i];
    const floor = amax * 0.08;
    for (let t = 0; t < NT; t++) for (let r = 2; r < NR - 2; r++) {
      const v = acc[t * NR + r]; if (v < floor) continue;
      let peak = true;
      for (let dt = -4; dt <= 4 && peak; dt++) {
        let tt = t + dt, rr0 = r; if (tt < 0) { tt += 180; rr0 = 2 * D - r; } else if (tt >= 180) { tt -= 180; rr0 = 2 * D - r; }
        for (let dr = -5; dr <= 5; dr++) { if (!dt && !dr) continue; const rr = rr0 + dr; if (rr < 0 || rr >= NR) continue; const u = acc[tt * NR + rr]; if (u > v || (u === v && (dt < 0 || (dt === 0 && dr < 0)))) { peak = false; break; } }
      }
      if (peak) cand.push({ t: t * DEG, r: r - D, v });
    }
    cand.sort((a, b) => b.v - a.v);
    return cand.slice(0, maxLines);
  }

  /* ---------- geometry ---------- */
  function lineOf(t, r) { return { a: Math.cos(t), b: Math.sin(t), c: -r }; }   // a x + b y + c = 0
  function lineThrough(p, q) { const dx = q[0] - p[0], dy = q[1] - p[1], l = Math.hypot(dx, dy) || 1; const a = -dy / l, b = dx / l; return { a, b, c: -(a * p[0] + b * p[1]) }; }
  function inter(l1, l2) { const d = l1.a * l2.b - l2.a * l1.b; if (Math.abs(d) < 1e-6) return null; return [(l1.b * l2.c - l2.b * l1.c) / d, (l2.a * l1.c - l1.a * l2.c) / d]; }
  function area(q) { let s = 0; for (let i = 0; i < 4; i++) { const p = q[i], n = q[(i + 1) % 4]; s += p[0] * n[1] - n[0] * p[1]; } return Math.abs(s) / 2; }
  function convex(q) { let sg = 0; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4], c = q[(i + 2) % 4]; const z = (b[0] - a[0]) * (c[1] - b[1]) - (b[1] - a[1]) * (c[0] - b[0]); if (Math.abs(z) < 1e-9) return false; const s = Math.sign(z); if (!sg) sg = s; else if (s !== sg) return false; } return true; }
  function order(q) {
    const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4;
    const s = q.slice().sort((a, b) => Math.atan2(a[1] - cy, a[0] - cx) - Math.atan2(b[1] - cy, b[0] - cx));
    let t = 0; for (let i = 1; i < 4; i++) if (s[i][0] + s[i][1] < s[t][0] + s[t][1]) t = i;
    return [0, 1, 2, 3].map(i => s[(t + i) % 4]);
  }
  function inQuad(q, p) { let sg = 0; for (let i = 0; i < 4; i++) { const a = q[i], b = q[(i + 1) % 4]; const z = (b[0] - a[0]) * (p[1] - a[1]) - (b[1] - a[1]) * (p[0] - a[0]); const s = Math.sign(z); if (!s) continue; if (!sg) sg = s; else if (s !== sg) return false; } return true; }
  function angles(q) { let worst = 0; for (let i = 0; i < 4; i++) { const p = q[(i + 3) % 4], c = q[i], n = q[(i + 1) % 4]; const v1x = p[0] - c[0], v1y = p[1] - c[1], v2x = n[0] - c[0], v2y = n[1] - c[1]; const an = Math.acos(Math.max(-1, Math.min(1, (v1x * v2x + v1y * v2y) / ((Math.hypot(v1x, v1y) * Math.hypot(v2x, v2y)) || 1)))) / DEG; if (an < 38 || an > 142) return -1; worst = Math.max(worst, Math.abs(90 - an)); } return worst; }
  const bil = (A, w, h, x, y) => { if (x < 0 || y < 0 || x > w - 1.001 || y > h - 1.001) return NaN; const x0 = x | 0, y0 = y | 0, fx = x - x0, fy = y - y0, i = y0 * w + x0; return (A[i] * (1 - fx) + A[i + 1] * fx) * (1 - fy) + (A[i + w] * (1 - fx) + A[i + w + 1] * fx) * fy; };

  /* ---------- score one candidate on the image ---------- */
  /* Every candidate is measured on the image (features below), then a small logistic model trained on
     520 synthetic phone photos (white desk, keyboard clutter, sheets underneath, tables printed on the page,
     dog-ears, fingers, shadows, blur) turns the measurements into a score. */
  function measure(P, q, cheap) {
    const { w, h, gx, gy, L, C, tEdge } = P;
    const A = area(q), frac = A / (w * h);
    if (frac < 0.1 || frac > 0.985 || !convex(q)) return null;
    const worst = angles(q); if (worst < 0) return null;
    const mX = -0.12 * w, mY = -0.12 * h;
    for (const p of q) if (p[0] < mX || p[1] < mY || p[0] > w - mX || p[1] > h - mY) return null;
    const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4;
    const sup = [], step = [], cstep = [], cons = [], ext = [0, 0, 0, 0], inM = [], outM = [], inC = [];
    let borderSides = 0;
    const off = Math.max(2.5, Math.min(w, h) * 0.008);
    const md = v => { if (!v.length) return 0; v.sort((p, q) => p - q); return v[v.length >> 1]; };
    for (let s = 0; s < 4; s++) {
      const a = q[s], b = q[(s + 1) % 4], len = Math.hypot(b[0] - a[0], b[1] - a[1]);
      let nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
      if ((a[0] + b[0]) / 2 * nx + (a[1] + b[1]) / 2 * ny - (cx * nx + cy * ny) < 0) { nx = -nx; ny = -ny; }   // outward
      const n = Math.max(14, Math.min(64, Math.round(len / 4)));
      let inside = 0, hit = 0, pos = 0; const aLi = [], aLo = [], aCi = [], aCo = [];
      for (let k = 0; k < n; k++) {
        const t = 0.07 + 0.86 * k / (n - 1), x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
        if (x < 3 || y < 3 || x > w - 4 || y > h - 4) continue;
        inside++;
        let best = 0;
        for (let o = -2; o <= 2; o++) { const i = Math.round(y + ny * o) * w + Math.round(x + nx * o); const e = Math.abs(gx[i] * nx + gy[i] * ny) / 4; if (e > best) best = e; }
        if (best > tEdge * 0.75) hit++;
        if (cheap) continue;
        // bands 2..4 x off on each side: a step edge keeps the difference, a printed line does not
        let li = 0, lo = 0, ci = 0, co = 0, ok = 1;
        for (let f = 2; f <= 4; f++) { const o = off * f; const v1 = bil(L, w, h, x - nx * o, y - ny * o), v2 = bil(L, w, h, x + nx * o, y + ny * o); if (v1 !== v1 || v2 !== v2) { ok = 0; break; } li += v1 / 3; lo += v2 / 3; ci += bil(C, w, h, x - nx * o, y - ny * o) / 3; co += bil(C, w, h, x + nx * o, y + ny * o) / 3; }
        if (ok) { aLi.push(li); aLo.push(lo); aCi.push(ci); aCo.push(co); if (li > lo) pos++; }
      }
      // does this edge carry on past its corners? then that corner is not where the sheet ends
      for (let e = 0; e < 2; e++) {
        const P0 = e ? b : a, dx = (e ? 1 : -1) * (b[0] - a[0]) / len, dy = (e ? 1 : -1) * (b[1] - a[1]) / len;
        let tot = 0, eh = 0;
        for (let k = 0; k < 10; k++) {
          const dist = len * (0.035 + 0.012 * k), x = P0[0] + dx * dist, y = P0[1] + dy * dist;
          if (x < 3 || y < 3 || x > w - 4 || y > h - 4) continue; tot++;
          let best = 0; for (let o = -2; o <= 2; o++) { const i = Math.round(y + ny * o) * w + Math.round(x + nx * o); const ev = Math.abs(gx[i] * nx + gy[i] * ny) / 4; if (ev > best) best = ev; }
          if (best > tEdge * 0.75) eh++;
        }
        const f = tot >= 5 ? eh / tot : 0, c = e ? (s + 1) % 4 : s; ext[c] = Math.max(ext[c], f);
      }
      if (inside < n * 0.4) { borderSides++; sup.push(0.5); step.push(0.3); cstep.push(0.2); cons.push(0.7); continue; }   // side along/outside the frame
      sup.push(hit / inside);
      if (cheap) continue;
      const mi = md(aLi), mo = md(aLo);
      step.push(Math.min(1, Math.abs(mi - mo) / 30)); cstep.push(Math.min(1, Math.abs(md(aCi) - md(aCo)) / 25));
      cons.push(aLi.length ? Math.max(pos, aLi.length - pos) / aLi.length : 0.5);
      inM.push(mi); outM.push(mo); inC.push(md(aCi));
    }
    if (borderSides > 2) return null;
    const asc = v => v.slice().sort((p, q) => p - q);
    if (cheap) { let mean = 0, min = 1; for (const v of sup) { mean += v / 4; if (v < min) min = v; } let sc = mean * Math.pow(min, 0.8); for (const f of ext) sc *= 1 - 0.5 * Math.max(0, f - 0.15); return { score: sc }; }
    const sA = (Math.hypot(q[1][0] - q[0][0], q[1][1] - q[0][1]) + Math.hypot(q[2][0] - q[3][0], q[2][1] - q[3][1])) / 2;
    const sB = (Math.hypot(q[3][0] - q[0][0], q[3][1] - q[0][1]) + Math.hypot(q[2][0] - q[1][0], q[2][1] - q[1][1])) / 2;
    const r = Math.max(sA, sB) / Math.max(1, Math.min(sA, sB));
    const mean = v => v.length ? v.reduce((a, b) => a + b, 0) / v.length : 0;
    const F = [].concat(asc(sup), asc(step), asc(cstep), asc(cons), asc(ext), [
      frac, worst / 90, borderSides / 2,
      Math.exp(-(((r - 1.414) / 0.09) ** 2)), Math.exp(-(((r - 1.294) / 0.06) ** 2)), Math.exp(-(((r - 1.585) / 0.07) ** 2)), Math.min(3, r) / 3,
      mean(inM) / 255, mean(outM) / 255, (mean(inM) - mean(outM)) / 60, mean(inC) / 60,
      inM.length ? (Math.max(...inM) - Math.min(...inM)) / 60 : 0]);
    return { F };
  }
  function scoreQuad(P, q, opt, cheap) {
    const m = measure(P, q, cheap); if (!m) return null; if (cheap) return m.score;
    let z = MODEL_B; for (let i = 0; i < m.F.length; i++) z += MODEL_W[i] * m.F[i];
    let s = 1 / (1 + Math.exp(-z));
    if (opt && opt.prior) { const d = Math.max(...q.map((p, i) => Math.hypot(p[0] - opt.prior[i][0], p[1] - opt.prior[i][1]))) / Math.hypot(w0(P), h0(P)); if (d < 0.05) s = Math.min(1, s * 1.15); }
    return s;
  }
  const w0 = P => P.w, h0 = P => P.h;
  let MODEL_W = [0.75644, 4.92061, 6.84449, 4.15683, 1.00884, -0.32637, 0.49756, -0.34269, 12.23919, 0.1216, 7.4005, -9.39106, 0.88583, 1.52171, 1.38801, 0.89795, 1.88728, 4.23014, -0.70087, -2.53712, -2.47485, -12.7071, -7.05349, 4.12661, -1.53098, 4.54545, 2.25288, 0.19065, 0.26368, -0.31037, -1.38696, -0.38807], MODEL_B = -20.76361;
  function setModel(W, B) { MODEL_W = W; MODEL_B = B; }

  function find(rgba, w, h, opt) {
    opt = opt || {};
    const P = prepare(rgba, w, h);
    const lines = houghLines(P, opt.maxLines || 40).map(l => Object.assign(lineOf(l.t, l.r), { t: l.t, v: l.v }));
    const B = [{ a: 1, b: 0, c: 0, t: 0, border: 1 }, { a: 1, b: 0, c: -(w - 1), t: 0, border: 1 }, { a: 0, b: 1, c: 0, t: Math.PI / 2, border: 1 }, { a: 0, b: 1, c: -(h - 1), t: Math.PI / 2, border: 1 }];
    const all = lines.concat(B);
    const angd = (p, q) => { let d = Math.abs(p.t - q.t) % Math.PI; return Math.min(d, Math.PI - d); };
    const pairs = [];
    for (let i = 0; i < all.length; i++) for (let j = i + 1; j < all.length; j++) {
      if (all[i].border && all[j].border) continue;
      if (angd(all[i], all[j]) < 32 * DEG) pairs.push([all[i], all[j]]);
    }
    const cands = [];
    for (let i = 0; i < pairs.length; i++) for (let j = i + 1; j < pairs.length; j++) {
      const [a1, a2] = pairs[i], [b1, b2] = pairs[j];
      if (a1 === b1 || a1 === b2 || a2 === b1 || a2 === b2) continue;
      if (angd(a1, b1) < 50 * DEG || angd(a1, b2) < 50 * DEG || angd(a2, b1) < 50 * DEG || angd(a2, b2) < 50 * DEG) continue;
      const nb = (a1.border | 0) + (a2.border | 0) + (b1.border | 0) + (b2.border | 0); if (nb > 2) continue;
      const p1 = inter(a1, b1), p2 = inter(b1, a2), p3 = inter(a2, b2), p4 = inter(b2, a1);
      if (!p1 || !p2 || !p3 || !p4) continue;
      const qd = [p1, p2, p3, p4]; qd.border = nb; cands.push(qd);
    }
    if (opt.extra) for (const q of opt.extra) if (q) cands.push(q.map(p => [p[0], p[1]]));
    const scored = [];
    // stage 1: cheap (edge support + fake-corner test) for all; stage 2: full test for the best 60
    const pre = [];
    for (const c of cands) { const s = scoreQuad(P, c, opt, true); if (s) pre.push({ c, s }); }
    pre.sort((a, b) => b.s - a.s);
    for (const o of pre.slice(0, opt.keep || 60)) { const s = scoreQuad(P, o.c, opt); if (s) scored.push({ c: o.c, s, border: o.c.border || 0 }); }
    scored.sort((a, b) => b.s - a.s);
    let bestO = scored[0] || null, best = bestO && bestO.c, bestS = bestO ? bestO.s : 0; if (best) best.border = bestO.border;
    if (opt.debugOut) { opt.debugOut.cands = cands; opt.debugOut.scored = scored; }
    if (!best || bestS < (opt.minScore || 0.05)) return null;
    const q = order(best);
    // whole frame = nothing found
    if (q.every((p, i) => Math.abs(p[0] - [0, w, w, 0][i]) < w * 0.02 && Math.abs(p[1] - [0, 0, h, h][i]) < h * 0.02)) return null;
    return { q, score: bestS };
  }

  /* ---------- refine on a big image: sub-pixel edge search + robust line fit per side ---------- */
  function refine(rgba, w, h, q0, opt) {
    opt = opt || {};
    const N = w * h, Lr = new Float32Array(N);
    for (let i = 0, j = 0; i < N; i++, j += 4) Lr[i] = 0.299 * rgba[j] + 0.587 * rgba[j + 1] + 0.114 * rgba[j + 2];
    const L = blur(Lr, w, h, 1), diag = Math.hypot(w, h);
    let q = order(q0.map(p => [p[0], p[1]]));
    const passes = [Math.max(8, diag * 0.022), Math.max(3, diag * 0.005)];
    for (const R of passes) {
      const cx = (q[0][0] + q[1][0] + q[2][0] + q[3][0]) / 4, cy = (q[0][1] + q[1][1] + q[2][1] + q[3][1]) / 4;
      const fitted = [];
      for (let s = 0; s < 4; s++) {
        const a = q[s], b = q[(s + 1) % 4], len = Math.hypot(b[0] - a[0], b[1] - a[1]);
        let nx = -(b[1] - a[1]) / len, ny = (b[0] - a[0]) / len;
        if ((a[0] + b[0]) / 2 * nx + (a[1] + b[1]) / 2 * ny - (cx * nx + cy * ny) < 0) { nx = -nx; ny = -ny; }
        const n = Math.max(20, Math.min(80, Math.round(len / 10))), pts = [];
        // expected polarity: majority sign of (inside - outside) along this side
        let vote = 0;
        for (let k = 0; k < n; k++) { const t = 0.05 + 0.9 * k / (n - 1), x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t; const i1 = bil(L, w, h, x - nx * R * 0.5, y - ny * R * 0.5), o1 = bil(L, w, h, x + nx * R * 0.5, y + ny * R * 0.5); if (i1 === i1 && o1 === o1) vote += Math.sign(i1 - o1); }
        const pol = vote >= 0 ? 1 : -1;
        const u = Math.max(1, diag / 400);                       // band unit (~5 px on a 2000 px image)
        const band = (x, y, o0, o1) => { let t = 0, c = 0; for (let o = o0; o <= o1; o += u * 0.5) { const v = bil(L, w, h, x + nx * o, y + ny * o); if (v === v) { t += v; c++; } } return c ? t / c : NaN; };
        for (let k = 0; k < n; k++) {
          const t = 0.05 + 0.9 * k / (n - 1), x = a[0] + (b[0] - a[0]) * t, y = a[1] + (b[1] - a[1]) * t;
          // a sheet edge is a STEP that persists: inside band vs near-outside AND far-outside band.
          // A printed line (table border) has paper again right behind it, so its far step vanishes.
          let bestS = 0, bestO = 0;
          for (let o = -R; o <= R + 1e-6; o += 0.5 * u) {
            const iN = band(x, y, o - 2.5 * u, o - 0.6 * u), oN = band(x, y, o + 0.6 * u, o + 2.5 * u), oF = band(x, y, o + 2.5 * u, o + 5 * u);
            if (iN !== iN || oN !== oN || oF !== oF) continue;
            const st = Math.min((iN - oN) * pol, (iN - oF) * pol) * Math.exp(-((o / R) ** 2) * 0.7);
            if (st > bestS) { bestS = st; bestO = o; }
          }
          if (bestS < 3) continue;
          // precise position: strongest fine derivative within +-1.2 band units of the step
          let bestD = 0, pO = bestO, dv = [];
          for (let o = bestO - 1.2 * u; o <= bestO + 1.2 * u + 1e-6; o += 0.25 * u) {
            const d = (bil(L, w, h, x + nx * (o - 0.5 * u), y + ny * (o - 0.5 * u)) - bil(L, w, h, x + nx * (o + 0.5 * u), y + ny * (o + 0.5 * u))) * pol;
            dv.push(d); if (d === d && d > bestD) { bestD = d; pO = o; }
          }
          const k0 = Math.round((pO - (bestO - 1.2 * u)) / (0.25 * u));
          if (k0 > 0 && k0 < dv.length - 1) { const l = dv[k0 - 1], c = dv[k0], r = dv[k0 + 1], den = l - 2 * c + r; if (den < 0) pO += 0.25 * u * 0.5 * (l - r) / den; }
          pts.push([x + nx * pO, y + ny * pO, bestS]);
        }
        let fl = fitLine(pts, n);
        if (fl) { // keep the coarse side if the fit wandered off (other sheet, finger, fold)
          const ang = Math.abs(Math.atan2(fl.a * ny - fl.b * nx, fl.a * nx + fl.b * ny)); const a2 = Math.min(ang, Math.PI - ang);
          const dA = Math.abs(fl.a * a[0] + fl.b * a[1] + fl.c), dB = Math.abs(fl.a * b[0] + fl.b * b[1] + fl.c);
          if (a2 > 3 * DEG || Math.max(dA, dB) > 1.05 * R) fl = null;
        }
        fitted.push(fl);
      }
      const nq = [];
      for (let s = 0; s < 4; s++) {
        const l1 = fitted[(s + 3) % 4] || lineThrough(q[(s + 3) % 4], q[s]), l2 = fitted[s] || lineThrough(q[s], q[(s + 1) % 4]);
        const p = inter(l1, l2); nq.push(p && Math.hypot(p[0] - q[s][0], p[1] - q[s][1]) < diag * 0.06 ? p : q[s]);
      }
      if (!convex(nq) || angles(nq) < 0) break;
      q = nq;
    }
    return q.map(p => [Math.max(0, Math.min(w, p[0])), Math.max(0, Math.min(h, p[1]))]);
  }
  function fitLine(pts, n) {
    if (pts.length < Math.max(8, n * 0.45)) return null;
    let use = pts;
    for (let it = 0; it < 3; it++) {
      let sw = 0, mx = 0, my = 0; for (const p of use) { sw += p[2]; mx += p[0] * p[2]; my += p[1] * p[2]; } mx /= sw; my /= sw;
      let sxx = 0, syy = 0, sxy = 0; for (const p of use) { const dx = p[0] - mx, dy = p[1] - my; sxx += p[2] * dx * dx; syy += p[2] * dy * dy; sxy += p[2] * dx * dy; }
      const th = 0.5 * Math.atan2(2 * sxy, sxx - syy), dx = Math.cos(th), dy = Math.sin(th);
      const line = { a: -dy, b: dx, c: -(-dy * mx + dx * my) };
      const res = use.map(p => Math.abs(line.a * p[0] + line.b * p[1] + line.c)).sort((a, b) => a - b);
      const med = res[res.length >> 1], tol = Math.max(1.0, 2.5 * med);
      const keep = use.filter(p => Math.abs(line.a * p[0] + line.b * p[1] + line.c) <= tol);
      if (it === 2 || keep.length === use.length || keep.length < Math.max(8, n * 0.45)) return keep.length >= Math.max(8, n * 0.45) ? line : null;
      use = keep;
    }
    return null;
  }

  G.DocDetect = { find, refine, prepare, scoreQuad, measure, order, setModel };
})(typeof window !== 'undefined' ? window : globalThis);
