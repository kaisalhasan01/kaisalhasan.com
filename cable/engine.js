/**
 * cable-engine.js - the continuous cable-routing agent "cable_cont_v4_guided" in plain JavaScript.
 *
 * One ES module, no dependencies; runs in browsers and in Node 18+.
 *
 * It is a line-by-line port of the Python bridge of github.com/kaisalhasan01 cable-routing-rl
 * (commit c2256f1):
 *
 *   tools/route_with_onnx.py     GridWorld, ContinuousCable (perception V4), ghost_route,
 *                                route_continuous, fillet                         -> sections 3-6
 *   tools/baseline_geometric.py  the classical baseline (string-pull + arc fillet) -> section 7
 *   tools/benchmark_geometry.py  pick_pairs and the route budget                   -> section 8
 *
 * Every ported function carries the Python file:line it mirrors. Python names are kept
 * (snake_case) for the ported pieces; camelCase is used for what is new here (routeSteps,
 * routeAll, isSolid, classicalRoute).
 *
 * Numerics. The Python bridge computes the world in float64 and the network in float32
 * (ONNX Runtime). This port does the same:
 *
 *   - The environment uses the same float64 operations in the same order as NumPy does
 *     (dot = (a0*b0 + a1*b1) + a2*b2, cross, Rodrigues' rotation, round-half-even), so every
 *     +, -, *, / and sqrt is bit-identical. The only functions that are not bit-identical to the
 *     Windows C runtime NumPy calls are sin, cos, atan2 and acos (section 1), which agree with
 *     it to 1 ulp.
 *   - sin, cos, atan2 and acos are implemented here (fdlibm algorithms) instead of calling
 *     Math.*: ECMAScript does not pin those down to the last bit, so two browsers could
 *     otherwise produce two different cables. With them, the engine uses only operations
 *     ECMAScript specifies exactly, so every conforming engine must produce the same bits.
 *   - Policy.act reproduces ONNX Runtime 1.23's x64 FMA3 arithmetic operation by operation
 *     (section 2), so its float32 output is bit-identical to the .onnx run on the PC the
 *     published benchmark was measured on.
 *
 * Coordinates are in cells: cell (x, y, z) is centred on the point (x, y, z).
 *
 * One route at a time per GridWorld: a route marks the cells it lays cable in. Use a second
 * GridWorld (cheap) to animate two routes at once.
 *
 * Third-party material, keep these notices with the file:
 *   - sin, cos, atan, atan2, acos follow fdlibm / FreeBSD msun (k_sin.c, k_cos.c, e_rem_pio2.c,
 *     s_atan.c, e_atan2.c, e_acos.c):
 *       Copyright (C) 1993-2004 by Sun Microsystems, Inc. All rights reserved.
 *       Developed at SunSoft, a Sun Microsystems, Inc. business.
 *       Permission to use, copy, modify, and distribute this software is freely granted,
 *       provided that this notice is preserved.
 *   - The logistic constants and the operation order of the forward pass follow ONNX Runtime's
 *     MLAS (logistic.cpp, LogisticKernelFma3.asm), Copyright (c) Microsoft Corporation, MIT License.
 *   - PythonRandom follows CPython's _randommodule.c, which is the MT19937 reference code,
 *     Copyright (C) 1997-2002 Makoto Matsumoto and Takuji Nishimura (3-clause BSD license).
 */

/** What this build was checked against (parity_test.mjs). */
export const ENGINE_INFO = Object.freeze({
  version: "1.0.0",
  reference: "cable-routing-rl @ c2256f1, tools/route_with_onnx.py, numpy 1.23.5, onnxruntime 1.23.2",
  model: "cable_cont_v4_guided, PPO, 12,000,602 steps (results/cable_cont_v4_guided/Cable.onnx)",
  weights_fingerprint: "ea39922b",   // Policy.fingerprint of cable_v4_guided_actor.f32
});

// ======================================================================================
// 1. Exact helpers and a deterministic libm
// ======================================================================================

const fround = Math.fround;

/**
 * Round half to even, as np.round and Unity's Mathf.RoundToInt do.
 * route_with_onnx.py:385 (_cell). Math.round alone rounds half up.
 */
export function rint(x) {
  const r = Math.round(x);
  return (r - x === 0.5 && r % 2 !== 0) ? r - 1 : r + 0;   // "+ 0" turns -0 into 0
}

// --- sin / cos: FreeBSD msun k_sin.c, k_cos.c, e_rem_pio2.c (medium-size arguments) -------
const S1 = -1.66666666666666324348e-01, S2 = 8.33333333332248946124e-03,
  S3 = -1.98412698298579493134e-04, S4 = 2.75573137070700676789e-06,
  S5 = -2.50507602534068634195e-08, S6 = 1.58969099521155010221e-10;
const C1 = 4.16666666666666019037e-02, C2 = -1.38888888888741095749e-03,
  C3 = 2.48015872894767294178e-05, C4 = -2.75573143513906633035e-07,
  C5 = 2.08757232129817482790e-09, C6 = -1.13596475577881948265e-11;
const INVPIO2 = 6.36619772367581382433e-01,
  PIO2_1 = 1.57079632673412561417e+00, PIO2_1T = 6.07710050650619224932e-11,
  PIO2_2 = 6.07710050630396597660e-11, PIO2_2T = 2.02226624879595063154e-21,
  PIO2_3 = 2.02226624871116645580e-21, PIO2_3T = 8.47842766036889956997e-32;
const PIO4 = 7.85398163397448278999e-01;
const TWO_M16 = 1.52587890625e-05, TWO_M49 = 1.7763568394002505e-15;
const TRIG_MAX = 1647099.0;   // ~2^20 * pi/2: the range the reduction below is valid for

function k_sin(x, y, iy) {
  const z = x * x, w = z * z;
  const r = S2 + z * (S3 + z * S4) + z * w * (S5 + z * S6);
  const v = z * x;
  return iy === 0 ? x + v * (S1 + z * r) : x - ((z * (0.5 * y - v * r) - y) - v * S1);
}

function k_cos(x, y) {
  const z = x * x;
  let w = z * z;
  const r = z * (C1 + z * (C2 + z * C3)) + (w * w) * (C4 + z * (C5 + z * C6));
  const hz = 0.5 * z;
  w = 1.0 - hz;
  return w + (((1.0 - w) - hz) + (z * r - x * y));
}

let _y0 = 0.0, _y1 = 0.0;   // remainder of the last reduction: x - n*pi/2 = _y0 + _y1

function rem_pio2(x) {
  const fn = rint(x * INVPIO2);
  let r = x - fn * PIO2_1;
  let w = fn * PIO2_1T;           // first round, good to 85 bits
  let y0 = r - w;
  const ax = Math.abs(x);
  if (Math.abs(y0) < ax * TWO_M16) {          // heavy cancellation: second round, 118 bits
    let t = r;
    w = fn * PIO2_2; r = t - w; w = fn * PIO2_2T - ((t - r) - w);
    y0 = r - w;
    if (Math.abs(y0) < ax * TWO_M49) {        // third round, 151 bits
      t = r;
      w = fn * PIO2_3; r = t - w; w = fn * PIO2_3T - ((t - r) - w);
      y0 = r - w;
    }
  }
  _y0 = y0; _y1 = (r - y0) - w;
  return fn;
}

/** sin(x), same bits in every JS engine. Error below 1 ulp. */
export function sin(x) {
  const ax = Math.abs(x);
  if (ax <= PIO4) return k_sin(x, 0.0, 0);
  if (!(ax < TRIG_MAX)) return Math.sin(x);   // far outside anything the cable uses
  switch (rem_pio2(x) & 3) {
    case 0: return k_sin(_y0, _y1, 1);
    case 1: return k_cos(_y0, _y1);
    case 2: return -k_sin(_y0, _y1, 1);
    default: return -k_cos(_y0, _y1);
  }
}

/** cos(x), same bits in every JS engine. Error below 1 ulp. */
export function cos(x) {
  const ax = Math.abs(x);
  if (ax <= PIO4) return k_cos(x, 0.0);
  if (!(ax < TRIG_MAX)) return Math.cos(x);
  switch (rem_pio2(x) & 3) {
    case 0: return k_cos(_y0, _y1);
    case 1: return -k_sin(_y0, _y1, 1);
    case 2: return -k_cos(_y0, _y1);
    default: return k_sin(_y0, _y1, 1);
  }
}

// --- atan / atan2: fdlibm s_atan.c, e_atan2.c ---------------------------------------------
const ATANHI = [4.63647609000806093515e-01, 7.85398163397448278999e-01,
  9.82793723247329054082e-01, 1.57079632679489655800e+00];
const ATANLO = [2.26987774529616870924e-17, 3.06161699786838301793e-17,
  1.39033110312309984516e-17, 6.12323399573676603587e-17];
const AT = [3.33333333333329318027e-01, -1.99999999998764832476e-01, 1.42857142725034663711e-01,
  -1.11111104054623557880e-01, 9.09088713343650656196e-02, -7.69187620504482999495e-02,
  6.66107313738753120669e-02, -5.83357013379057348645e-02, 4.97687799461593236017e-02,
  -3.65315727442169155270e-02, 1.62858201153657823623e-02];
const PI_HI = 3.1415926535897931160e+00, PI_LO = 1.2246467991473531772e-16,
  PIO2_HI = 1.57079632679489655800e+00, PIO2_LO = 6.12323399573676603587e-17;

export function atan(x) {
  if (x !== x) return x;
  const ax = Math.abs(x);
  if (ax >= 7.378697629483821e19) return x > 0 ? ATANHI[3] + ATANLO[3] : -ATANHI[3] - ATANLO[3];
  let id, t;
  if (ax < 0.4375) {
    if (ax < 1.862645149230957e-9) return x;
    id = -1; t = x;
  } else if (ax < 1.1875) {
    if (ax < 0.6875) { id = 0; t = (2.0 * ax - 1.0) / (2.0 + ax); }
    else { id = 1; t = (ax - 1.0) / (ax + 1.0); }
  } else if (ax < 2.4375) { id = 2; t = (ax - 1.5) / (1.0 + 1.5 * ax); }
  else { id = 3; t = -1.0 / ax; }
  const z = t * t, w = z * z;
  const s1 = z * (AT[0] + w * (AT[2] + w * (AT[4] + w * (AT[6] + w * (AT[8] + w * AT[10])))));
  const s2 = w * (AT[1] + w * (AT[3] + w * (AT[5] + w * (AT[7] + w * AT[9]))));
  if (id < 0) return t - t * (s1 + s2);
  const r = ATANHI[id] - ((t * (s1 + s2) - ATANLO[id]) - t);
  return x < 0 ? -r : r;
}

/** atan2(y, x), same bits in every JS engine (finite arguments). Error below 1 ulp. */
export function atan2(y, x) {
  if (x !== x || y !== y) return NaN;
  if (!Number.isFinite(x) || !Number.isFinite(y)) return Math.atan2(y, x);
  if (x === 1.0) return atan(y);
  const yneg = y < 0 || (y === 0 && 1 / y < 0), xneg = x < 0 || (x === 0 && 1 / x < 0);
  if (y === 0) return xneg ? (yneg ? -PI_HI : PI_HI) : y;
  if (x === 0) return yneg ? -PIO2_HI : PIO2_HI;
  const q = Math.abs(y / x);
  let z;
  if (q > 1.152921504606847e18) z = PIO2_HI + 0.5 * PI_LO;          // |y/x| > 2^60
  else if (xneg && q < 8.673617379884035e-19) z = 0.0;              // |y/x| < 2^-60
  else z = atan(q);
  if (!xneg) return yneg ? -z : z;
  return yneg ? (z - PI_LO) - PI_HI : PI_HI - (z - PI_LO);
}

// --- acos: fdlibm e_acos.c ----------------------------------------------------------------
const PS0 = 1.66666666666666657415e-01, PS1 = -3.25565818622400915405e-01,
  PS2 = 2.01212532134862925881e-01, PS3 = -4.00555345006794114027e-02,
  PS4 = 7.91534994289814532176e-04, PS5 = 3.47933107596021167570e-05,
  QS1 = -2.40339491173441421878e+00, QS2 = 2.02094576023350569471e+00,
  QS3 = -6.88283971605453293030e-01, QS4 = 7.70381505559019352791e-02;
const _dv = new DataView(new ArrayBuffer(8));

/** acos(x), same bits in every JS engine. Error below 1 ulp. */
export function acos(x) {
  const ax = Math.abs(x);
  if (!(ax < 1.0)) {
    if (ax === 1.0) return x > 0 ? 0.0 : PI_HI + 2.0 * PIO2_LO;
    return NaN;
  }
  if (ax < 0.5) {
    if (ax <= 6.938893903907228e-18) return PIO2_HI + PIO2_LO;
    const z = x * x;
    const p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
    const q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
    const r = p / q;
    return PIO2_HI - (x - (PIO2_LO - r * x));
  }
  if (x < 0) {
    const z = (1.0 + x) * 0.5;
    const p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
    const q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
    const s = Math.sqrt(z);
    const r = p / q;
    const w = r * s - PIO2_LO;
    return PI_HI - 2.0 * (s + w);
  }
  const z = (1.0 - x) * 0.5;
  const s = Math.sqrt(z);
  _dv.setFloat64(0, s, true); _dv.setUint32(0, 0, true);    // df = s with the low word cleared
  const df = _dv.getFloat64(0, true);
  const c = (z - df * df) / (s + df);
  const p = z * (PS0 + z * (PS1 + z * (PS2 + z * (PS3 + z * (PS4 + z * PS5)))));
  const q = 1.0 + z * (QS1 + z * (QS2 + z * (QS3 + z * QS4)));
  const r = p / q;
  const w = r * s + c;
  return 2.0 * (df + w);
}

const DEG2RAD = Math.PI / 180.0;                       // np.radians(x) is x * (pi / 180)
const radians = (deg) => deg * DEG2RAD;

// --- 3-vectors, in NumPy's operation order (checked against numpy 1.23.5) ------------------
const dot = (a, b) => (a[0] * b[0] + a[1] * b[1]) + a[2] * b[2];
const norm = (v) => Math.sqrt(dot(v, v));
const sub = (a, b) => [a[0] - b[0], a[1] - b[1], a[2] - b[2]];
const cross = (a, b) => [a[1] * b[2] - a[2] * b[1], a[2] * b[0] - a[0] * b[2], a[0] * b[1] - a[1] * b[0]];

/** route_with_onnx.py:362 */
function _unit(v) {
  const n = norm(v);
  return n > 1e-12 ? [v[0] / n, v[1] / n, v[2] / n] : v;
}

/** Rotate v about axis by angle (radians) - Unity's Quaternion.AngleAxis. route_with_onnx.py:367 */
function _rotate(v, axis, angle) {
  const k = _unit(axis);
  const c = cos(angle), s = sin(angle);
  const kxv = cross(k, v), kd = dot(k, v), omc = 1.0 - c;
  return [(v[0] * c + kxv[0] * s) + (k[0] * kd) * omc,
          (v[1] * c + kxv[1] * s) + (k[1] * kd) * omc,
          (v[2] * c + kxv[2] * s) + (k[2] * kd) * omc];
}

/** Apply the shortest rotation taking a to b, to v - Quaternion.FromToRotation. route_with_onnx.py:374 */
function _from_to(a, b, v) {
  a = _unit(a); b = _unit(b);
  const axis = cross(a, b);
  const s = norm(axis);
  if (s < 1e-9) return v;   // parallel: no rotation (antiparallel cannot happen, turns are < 90 deg)
  const angle = atan2(s, dot(a, b));
  return _rotate(v, axis, angle);
}

/** route_with_onnx.py:385 */
function _cell(p) {
  return [rint(p[0]), rint(p[1]), rint(p[2])];
}

const _UP = [0.0, 1.0, 0.0], _FORWARD = [0.0, 0.0, 1.0], _RIGHT = [1.0, 0.0, 0.0];   // :357-359

// ======================================================================================
// 2. Policy - the trained actor, float32, bit-identical to ONNX Runtime
//
//   obs[82] -> clip((obs - mean) / std, -5, 5) -> Linear 256 -> Swish -> Linear 256 -> Swish
//           -> Linear 2 -> clip(mu, -3, 3) / 3 = [yaw, pitch]
//
// That is ML-Agents' deterministic action of results/cable_cont_v4_guided/Cable.onnx. The
// arithmetic below follows what ONNX Runtime 1.23.2 executes on an x64 CPU with AVX2/FMA3
// (the benchmark PC, an i5-12400F). It was identified stage by stage against the runtime's
// intermediate tensors and then checked end to end (parity_test.mjs, section a):
//
//   Gemm     the FMA3 SGEMM kernel with one row: per output j, acc = 0;
//            acc = fma(w[j][k], x[k], acc) for k = 0..K-1 in order; then acc + bias[j].
//   Sigmoid  MlasComputeLogisticF32KernelFma3: a rational approximation evaluated with fused
//            multiply-adds on x clamped to [-18, 18], then max(0, .). Not exp().
//   Sub, Div, Mul, Clip: plain float32.
//
// A float32 fused multiply-add is emulated exactly in doubles (fma32). Float32 +, -, *, / are
// Math.fround of the double result, which is exact for those four operations.
// ======================================================================================

/** The 82 observations. route_with_onnx.py:353 */
export const CONT_OBS_V4 = 82;
const N_HID = 256, N_ACT = 2;
const POLICY_FLOATS = 82 + 82 + 256 * 82 + 256 + 256 * 256 + 256 + 2 * 256 + 2;   // 87718

// MlasLogisticConstants, onnxruntime/core/mlas/lib/logistic.cpp
const LG_A9 = fround(4.37031012579801e-11), LG_A7 = fround(1.15627324459942e-07),
  LG_A5 = fround(6.08574864600143e-05), LG_A3 = fround(8.51377133304701e-03),
  LG_A1 = fround(2.48287947061529e-01),
  LG_B10 = fround(6.10247389755681e-13), LG_B8 = fround(5.76102136993427e-09),
  LG_B6 = fround(6.29106785017040e-06), LG_B4 = fround(1.70198817374094e-03),
  LG_B2 = fround(1.16817656904453e-01), LG_B0 = fround(9.93151921023180e-01);

/** The rare half of fma32: the double sum landed exactly between two float32 values. */
function fma32_tie(p, c, s, r, d, t) {
  const bb = s - p;
  const err = (p - (s - bb)) + (c - bb);     // exact error of the double addition p + c
  if (err === 0) return r;                   // a true tie: round-half-even, as fround did
  return (err > 0) === (d > 0) ? t : r;      // past the midpoint -> the other neighbour
}

/**
 * Correctly rounded float32 a*b + c for float32 a, b, c (a fused multiply-add).
 * a*b is exact in a double (24 + 24 bits). The double sum can be inexact, but rounding it to
 * float32 can only go wrong when it lands exactly half-way between two float32 values; then
 * the exact error of the addition says which side the true value is on.
 */
export function fma32(a, b, c) {
  const p = a * b;
  const s = p + c;
  const r = fround(s);
  const d = s - r;                 // exact
  if (d === 0) return r;           // the double sum is itself a float32
  const t = s + d;                 // r mirrored through s; a float32 only if s is a midpoint
  return fround(t) === t ? fma32_tie(p, c, s, r, d, t) : r;
}

/** MlasComputeLogisticF32KernelFma3 for one element. */
function logistic32(x) {
  x = x < -18.0 ? -18.0 : x;
  x = x > 18.0 ? 18.0 : x;
  const x2 = fround(x * x);
  let p = fma32(x2, LG_A9, LG_A7);
  p = fma32(x2, p, LG_A5);
  p = fma32(x2, p, LG_A3);
  p = fma32(x2, p, LG_A1);
  let q = fma32(x2, LG_B10, LG_B8);
  q = fma32(x2, q, LG_B6);
  q = fma32(x2, q, LG_B4);
  q = fma32(x2, q, LG_B2);
  q = fma32(x2, q, LG_B0);
  p = fround(x * p);
  const r = fround(fround(p / q) + 0.5);
  return r < 0 ? 0 : r;
}

/** One link of a float32 FMA chain: correctly rounded float32 of p + c, p an exact double product. */
function fma_add(p, c) {
  const s = p + c;
  const r = fround(s);
  const d = s - r;
  if (d === 0) return r;
  const t = s + d;
  return fround(t) === t ? fma32_tie(p, c, s, r, d, t) : r;
}

/**
 * out[j] = float32(fma-chain_k(W[j][k], x[k]) + b[j]).
 * Four outputs are advanced side by side only so the CPU can overlap their four independent
 * chains; each output still sees exactly the operations above, in the same order.
 */
function gemm32(W, b, x, K, N, out) {
  let j = 0;
  for (; j + 4 <= N; j += 4) {
    const o0 = j * K, o1 = o0 + K, o2 = o1 + K, o3 = o2 + K;
    let a0 = 0, a1 = 0, a2 = 0, a3 = 0;
    for (let k = 0; k < K; k++) {
      const xk = x[k];
      a0 = fma_add(W[o0 + k] * xk, a0);
      a1 = fma_add(W[o1 + k] * xk, a1);
      a2 = fma_add(W[o2 + k] * xk, a2);
      a3 = fma_add(W[o3 + k] * xk, a3);
    }
    out[j] = fround(a0 + b[j]);
    out[j + 1] = fround(a1 + b[j + 1]);
    out[j + 2] = fround(a2 + b[j + 2]);
    out[j + 3] = fround(a3 + b[j + 3]);
  }
  for (; j < N; j++) {
    const o = j * K;
    let acc = 0;
    for (let k = 0; k < K; k++) acc = fma_add(W[o + k] * x[k], acc);
    out[j] = fround(acc + b[j]);
  }
}

export class Policy {
  /**
   * @param {ArrayBuffer|ArrayBufferView} buffer  cable_v4_guided_actor.f32: little-endian
   *   float32, in this order: mean[82], std[82], l0.weight[256x82 row-major], l0.bias[256],
   *   l1.weight[256x256], l1.bias[256], mu.weight[2x256], mu.bias[2].
   */
  constructor(buffer) {
    const view = ArrayBuffer.isView(buffer)
      ? new DataView(buffer.buffer, buffer.byteOffset, buffer.byteLength)
      : new DataView(buffer);
    if (view.byteLength !== POLICY_FLOATS * 4) {
      throw new RangeError(`Policy: expected ${POLICY_FLOATS * 4} bytes of float32 weights, got ${view.byteLength}`);
    }
    let o = 0;
    const take = (n) => {
      const a = new Float32Array(n);
      for (let i = 0; i < n; i++, o += 4) a[i] = view.getFloat32(o, true);
      return a;
    };
    this.mean = take(82); this.std = take(82);
    this.w0 = take(256 * 82); this.b0 = take(256);
    this.w1 = take(256 * 256); this.b1 = take(256);
    this.w2 = take(2 * 256); this.b2 = take(2);
    /** FNV-1a (32 bit) of the weight bytes, to tell a damaged download from the real file. */
    let h = 0x811c9dc5;
    for (let i = 0; i < view.byteLength; i++) h = Math.imul(h ^ view.getUint8(i), 0x01000193);
    this.fingerprint = (h >>> 0).toString(16).padStart(8, "0");
    this._x = new Float64Array(82);
    this._h0 = new Float64Array(N_HID);
    this._h1 = new Float64Array(N_HID);
    this._y = new Float64Array(N_ACT);
  }

  /**
   * The deterministic action for one observation.
   * @param {Float32Array|number[]} obs  82 values (rounded to float32 if they are not already)
   * @returns {[number, number]} [yaw, pitch], each in [-1, 1]
   */
  act(obs) {
    const x = this._x, h0 = this._h0, h1 = this._h1, y = this._y;
    const mean = this.mean, std = this.std;
    for (let i = 0; i < 82; i++) {
      const v = fround(fround(fround(obs[i]) - mean[i]) / std[i]);
      x[i] = v < -5.0 ? -5.0 : (v > 5.0 ? 5.0 : v);
    }
    gemm32(this.w0, this.b0, x, 82, N_HID, h0);
    for (let j = 0; j < N_HID; j++) h0[j] = fround(h0[j] * logistic32(h0[j]));     // Swish
    gemm32(this.w1, this.b1, h0, N_HID, N_HID, h1);
    for (let j = 0; j < N_HID; j++) h1[j] = fround(h1[j] * logistic32(h1[j]));
    gemm32(this.w2, this.b2, h1, N_HID, N_ACT, y);
    const a0 = y[0] < -3.0 ? -3.0 : (y[0] > 3.0 ? 3.0 : y[0]);
    const a1 = y[1] < -3.0 ? -3.0 : (y[1] > 3.0 ? 3.0 : y[1]);
    return [fround(a0 / 3.0), fround(a1 / 3.0)];
  }
}

// ======================================================================================
// 3. GridWorld - mirrors CableGridEnv, single-cable case. route_with_onnx.py:57
// ======================================================================================

/** The 6 axis directions - MUST match CableGridEnv.Directions order. route_with_onnx.py:51 */
export const DIRS = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
const DX = [1, -1, 0, 0, 0, 0], DY = [0, 0, 1, -1, 0, 0], DZ = [0, 0, 0, 0, 1, -1];

export class GridWorld {
  /**
   * @param {{grid_size:number[], obstacles?:{min:number[], size:number[]}[]}} layout
   *   the same layout object the Python takes. route_with_onnx.py:58
   */
  constructor(layout) {
    const [gx, gy, gz] = layout.grid_size;
    this.size = [gx, gy, gz];
    this.gx = gx; this.gy = gy; this.gz = gz;
    this.n = gx * gy * gz;
    /** 1 where a cell is geometry (Python: world.obstacles). Index (x*gy + y)*gz + z. */
    this.obstacles = new Uint8Array(this.n);
    /** 1 where cable has been laid (Python: world.cables) - occupied on enter. */
    this.cables = new Uint8Array(this.n);
    // coordinates of every cell index, so the searches below never divide
    this._cx = new Int16Array(this.n); this._cy = new Int16Array(this.n); this._cz = new Int16Array(this.n);
    for (let x = 0, i = 0; x < gx; x++)
      for (let y = 0; y < gy; y++)
        for (let z = 0; z < gz; z++, i++) { this._cx[i] = x; this._cy[i] = y; this._cz[i] = z; }
    for (const box of layout.obstacles || []) {
      const [mx, my, mz] = box.min, [dx, dy, dz] = box.size;
      for (let x = Math.max(0, mx); x < Math.min(gx, mx + dx); x++)
        for (let y = Math.max(0, my); y < Math.min(gy, my + dy); y++)
          for (let z = Math.max(0, mz); z < Math.min(gz, mz + dz); z++)
            this.obstacles[(x * gy + y) * gz + z] = 1;
    }
  }

  index(c) { return (c[0] * this.gy + c[1]) * this.gz + c[2]; }

  cell_of(i) { return [this._cx[i], this._cy[i], this._cz[i]]; }

  /** Geometry only, for rendering: true if (x, y, z) is an obstacle cell; false outside the grid. */
  isSolid(x, y, z) {
    return x >= 0 && y >= 0 && z >= 0 && x < this.gx && y < this.gy && z < this.gz
      && this.obstacles[(x * this.gy + y) * this.gz + z] === 1;
  }

  /** Python: world.cables = set(). */
  clear_cables() { this.cables.fill(0); }

  /** route_with_onnx.py:109 */
  in_bounds(c) {
    return c[0] >= 0 && c[1] >= 0 && c[2] >= 0 && c[0] < this.gx && c[1] < this.gy && c[2] < this.gz;
  }

  /** Blocked by geometry alone - bounds and obstacles - ignoring laid cable. route_with_onnx.py:70 */
  static_blocked(c) {
    return !this.in_bounds(c) || this.obstacles[this.index(c)] === 1;
  }

  /** route_with_onnx.py:112 */
  blocked(c) {
    if (!this.in_bounds(c)) return true;
    const i = this.index(c);
    return this.obstacles[i] === 1 || this.cables[i] === 1;
  }

  /** Free cells in numpy.argwhere(~grid) order (x, then y, then z). */
  free_cells() {
    const out = [];
    for (let i = 0; i < this.n; i++) if (this.obstacles[i] === 0) out.push(this.cell_of(i));
    return out;
  }

  /**
   * Steps from every cell to the goal over static geometry. route_with_onnx.py:74
   * @returns {Int32Array} indexed like `obstacles`; -1 = unreachable (Python: key missing).
   */
  distance_field(goal) {
    this._require(goal, "goal");
    const { gx, gy, gz } = this;
    const field = new Int32Array(this.n).fill(-1);
    const queue = new Int32Array(this.n);
    let head = 0, tail = 0;
    const g = this.index(goal);
    field[g] = 0; queue[tail++] = g;
    while (head < tail) {
      const cur = queue[head++];
      const nd = field[cur] + 1;
      const x = this._cx[cur], y = this._cy[cur], z = this._cz[cur];
      for (let d = 0; d < 6; d++) {
        const nx = x + DX[d], ny = y + DY[d], nz = z + DZ[d];
        if (nx < 0 || ny < 0 || nz < 0 || nx >= gx || ny >= gy || nz >= gz) continue;
        const ni = (nx * gy + ny) * gz + nz;
        if (field[ni] !== -1 || this.obstacles[ni] === 1) continue;
        field[ni] = nd; queue[tail++] = ni;
      }
    }
    return field;
  }

  /**
   * Shortest path length ignoring cables; with min_straight > 0 over states of
   * (cell, heading, cells-since-turn). -1 if unreachable. route_with_onnx.py:115
   */
  bfs_optimal(start, goal, min_straight = 0) {
    this._require(start, "start"); this._require(goal, "goal");
    const { gx, gy, gz } = this;
    const s = this.index(start), g = this.index(goal);
    if (s === g) return 0;
    if (min_straight <= 0) {
      const dist = new Int32Array(this.n).fill(-1);
      const queue = new Int32Array(this.n);
      let head = 0, tail = 0;
      dist[s] = 0; queue[tail++] = s;
      while (head < tail) {
        const cur = queue[head++];
        const x = this._cx[cur], y = this._cy[cur], z = this._cz[cur];
        for (let d = 0; d < 6; d++) {
          const nx = x + DX[d], ny = y + DY[d], nz = z + DZ[d];
          if (nx < 0 || ny < 0 || nz < 0 || nx >= gx || ny >= gy || nz >= gz) continue;
          const ni = (nx * gy + ny) * gz + nz;
          if (ni === g) return dist[cur] + 1;
          if (dist[ni] !== -1 || this.obstacles[ni] === 1) continue;
          dist[ni] = dist[cur] + 1; queue[tail++] = ni;
        }
      }
      return -1;
    }
    // The first move is unconstrained, so seed every heading as free to turn.
    const ms = min_straight, R = ms + 1, nst = this.n * 6 * R;
    const cx = this._cx, cy = this._cy, cz = this._cz;
    const seen = new Uint8Array(nst);
    const q_cell = new Int32Array(nst), q_dist = new Int32Array(nst);
    const q_head = new Uint8Array(nst), q_run = new Uint8Array(nst);
    let head = 0, tail = 0;
    for (let h = 0; h < 6; h++) {
      seen[(s * 6 + h) * R + ms] = 1;
      q_cell[tail] = s; q_head[tail] = h; q_run[tail] = ms; q_dist[tail] = 0; tail++;
    }
    while (head < tail) {
      const cell = q_cell[head], heading = q_head[head], run = q_run[head], dist = q_dist[head];
      head++;
      const x = cx[cell], y = cy[cell], z = cz[cell];
      for (let i = 0; i < 6; i++) {
        const is_turn = i !== heading;
        if (is_turn && run < ms) continue;
        if (i === (heading ^ 1)) continue;               // a reversal
        const nx = x + DX[i], ny = y + DY[i], nz = z + DZ[i];
        if (nx < 0 || ny < 0 || nz < 0 || nx >= gx || ny >= gy || nz >= gz) continue;
        const ni = (nx * gy + ny) * gz + nz;
        if (ni === g) return dist + 1;
        if (this.obstacles[ni] === 1) continue;
        const run_next = is_turn ? 0 : Math.min(run + 1, ms);
        const ns = (ni * 6 + i) * R + run_next;
        if (seen[ns] === 0) {
          seen[ns] = 1;
          q_cell[tail] = ni; q_head[tail] = i; q_run[tail] = run_next; q_dist[tail] = dist + 1; tail++;
        }
      }
    }
    return -1;
  }

  /**
   * The cells of the shortest bend-feasible route - the ghost. Empty if none.
   * Same seeding (every heading at run = min_straight), same direction order, same
   * first-found-wins parents as the Python and Unity, so all three pick the same one of
   * several shortest routes. Laid cable blocks it (blocked(), not static_blocked()).
   * route_with_onnx.py:163
   */
  bfs_path(start, goal, min_straight = 0, reserved = []) {
    this._require(start, "start"); this._require(goal, "goal");
    const { gx, gy, gz } = this;
    const s = this.index(start), g = this.index(goal);
    if (s === g) return [[start[0], start[1], start[2]]];
    const ms = Math.max(0, min_straight), R = ms + 1, nst = this.n * 6 * R;
    const cx = this._cx, cy = this._cy, cz = this._cz;
    let res = null;
    for (const c of reserved) {
      if (!this.in_bounds(c)) continue;
      const i = this.index(c);
      if (i !== g) (res || (res = new Set())).add(i);
    }
    // A state is (cell, heading, cells since the last turn); its id is (cell*6 + heading)*R + run.
    const parent = new Int32Array(nst).fill(-1);
    const q_state = new Int32Array(nst), q_cell = new Int32Array(nst);
    const q_head = new Uint8Array(nst), q_run = new Uint8Array(nst);
    let head = 0, tail = 0;
    for (let h = 0; h < 6; h++) {
      const seed = (s * 6 + h) * R + ms;
      if (parent[seed] !== -1) continue;
      parent[seed] = seed;
      q_state[tail] = seed; q_cell[tail] = s; q_head[tail] = h; q_run[tail] = ms; tail++;
    }
    while (head < tail) {
      const st = q_state[head], cell = q_cell[head], heading = q_head[head], run = q_run[head];
      head++;
      const x = cx[cell], y = cy[cell], z = cz[cell];
      for (let i = 0; i < 6; i++) {
        const is_turn = i !== heading;
        if (is_turn && run < ms) continue;
        if (i === (heading ^ 1)) continue;
        const nx = x + DX[i], ny = y + DY[i], nz = z + DZ[i];
        if (nx < 0 || ny < 0 || nz < 0 || nx >= gx || ny >= gy || nz >= gz) continue;
        const ni = (nx * gy + ny) * gz + nz;
        if (ni === g) {
          const path = [];
          let cur = st;
          for (;;) {
            path.push(this.cell_of(Math.floor(cur / (6 * R))));
            const up = parent[cur];
            if (up === cur) break;
            cur = up;
          }
          path.reverse();
          path.push([goal[0], goal[1], goal[2]]);
          return path;
        }
        if (this.obstacles[ni] === 1 || this.cables[ni] === 1 || (res !== null && res.has(ni))) continue;
        const run_next = is_turn ? 0 : Math.min(run + 1, ms);
        const ns = (ni * 6 + i) * R + run_next;
        if (parent[ns] !== -1) continue;
        parent[ns] = st;
        q_state[tail] = ns; q_cell[tail] = ni; q_head[tail] = i; q_run[tail] = run_next; tail++;
      }
    }
    return [];
  }

  _require(c, name) {
    if (!(Number.isInteger(c[0]) && Number.isInteger(c[1]) && Number.isInteger(c[2])) || !this.in_bounds(c)) {
      throw new RangeError(`GridWorld: ${name} [${c}] is not a cell inside the ${this.size.join("x")} grid`);
    }
  }
}

// ======================================================================================
// 4. The ghost - the classical guide. route_with_onnx.py:655
// ======================================================================================

export const GHOST_LOOKAHEAD = 8;   // route_with_onnx.py:354
export const GHOST_SCALE = 8.0;     // route_with_onnx.py:355

/**
 * The ghost through every target, leg by leg, and each target's index on it - as
 * RoutingEpisodeManager.ComputeGhosts. Call with the start cell already laid as cable.
 * @returns {[number[][], number[]]} [cells, index of each target on the cells]
 */
export function ghost_route(world, start, targets, min_straight = 1) {
  let cells = [];
  const idx = [];
  let frm = start;
  for (const t of targets) {
    let leg = world.bfs_path(frm, t, min_straight);
    if (leg.length === 0) return [[], []];
    if (cells.length > 0) leg = leg.slice(1);
    cells = cells.concat(leg);
    idx.push(cells.length - 1);
    frm = t;
  }
  return [cells, idx];
}

// ======================================================================================
// 5. ContinuousCable - mirrors ContinuousCableAgent.cs, perception V4. route_with_onnx.py:390
//
// Each decision is a heading change (yaw, pitch in [-1, 1]) scaled by the largest turn the
// bend radius allows, followed by a fixed advance of `step` cells.
// ======================================================================================

export class ContinuousCable {
  /** route_with_onnx.py:393 (perception is always "v4" here) */
  constructor(world, start, goal, { bend_radius = 1.0, step = 0.5, clearance = 0.3, tolerance = 0.6,
    ray_range = 8.0, cone_deg = 30.0, self_collision = true, guided = true } = {}) {
    world._require(start, "start");
    this.world = world;
    this.goal = [goal[0], goal[1], goal[2]];
    this.guided = guided;
    this.ghost = []; this.ghost_targets = []; this.target_index = 0;
    this.step = step; this.clearance = clearance; this.tolerance = tolerance;
    this.ray_range = ray_range; this.cone = radians(cone_deg);
    this.bend_radius = bend_radius;
    this.max_turn = step / Math.max(0.05, bend_radius);
    this.self_collision = self_collision;

    this.pos = [start[0] + 0.0, start[1] + 0.0, start[2] + 0.0];
    this.points = [this.pos.slice()];
    this.length = 0.0; this.min_radius = 0.0; this.turns = 0;
    this.prev_turn = null; this.jitter_sum = 0.0; this.jitter_n = 0;   // steering change
    this._recent = [];                      // cell indices just behind the tip
    const start_cell = _cell(this.pos);
    if (self_collision) world.cables[world.index(start_cell)] = 1;
    this._remember(world.index(start_cell));

    // The connector is a point: the first decision may point anywhere (see act()). Facing
    // the target only fixes the frame, so action (0, 0) means straight at it.
    const to_goal = sub(this.goal, this.pos);
    this.heading = dot(to_goal, to_goal) > 1e-6 ? _unit(to_goal) : _RIGHT.slice();
    this.free_start = true;
    this.up = this._up_for(this.heading);

    /** Set to an array to have observe_v4() record its sensor rays into it. */
    this.rays = null;
    this.last_ghost_index = -1;
    /** Where the last refused move collided: {point, cell}. */
    this.collision = null;
  }

  /** ref - h * dot(ref, h), normalised: the "up" a fresh heading gets. route_with_onnx.py:420, :607 */
  _up_for(h) {
    const ref = Math.abs(h[1]) < 0.9 ? _UP : _FORWARD;
    const d = dot(ref, h);
    return _unit([ref[0] - h[0] * d, ref[1] - h[1] * d, ref[2] - h[2] * d]);
  }

  /** Mean change in steering per decision; high means the cable zigzags. route_with_onnx.py:424 */
  get jitter() { return this.jitter_n ? this.jitter_sum / this.jitter_n : 0.0; }

  // -- geometry -------------------------------------------------------------------------
  /** route_with_onnx.py:430 */
  get right() { return _unit(cross(this.up, this.heading)); }

  /** route_with_onnx.py:433 */
  _local(v) {
    const r = this.right;
    return [dot(v, r), dot(v, this.up), dot(v, this.heading)];
  }

  /** Rotate(heading, up, right, yaw, pitch): pitch about right first, then yaw about up. route_with_onnx.py:437 */
  _turned(yaw, pitch) {
    let h = _rotate(this.heading, this.right, -pitch);
    h = _rotate(h, this.up, yaw);
    return _unit(h);
  }

  // -- collision ------------------------------------------------------------------------
  /** Is the cell containing point (x, y, z) blocked for this cable? route_with_onnx.py:444 */
  _blocked_at(x, y, z) {
    const w = this.world;
    const cx = rint(x), cy = rint(y), cz = rint(z);
    if (cx < 0 || cy < 0 || cz < 0 || cx >= w.gx || cy >= w.gy || cz >= w.gz) return true;
    const i = (cx * w.gy + cy) * w.gz + cz;
    const rc = this._recent;
    for (let k = 0; k < rc.length; k++) if (rc[k] === i) return false;
    return w.obstacles[i] === 1 || w.cables[i] === 1;
  }

  /** route_with_onnx.py:451 */
  _segment_blocked(a, b) {
    const cl = this.clearance;
    for (let i = 1; i < 5; i++) {
      const f = i / 4.0;
      const px = a[0] + (b[0] - a[0]) * f, py = a[1] + (b[1] - a[1]) * f, pz = a[2] + (b[2] - a[2]) * f;
      let hit = null;
      if (this._blocked_at(px, py, pz)) hit = [px, py, pz];
      else if (this._blocked_at(px + cl, py, pz)) hit = [px + cl, py, pz];
      else if (this._blocked_at(px - cl, py, pz)) hit = [px - cl, py, pz];
      else if (this._blocked_at(px, py + cl, pz)) hit = [px, py + cl, pz];
      else if (this._blocked_at(px, py - cl, pz)) hit = [px, py - cl, pz];
      else if (this._blocked_at(px, py, pz + cl)) hit = [px, py, pz + cl];
      else if (this._blocked_at(px, py, pz - cl)) hit = [px, py, pz - cl];
      if (hit !== null) {
        this.collision = { point: hit, cell: _cell(hit) };
        return true;
      }
    }
    return false;
  }

  /** The last ~1.5 cells of cable behind the tip never count as an obstacle. route_with_onnx.py:463 */
  _remember(ci) {
    if (this._recent.includes(ci)) return;
    this._recent.push(ci);
    const keep = Math.max(2, Math.ceil(1.5 / this.step));
    while (this._recent.length > keep) this._recent.shift();
  }

  // -- perception -----------------------------------------------------------------------
  /** March a ray through the voxel grid; distance to the first blocked cell. route_with_onnx.py:473 */
  _ray(d) {
    const p = this.pos, n = Math.trunc(this.ray_range / 0.25);
    let free = this.ray_range;
    for (let k = 1; k <= n; k++) {
      const dist = 0.25 * k;
      if (this._blocked_at(p[0] + d[0] * dist, p[1] + d[1] * dist, p[2] + d[2] * dist)) {
        free = dist - 0.25;
        break;
      }
    }
    if (this.rays !== null) {
      this.rays.push({ origin: [p[0], p[1], p[2]], dir: [d[0], d[1], d[2]], dist: free, hit: free < this.ray_range });
    }
    return free;
  }

  /**
   * Nearest ghost cell, and among near-ties (1e-4 squared cells) the later one.
   * Mirrors ContinuousCableAgent.ClosestGhostIndex. route_with_onnx.py:518
   */
  closest_ghost_index() {
    let best = Infinity, bi = 0;
    const g = this.ghost, p = this.pos;
    for (let i = 0; i < g.length; i++) {
      const dx = g[i][0] - p[0], dy = g[i][1] - p[1], dz = g[i][2] - p[2];
      const d = (dx * dx + dy * dy) + dz * dz;
      if (d < best - 1e-4) { best = d; bi = i; }
      else if (d <= best + 1e-4) { best = Math.min(best, d); bi = i; }
    }
    return bi;
  }

  /**
   * Perception V4 - MUST mirror ContinuousCableAgent.CollectV4 (82 floats). route_with_onnx.py:530
   * @param {number} step       decisions taken so far in this route
   * @param {number} max_steps  the route's budget
   * @param {Int32Array} field  world.distance_field(current target)
   * @returns {Float32Array} 82 observations
   */
  observe_v4(step, max_steps, field) {
    const w = this.world, gx = w.gx, gy = w.gy, gz = w.gz;
    const scale = Math.max(1.0, gx + gy + gz);
    const r = this.right, u = this.up, h = this.heading, p = this.pos;
    const obs = new Float32Array(CONT_OBS_V4);
    let n = 0;

    const field_at = (q) => {
      const cx = rint(q[0]), cy = rint(q[1]), cz = rint(q[2]);
      if (cx < 0 || cy < 0 || cz < 0 || cx >= gx || cy >= gy || cz >= gz) return 1.0;
      const d = field[(cx * gy + cy) * gz + cz];
      return d < 0 ? 1.0 : Math.min(1.0, d / scale);
    };

    const rel = this._local(sub(this.goal, p));                                       // [0..2]
    obs[n++] = rel[0] / gx; obs[n++] = rel[1] / gy; obs[n++] = rel[2] / gz;
    obs[n++] = h[0]; obs[n++] = h[1]; obs[n++] = h[2];                                // [3..5]
    obs[n++] = p[0] / Math.max(1, gx - 1);                                            // [6..8]
    obs[n++] = p[1] / Math.max(1, gy - 1);
    obs[n++] = p[2] / Math.max(1, gz - 1);
    for (let i = -1; i <= 1; i++)                                                     // [9..34]
      for (let j = -1; j <= 1; j++)
        for (let k = -1; k <= 1; k++) {
          if (i === 0 && j === 0 && k === 0) continue;
          const d = _unit([(i * r[0] + j * u[0]) + k * h[0],
                           (i * r[1] + j * u[1]) + k * h[1],
                           (i * r[2] + j * u[2]) + k * h[2]]);
          obs[n++] = this._ray(d) / this.ray_range;
        }
    for (let m = 0; m < 8; m++) {                                                     // [35..42]
      const a = radians(45.0 * m);
      const ca = cos(a), sa = sin(a);
      const axis = _unit([ca * u[0] + sa * r[0], ca * u[1] + sa * r[1], ca * u[2] + sa * r[2]]);
      obs[n++] = this._ray(_unit(_rotate(h, axis, this.cone))) / this.ray_range;
    }
    obs[n++] = field_at(p);                                                           // [43]
    const t = this.max_turn, st = this.step;
    for (const [tx, ty] of [[0, 0], [1, 0], [-1, 0], [0, 1], [0, -1]]) {              // [44..48]
      const hh = this._turned(tx * t, ty * t);
      obs[n++] = field_at([p[0] + hh[0] * st, p[1] + hh[1] * st, p[2] + hh[2] * st]);
    }
    // Unity's manager counts the step in its own FixedUpdate before the agent decides, so at
    // decision `step` the budget already reads step + 1.
    obs[n++] = max_steps > 0 ? Math.min(1.0, (step + 1) / max_steps) : 0.0;           // [49]
    obs[n++] = 0.0; obs[n++] = 0.0; obs[n++] = 0.0;                                   // [50..52] no other cable
    obs[n++] = this.free_start ? 1.0 : 0.0;                                           // [53]
    if (!this.guided || this.ghost.length === 0) {                                    // [54..81]
      this.last_ghost_index = -1;
      n += 3 * GHOST_LOOKAHEAD + 4;   // zeros
    } else {
      const g = this.ghost, last = g.length - 1;
      const ci = this.closest_ghost_index();
      this.last_ghost_index = ci;
      for (let k = 1; k <= GHOST_LOOKAHEAD; k++) {
        const c = this._local(sub(g[Math.min(ci + k, last)], p));
        obs[n++] = c[0] / GHOST_SCALE; obs[n++] = c[1] / GHOST_SCALE; obs[n++] = c[2] / GHOST_SCALE;
      }
      obs[n++] = Math.min(1.0, norm(sub(g[ci], p)) / 4.0);
      const gt = this.ghost_targets;
      const ti = gt.length > 0 ? gt[Math.min(this.target_index, gt.length - 1)] : last;
      const appr = this._local(ti > 0 ? sub(g[ti], g[ti - 1]) : [0.0, 0.0, 0.0]);
      obs[n++] = appr[0]; obs[n++] = appr[1]; obs[n++] = appr[2];
    }
    if (n !== CONT_OBS_V4) throw new Error(`V4 observation drifted: ${n} != ${CONT_OBS_V4}`);
    return obs;
  }

  // -- action ---------------------------------------------------------------------------
  /**
   * Apply one [yaw, pitch] action. Returns "moving", "crashed" or "arrived". route_with_onnx.py:584
   */
  act(action) {
    let t0 = Math.min(Math.max(+action[0], -1.0), 1.0);
    let t1 = Math.min(Math.max(+action[1], -1.0), 1.0);
    const free = this.free_start;
    let new_heading;
    if (free) {
      // Leaving the connector: the whole sphere - yaw a full turn, pitch up to down.
      new_heading = this._turned(t0 * Math.PI, t1 * Math.PI * 0.5);
    } else {
      const mag = Math.sqrt(t0 * t0 + t1 * t1);
      if (mag > 1.0) { t0 = t0 / mag; t1 = t1 / mag; }   // circular limit: full left AND full up is one bend radius
      new_heading = this._turned(t0 * this.max_turn, t1 * this.max_turn);
      // Mirrors ContinuousCableAgent's SteeringJitter: change in (clipped, normalized)
      // steering between consecutive non-free decisions.
      if (this.prev_turn !== null) {
        const j0 = t0 - this.prev_turn[0], j1 = t1 - this.prev_turn[1];
        this.jitter_sum += Math.sqrt(j0 * j0 + j1 * j1);
        this.jitter_n += 1;
      }
      this.prev_turn = [t0, t1];
    }
    const p = this.pos, st = this.step;
    const new_pos = [p[0] + new_heading[0] * st, p[1] + new_heading[1] * st, p[2] + new_heading[2] * st];
    this.collision = null;
    if (this._segment_blocked(p, new_pos)) return "crashed";

    let angle;
    if (free) {
      this.up = this._up_for(new_heading);
      angle = 0.0;
    } else {
      const moved_up = _from_to(this.heading, new_heading, this.up);
      const d = dot(moved_up, new_heading);
      this.up = _unit([moved_up[0] - new_heading[0] * d, moved_up[1] - new_heading[1] * d, moved_up[2] - new_heading[2] * d]);
      angle = acos(Math.min(Math.max(dot(this.heading, new_heading), -1.0), 1.0));
    }
    this.free_start = false;
    this.heading = new_heading; this.pos = new_pos;
    this.points.push(new_pos.slice());
    this.length += this.step;
    if (angle > 0.3 * this.max_turn) this.turns += 1;
    if (angle > 1e-3) {
      const rad = this.step / angle;
      this.min_radius = this.min_radius <= 0 ? rad : Math.min(this.min_radius, rad);
    }

    const ci = this.world.index(_cell(this.pos));
    if (!this._recent.includes(ci) && this.self_collision) this.world.cables[ci] = 1;
    this._remember(ci);

    if (norm(sub(this.pos, this.goal)) <= this.tolerance) return "arrived";
    return "moving";
  }
}

// ======================================================================================
// 6. Routing - route_continuous(guided=True). route_with_onnx.py:671
// ======================================================================================

/** The step budget benchmark_geometry.py gives a continuous cable: 2 * 4 * (gx + gy + gz). benchmark_geometry.py:77, :182 */
export function benchmark_max_steps(world) {
  return 8 * (world.gx + world.gy + world.gz);
}

/**
 * Route one cable, ONE environment step per iteration.
 *
 * No random numbers are involved anywhere: the Python bridge reads the policy's deterministic
 * output and so does this. The same inputs always give the same cable.
 *
 * @param {{act:(obs:Float32Array)=>number[]}} policy  a Policy (anything with act(obs) works)
 * @param {GridWorld} world
 * @param {number[]} start  start cell [x, y, z]
 * @param {number[]} goal   goal cell [x, y, z]
 * @param {object} [opts]
 * @param {number} [opts.maxSteps]       budget; default benchmark_max_steps(world)
 * @param {number} [opts.bendRadius=1]   minimum bend radius in cells (the brain was trained at 1)
 * @param {number[][]} [opts.waypoints]  cells to pass through, in order, before the goal
 * @param {boolean} [opts.guided=true]   false feeds zeros for the ghost (how the rays-only ablation ran)
 * @param {number} [opts.ghostMinStraight=1]
 * @param {boolean} [opts.clearCables=true]  start from a world with no laid cable, as the benchmark does
 * @param {boolean} [opts.rays=true]         include the 34 sensor rays in each yielded object
 * @param {boolean} [opts.observations=false] include the 82-float observation in each yielded object
 * @yields {{step:number, points:number[][], head:number[], heading:number[], action:number[],
 *   rays:{origin:number[], dir:number[], dist:number, hit:boolean}[], ghost:number[][],
 *   ghostIndex:number, status:string}}
 *   One object per decision, describing the world AFTER that decision's move:
 *     step        0-based decision index
 *     points      the cable polyline so far (a fresh array; the [x,y,z] points are shared, do not mutate)
 *     head        the tip (unchanged if the move was refused)
 *     heading, up the tip's unit frame after the move (right = up x heading)
 *     action      [yaw, pitch] the policy returned for this decision
 *     rays        the 34 sensor rays the policy saw BEFORE moving, in observation order
 *                 (26 all-round, then the 8-ray cone): origin, unit dir, free distance in
 *                 cells (0..8, in 0.25 steps) and hit = something within range
 *     ghost       the guide path (cells); ghostIndex = the ghost cell closest to the tip when
 *                 the policy decided, -1 if unguided or no guide exists
 *     status      'running', 'success', 'crashed (collided)' or 'timeout' - the Python's strings
 *   plus freeStart, target, targetIndex, length, collision ({point, cell} of a refused move)
 *   and, with opts.observations, observation (Float32Array(82)).
 * @returns {ContinuousCable} the cable, as the generator's return value
 */
export function* routeSteps(policy, world, start, goal, opts = {}) {
  const {
    maxSteps = benchmark_max_steps(world), bendRadius = 1.0, waypoints = [], guided = true,
    ghostMinStraight = 1, clearCables = true, rays = true, observations = false,
  } = opts;
  if (clearCables) world.clear_cables();
  const targets = waypoints.map((w) => [w[0], w[1], w[2]]).concat([[goal[0], goal[1], goal[2]]]);
  for (const t of targets) world._require(t, "target");
  const cable = new ContinuousCable(world, start, targets[0], { bend_radius: bendRadius, guided });
  // After the cable laid its start cell, as Unity computes it before routing begins.
  [cable.ghost, cable.ghost_targets] = ghost_route(world, start, targets, ghostMinStraight);
  let field = world.distance_field(targets[0]);
  let idx = 0;
  for (let step = 0; step < maxSteps; step++) {
    cable.rays = rays ? [] : null;
    const free = cable.free_start;
    const obs = cable.observe_v4(step, maxSteps, field);
    const action = policy.act(obs);
    const moved = cable.act(action);
    let status = "running";
    if (moved === "crashed") status = "crashed (collided)";
    else if (moved === "arrived") {
      idx += 1;
      if (idx >= targets.length) status = "success";
      else {
        cable.goal = targets[idx];
        cable.target_index = idx;
        field = world.distance_field(cable.goal);
      }
    }
    if (status === "running" && step === maxSteps - 1) status = "timeout";
    const frame = {
      step,
      points: cable.points.slice(),
      head: cable.pos.slice(),
      heading: cable.heading.slice(),
      up: cable.up.slice(),
      action: [action[0], action[1]],
      rays: cable.rays || [],
      ghost: cable.ghost,
      ghostIndex: cable.last_ghost_index,
      status,
      // extras, beyond the Python's return values
      freeStart: free,
      target: cable.goal.slice(),
      targetIndex: Math.min(idx, targets.length - 1),
      length: cable.length,
      collision: cable.collision,
    };
    if (observations) frame.observation = obs;
    yield frame;
    if (status !== "running") return cable;
  }
  return cable;
}

/**
 * Route to completion.
 * @returns {{status:string, points:number[][], steps:number, length:number, ghost:number[][],
 *   turns:number, minRadius:number, jitter:number, straightness:number, collision:object|null}}
 *   steps counts decisions, the failing one included; length is in cells.
 */
export function routeAll(policy, world, start, goal, opts = {}) {
  const it = routeSteps(policy, world, start, goal, { rays: false, ...opts });
  let status = "timeout", steps = 0, res;
  while (!(res = it.next()).done) { steps += 1; status = res.value.status; }
  const cable = res.value;
  const last = cable.points[cable.points.length - 1];
  const ends = norm(sub(last, [start[0], start[1], start[2]]));
  return {
    status, points: cable.points, steps, length: cable.length, ghost: cable.ghost,
    turns: cable.turns, minRadius: cable.min_radius, jitter: cable.jitter,
    straightness: cable.length > 0 ? ends / cable.length : 0.0,     // benchmark_geometry.py:79
    collision: cable.collision,
  };
}

/**
 * A quick in-page check that this JS engine reproduces the Python reference: runs `count`
 * of the benchmark routes of scenes.json (spread over both sets and all resolutions, the
 * routes Python fails included) and compares status and step count.
 * @param {Policy} policy
 * @param {object} scenes  the parsed scenes.json
 * @param {number} [count=6]   about 20 ms per route once the JIT is warm, several times that cold
 * @returns {{checked:number, agree:number, mismatches:object[], ms:number}}
 */
export function selfCheck(policy, scenes, count = 6) {
  const all = [];
  for (const set of scenes.route_sets) set.routes.forEach((r, i) => all.push({ set: set.id, i, r }));
  count = Math.min(count, all.length);
  const picked = all.filter((x) => x.r.status !== "success").slice(0, Math.floor(count / 3));
  for (let k = 0; picked.length < count; k++) {          // then evenly spread over everything
    const x = all[Math.floor((k * all.length) / count) % all.length];
    if (!picked.includes(x)) picked.push(x);
    else if (k > 2 * all.length) break;
  }
  const worlds = {};
  const t0 = Date.now();
  const mismatches = [];
  for (const { set, i, r } of picked) {
    const scene = scenes.scenes[r.res];
    const w = worlds[r.res] || (worlds[r.res] = new GridWorld(scene));
    const out = routeAll(policy, w, r.start, r.goal, { maxSteps: scene.max_steps });
    if (out.status !== r.status || out.steps !== r.steps) {
      mismatches.push({ set, index: i, python: [r.status, r.steps], js: [out.status, out.steps] });
    }
  }
  return { checked: picked.length, agree: picked.length - mismatches.length, mismatches, ms: Date.now() - t0 };
}

// ======================================================================================
// 7. The classical baseline - "geometry, no learning". tools/baseline_geometric.py
//
// The ghost (bfs_path with min_straight 1, the same BFS the agent is guided by), then either
//   filleted   every 90-degree corner replaced by an arc of the bend radius, or
//   pulled     string-pulled along clear lines of sight first, then every corner filleted;
//              falls back to `filleted` where the fillet does not fit or an arc clips geometry.
// The README's "geometry, no learning 90/90" is `pulled`.
// ======================================================================================

/** numpy's pairwise summation (np.sum of a 1-D float64 array), for bit-identical lengths. */
function np_sum(a, lo = 0, n = a.length) {
  if (n < 8) {
    let res = 0.0;
    for (let i = 0; i < n; i++) res += a[lo + i];
    return res;
  }
  if (n <= 128) {
    const r = [a[lo], a[lo + 1], a[lo + 2], a[lo + 3], a[lo + 4], a[lo + 5], a[lo + 6], a[lo + 7]];
    let i = 8;
    for (; i < n - (n % 8); i += 8) for (let k = 0; k < 8; k++) r[k] += a[lo + i + k];
    let res = ((r[0] + r[1]) + (r[2] + r[3])) + ((r[4] + r[5]) + (r[6] + r[7]));
    for (; i < n; i++) res += a[lo + i];
    return res;
  }
  let n2 = Math.floor(n / 2);
  n2 -= n2 % 8;
  return np_sum(a, lo, n2) + np_sum(a, lo + n2, n - n2);
}

/** Length of a polyline. baseline_geometric.py:73 */
export function polyline_length(pts) {
  const seg = [];
  for (let i = 0; i + 1 < pts.length; i++) seg.push(norm(sub(pts[i + 1], pts[i])));
  return np_sum(seg);
}

/** The continuous agent's collision rule for one point, against geometry only. baseline_geometric.py:53 */
export function point_clear(world, p, goal, clearance = 0.3) {
  const offs = [[0, 0, 0], [clearance, 0, 0], [-clearance, 0, 0], [0, clearance, 0], [0, -clearance, 0],
    [0, 0, clearance], [0, 0, -clearance]];
  for (const o of offs) {
    const c = _cell([p[0] + o[0], p[1] + o[1], p[2] + o[2]]);
    if (c[0] === goal[0] && c[1] === goal[1] && c[2] === goal[2]) continue;
    if (world.static_blocked(c)) return false;
  }
  return true;
}

/** baseline_geometric.py:63 */
export function curve_clear(world, pts, goal, clearance = 0.3, spacing = 0.125) {
  for (let i = 0; i + 1 < pts.length; i++) {
    const a = pts[i], b = pts[i + 1];
    const d = sub(b, a);
    const n = Math.max(1, Math.ceil(norm(d) / spacing));
    for (let k = 0; k <= n; k++) {
      const f = k / n;
      if (!point_clear(world, [a[0] + d[0] * f, a[1] + d[1] * f, a[2] + d[2] * f], goal, clearance)) return false;
    }
  }
  return true;
}

/** The route reduced to its corners: start, every direction change, end. route_with_onnx.py:787 */
export function corner_polyline(path) {
  const pts = path.map((p) => [p[0] + 0.0, p[1] + 0.0, p[2] + 0.0]);
  if (pts.length < 3) return pts;
  const close = (a, b) => Math.abs(a - b) <= 1e-8 + 1e-5 * Math.abs(b);     // np.allclose
  const out = [pts[0]];
  for (let i = 1; i < pts.length - 1; i++) {
    const a = sub(pts[i], pts[i - 1]), b = sub(pts[i + 1], pts[i]);
    if (!(close(a[0], b[0]) && close(a[1], b[1]) && close(a[2], b[2]))) out.push(pts[i]);
  }
  out.push(pts[pts.length - 1]);
  return out;
}

/**
 * Replace each 90-degree corner with a circular arc, and report the radii used.
 * route_with_onnx.py:807
 * @returns {[number[][], number[]]} [centerline points, radius drawn at each corner]
 */
export function fillet(path, radius, arc_samples = 8) {
  const corners = corner_polyline(path);
  if (corners.length < 3 || radius <= 0) return [corners, []];
  const n = corners.length;
  const seg_len = [];
  for (let i = 0; i < n - 1; i++) seg_len.push(norm(sub(corners[i + 1], corners[i])));
  const available = (seg) => (0 < seg && seg < n - 2) ? seg_len[seg] / 2.0 : seg_len[seg];
  const out = [corners[0]], drawn = [];
  for (let i = 1; i < n - 1; i++) {
    const prev = corners[i - 1], cur = corners[i], nxt = corners[i + 1];
    const a = sub(cur, prev).map((v) => v / seg_len[i - 1]);
    const b = sub(nxt, cur).map((v) => v / seg_len[i]);
    const r = Math.min(radius, available(i - 1), available(i));
    drawn.push(r);
    const p1 = [cur[0] - a[0] * r, cur[1] - a[1] * r, cur[2] - a[2] * r];       // leave the incoming leg here
    const p2 = [cur[0] + b[0] * r, cur[1] + b[1] * r, cur[2] + b[2] * r];       // rejoin the outgoing leg here
    const center = [p1[0] + b[0] * r, p1[1] + b[1] * r, p1[2] + b[2] * r];      // equidistant from both tangent points
    const u = sub(p1, center).map((v) => v / r), v = sub(p2, center).map((x) => x / r);
    out.push(p1);
    for (let k = 1; k < arc_samples; k++) {
      const t = (Math.PI / 2) * k / arc_samples;
      const c = cos(t), s = sin(t);
      out.push([center[0] + r * (u[0] * c + v[0] * s), center[1] + r * (u[1] * c + v[1] * s),
                center[2] + r * (u[2] * c + v[2] * s)]);
    }
    out.push(p2);
  }
  out.push(corners[n - 1]);
  return [out, drawn];
}

/**
 * Greedy line of sight along the ghost: from each kept vertex, jump to the farthest later
 * ghost cell reachable in one clear straight line. baseline_geometric.py:81
 */
export function string_pull(ghost, world, goal, clearance = 0.3) {
  const pts = ghost.map((c) => [c[0] + 0.0, c[1] + 0.0, c[2] + 0.0]);
  const out = [pts[0]];
  let i = 0;
  while (i < pts.length - 1) {
    let j = pts.length - 1;
    while (j > i + 1 && !curve_clear(world, [pts[i], pts[j]], goal, clearance)) j -= 1;
    out.push(pts[j]);
    i = j;
  }
  return out;
}

/**
 * Round every corner of an any-angle polyline with an arc of exactly `radius`; null if some
 * corner cannot take the full radius. baseline_geometric.py:95
 */
export function arc_fillet(poly, radius, arc_samples = 10) {
  const pts = poly.map((p) => [p[0] + 0.0, p[1] + 0.0, p[2] + 0.0]);
  const n = pts.length;
  if (n < 3) return pts;
  const seg = [];
  for (let i = 0; i < n - 1; i++) seg.push(norm(sub(pts[i + 1], pts[i])));
  const available = (s) => (0 < s && s < n - 2) ? seg[s] / 2.0 : seg[s];
  const out = [pts[0]];
  for (let i = 1; i < n - 1; i++) {
    const a = sub(pts[i], pts[i - 1]).map((v) => v / seg[i - 1]);
    const b = sub(pts[i + 1], pts[i]).map((v) => v / seg[i]);
    const cs = Math.min(Math.max(dot(a, b), -1.0), 1.0);
    const theta = acos(cs);
    if (theta < 1e-6) { out.push(pts[i]); continue; }
    if (theta > radians(179)) return null;
    const half = theta / 2.0;
    const t = radius * (sin(half) / cos(half));          // radius * tan(theta / 2)
    if (t > available(i - 1) + 1e-9 || t > available(i) + 1e-9) return null;
    const p1 = [pts[i][0] - a[0] * t, pts[i][1] - a[1] * t, pts[i][2] - a[2] * t];
    const p2 = [pts[i][0] + b[0] * t, pts[i][1] + b[1] * t, pts[i][2] + b[2] * t];
    let normal = [b[0] - a[0] * cs, b[1] - a[1] * cs, b[2] - a[2] * cs];
    const nn = norm(normal);
    normal = [normal[0] / nn, normal[1] / nn, normal[2] / nn];
    const center = [p1[0] + normal[0] * radius, p1[1] + normal[1] * radius, p1[2] + normal[2] * radius];
    const u = sub(p1, center).map((x) => x / radius), v = sub(p2, center).map((x) => x / radius);
    const uv = dot(u, v);
    let w = [v[0] - u[0] * uv, v[1] - u[1] * uv, v[2] - u[2] * uv];   // basis of the arc's plane
    const wn = norm(w);
    w = [w[0] / wn, w[1] / wn, w[2] / wn];
    for (let k = 0; k <= arc_samples; k++) {
      const ang = theta * k / arc_samples;
      const c = cos(ang), s = sin(ang);
      out.push([center[0] + radius * (u[0] * c + w[0] * s), center[1] + radius * (u[1] * c + w[1] * s),
                center[2] + radius * (u[2] * c + w[2] * s)]);
    }
  }
  out.push(pts[n - 1]);
  return out;
}

/**
 * Both classical baselines for one pair, scored as baseline_geometric.py scores them.
 * baseline_geometric.py:142 (baselines) and :191-199 (main). The Python empties world.cables
 * on the way; this puts the laid cable back, so it is safe to call while a route is running.
 * @returns {null | {ghost:number[][], filleted:number[][], pulled:number[][], fellBack:boolean,
 *   okFilleted:boolean, ok:boolean, length:number, filletedLength:number}}
 *   `pulled`, `ok` and `length` are the published "geometry, no learning" route. null if no ghost.
 */
export function classicalRoute(world, start, goal, { minStraight = 1, radius = 1.0 } = {}) {
  world._require(start, "start");
  const laid = world.cables.slice();
  world.clear_cables();
  world.cables[world.index(start)] = 1;          // as in Unity: the start cell is laid cable
  const ghost = world.bfs_path(start, goal, minStraight);
  world.cables.set(laid);                        // the rest reads geometry only (static_blocked)
  if (ghost.length === 0) return null;
  const filleted = fillet(ghost, radius)[0];
  let pulled = arc_fillet(string_pull(ghost, world, goal), radius);
  const fellBack = pulled === null || !curve_clear(world, pulled, goal);
  if (fellBack) pulled = filleted;
  const okFilleted = curve_clear(world, filleted, goal);
  return {
    ghost, filleted, pulled, fellBack, okFilleted, ok: okFilleted || !fellBack,
    length: polyline_length(pulled), filletedLength: polyline_length(filleted),
  };
}

// ======================================================================================
// 8. The benchmark's start/goal pairs. tools/benchmark_geometry.py:46
//
// Routing itself uses no random numbers. The only RNG in the published benchmark is the one
// that draws the start/goal pairs: random.Random(seed + resolution).sample(free_cells, 2).
// PythonRandom reproduces CPython's Mersenne Twister, so the same seed gives the same pairs.
// ======================================================================================

export class PythonRandom {
  /** @param {number} seed a non-negative integer below 2^53, as random.Random(seed) */
  constructor(seed = 0) {
    this.mt = new Uint32Array(624);
    this.mti = 625;
    this.seed(seed);
  }

  seed(seed) {
    if (!Number.isInteger(seed) || seed < 0) throw new RangeError("PythonRandom: seed must be a non-negative integer");
    const key = [];
    let s = seed;
    do { key.push(s % 4294967296); s = Math.floor(s / 4294967296); } while (s > 0);
    const mt = this.mt;
    mt[0] = 19650218;
    for (let i = 1; i < 624; i++) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = (Math.imul(1812433253, prev) + i) >>> 0;
    }
    let i = 1, j = 0;
    for (let k = Math.max(624, key.length); k > 0; k--) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(prev, 1664525)) + key[j] + j) >>> 0;
      i++; j++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
      if (j >= key.length) j = 0;
    }
    for (let k = 623; k > 0; k--) {
      const prev = mt[i - 1] ^ (mt[i - 1] >>> 30);
      mt[i] = ((mt[i] ^ Math.imul(prev, 1566083941)) - i) >>> 0;
      i++;
      if (i >= 624) { mt[0] = mt[623]; i = 1; }
    }
    mt[0] = 0x80000000;
    this.mti = 624;
  }

  /** genrand_uint32 */
  uint32() {
    const mt = this.mt;
    if (this.mti >= 624) {
      let kk = 0, y;
      for (; kk < 624 - 397; kk++) {
        y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff);
        mt[kk] = mt[kk + 397] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0);
      }
      for (; kk < 623; kk++) {
        y = (mt[kk] & 0x80000000) | (mt[kk + 1] & 0x7fffffff);
        mt[kk] = mt[kk + (397 - 624)] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0);
      }
      y = (mt[623] & 0x80000000) | (mt[0] & 0x7fffffff);
      mt[623] = mt[396] ^ (y >>> 1) ^ ((y & 1) ? 0x9908b0df : 0);
      this.mti = 0;
    }
    let y = mt[this.mti++];
    y ^= (y >>> 11);
    y ^= (y << 7) & 0x9d2c5680;
    y ^= (y << 15) & 0xefc60000;
    y ^= (y >>> 18);
    return y >>> 0;
  }

  /** random.random(): 53-bit float in [0, 1) */
  random() {
    const a = this.uint32() >>> 5, b = this.uint32() >>> 6;
    return (a * 67108864.0 + b) * (1.0 / 9007199254740992.0);
  }

  /** getrandbits(k) for 1 <= k <= 32 */
  getrandbits(k) { return this.uint32() >>> (32 - k); }

  /** _randbelow_with_getrandbits(n) for 1 <= n < 2^32 */
  randbelow(n) {
    const k = 32 - Math.clz32(n);
    let r = this.getrandbits(k);
    while (r >= n) r = this.getrandbits(k);
    return r;
  }

  /** random.sample(population, k) (CPython 3.10) */
  sample(population, k) {
    const n = population.length;
    if (!(k >= 0 && k <= n)) throw new RangeError("Sample larger than population or is negative");
    const result = new Array(k);
    let setsize = 21;
    if (k > 5) { let p4 = 1; while (p4 < k * 3) p4 *= 4; setsize += p4; }   // 4 ** ceil(log(3k, 4))
    if (n <= setsize) {
      const pool = population.slice();
      for (let i = 0; i < k; i++) {
        const j = this.randbelow(n - i);
        result[i] = pool[j];
        pool[j] = pool[n - i - 1];
      }
    } else {
      const selected = new Set();
      for (let i = 0; i < k; i++) {
        let j = this.randbelow(n);
        while (selected.has(j)) j = this.randbelow(n);
        selected.add(j);
        result[i] = population[j];
      }
    }
    return result;
  }
}

/**
 * n solvable (start, goal) pairs that are genuinely far apart. benchmark_geometry.py:46
 * @param {PythonRandom} rng  new PythonRandom(seed + resolution) reproduces the benchmark
 * @returns {{start:number[], goal:number[], optimal:number}[]}
 */
export function pick_pairs(world, n, min_straight, rng, min_frac = 0.35) {
  const free = world.free_cells();
  const span = world.gx + world.gy + world.gz;
  const pairs = [];
  let tries = 0;
  while (pairs.length < n && tries < n * 400) {
    tries += 1;
    const [s, g] = rng.sample(free, 2);
    if (Math.abs(s[0] - g[0]) + Math.abs(s[1] - g[1]) + Math.abs(s[2] - g[2]) < min_frac * span) continue;
    const optimal = world.bfs_optimal(s, g, min_straight);
    if (optimal > 0) pairs.push({ start: s, goal: g, optimal });
  }
  return pairs;
}

/**
 * The pairs `benchmark_geometry.py --pairs 30 --min-span 0.6 --min-straight 1 --seed <seed>`
 * draws for the scene voxelised at `resolution`. Seed 0 is the published set, seed 1 the re-check.
 */
export function benchmark_pairs(world, resolution, seed = 0, { pairs = 30, minStraight = 1, minSpan = 0.6 } = {}) {
  return pick_pairs(world, pairs, minStraight, new PythonRandom(seed + resolution), minSpan);
}

/** Internals exposed for parity_test.mjs only. */
export const __test = { gemm32, logistic32, fma_add, np_sum, _unit, _rotate, _from_to, _cell };
