// Production-line viewer: draws the CATIA product in the same style as the engine-bay
// figure. Flat-toned faces, crease edges, an orthographic camera. Every part can be
// drawn at any stage of "growing" out of the floor, which is how the figure shows the
// builder placing one PowerCopy instance after the other. No dependencies.

const VS_FACE = `
attribute vec3 a_pos; attribute vec3 a_nrm;
uniform mat4 u_mvp; uniform vec3 u_tone; uniform float u_grow; uniform float u_floor;
varying float v_t;
void main(){
  vec3 p = a_pos; p.y = u_floor + (p.y - u_floor) * u_grow;
  gl_Position = u_mvp * vec4(p, 1.0);
  vec3 n = abs(a_nrm);
  v_t = n.y * u_tone.x + n.x * u_tone.y + n.z * u_tone.z;
}`;
const FS_FACE = `
precision mediump float;
uniform vec3 u_paper; uniform vec3 u_ink; uniform vec3 u_accent; uniform float u_shade; uniform float u_tint;
varying float v_t;
void main(){
  vec3 c = mix(u_paper, u_ink, clamp(v_t + u_shade, 0.0, 1.0));
  gl_FragColor = vec4(mix(c, u_accent, u_tint), 1.0);
}`;

// A line segment drawn as a screen-space quad, so it has a real width in pixels.
const VS_SEG = `
attribute vec3 a_p0; attribute vec3 a_p1; attribute vec2 a_c;
uniform mat4 u_mvp; uniform vec2 u_px; uniform float u_w; uniform float u_bias; uniform float u_grow; uniform float u_floor;
void main(){
  vec3 p0 = a_p0; p0.y = u_floor + (p0.y - u_floor) * u_grow;
  vec3 p1 = a_p1; p1.y = u_floor + (p1.y - u_floor) * u_grow;
  vec4 c0 = u_mvp * vec4(p0, 1.0);
  vec4 c1 = u_mvp * vec4(p1, 1.0);
  vec2 d = (c1.xy - c0.xy) / u_px;
  float len = length(d);
  vec2 n = len > 1e-4 ? vec2(-d.y, d.x) / len : vec2(0.0, 1.0);
  vec4 c = mix(c0, c1, a_c.x);
  c.xy += n * a_c.y * u_w * 0.5 * u_px;
  c.z -= u_bias;
  gl_Position = c;
}`;
const FS_SEG = `
precision mediump float;
uniform vec4 u_col;
void main(){ gl_FragColor = u_col; }`;

function program(gl, vs, fs, attrs) {
  const mk = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || "shader");
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  attrs.forEach((name, i) => gl.bindAttribLocation(p, i, name));   // fixed slots, shared by both programs
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "link");
  const u = {};
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const x = gl.getActiveUniform(p, i); u[x.name] = gl.getUniformLocation(p, x.name); }
  return { p, u };
}

function parseColor(str) {
  const s = (str || "").trim();
  let m = /^#([0-9a-f]{6})$/i.exec(s);
  if (m) { const n = parseInt(m[1], 16); return [(n >> 16 & 255) / 255, (n >> 8 & 255) / 255, (n & 255) / 255]; }
  m = /^#([0-9a-f]{3})$/i.exec(s);
  if (m) return m[1].split("").map(h => parseInt(h + h, 16) / 255);
  m = /rgba?\(([^)]+)\)/.exec(s);
  if (m) { const v = m[1].split(/[ ,/]+/).map(Number); return [v[0] / 255, v[1] / 255, v[2] / 255]; }
  return [0.5, 0.5, 0.5];
}

const SEG_CORNERS = [[0, -1], [1, -1], [1, 1], [0, -1], [1, 1], [0, 1]];
const EL_MIN = 0.22, EL_MAX = Math.PI / 2 - 0.0005;   // up to the plan view, straight from above

export class LineView {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: !!opts.preserve });
    if (!gl) throw new Error("WebGL is not available");
    this.gl = gl;
    this.pFace = program(gl, VS_FACE, FS_FACE, ["a_pos", "a_nrm"]);
    this.pSeg = program(gl, VS_SEG, FS_SEG, ["a_p0", "a_p1", "a_c"]);
    this.bFace = gl.createBuffer(); this.bEdge = gl.createBuffer(); this.bGrid = gl.createBuffer();
    this.az = opts.az ?? -0.62; this.el = opts.el ?? 0.6; this.zoom = opts.zoom ?? 1;
    this.parts = []; this.nGrid = 0; this.floor = 0;
    this.center = [0, 0, 0]; this.radius = 1; this.lo = [0, 0, 0]; this.hi = [1, 1, 1];
    this.dirty = true; this._lost = false;
    this.readTheme();
    canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); this._lost = true; });
  }

  readTheme() {
    const cs = getComputedStyle(this.canvas);
    const v = n => parseColor(cs.getPropertyValue(n));
    this.col = { paper: v("--bg2"), ink: v("--ink"), ink2: v("--ink2"), red: v("--red") };
    const lum = this.col.paper[0] * 0.3 + this.col.paper[1] * 0.59 + this.col.paper[2] * 0.11;
    this.dark = lum < 0.4;
    // how far each face leans from paper toward ink: top, x-sides, z-sides (same as the bay figure)
    this.tone = this.dark ? [0.19, 0.12, 0.075] : [0.035, 0.105, 0.17];
    this.dirty = true;
  }

  // buf: the packed model file (demo-line.bin). Returns the part list (name, group, box, kind data).
  setModel(buf) {
    const gl = this.gl, dv = new DataView(buf), n = dv.getUint32(0, true);
    const head = JSON.parse(new TextDecoder().decode(new Uint8Array(buf, 4, n)));
    const u16 = new Uint16Array(buf, 4 + n), step = head.step, min = head.min, max = head.max;
    const nTri = head.parts.reduce((s, p) => s + p.t[1], 0), nSeg = head.parts.reduce((s, p) => s + p.e[1], 0);
    const face = new Float32Array(nTri * 18), edge = new Float32Array(nSeg * 48);
    let fo = 0, eo = 0;
    this.parts = head.parts.map(p => {
      const pos = i => { const o = p.v[0] + i * 3; return [min[0] + u16[o] * step, min[1] + u16[o + 1] * step, min[2] + u16[o + 2] * step]; };
      const tris = new Float32Array(p.t[1] * 9), f0 = fo / 6;
      for (let t = 0; t < p.t[1]; t++) {
        const o = p.t[0] + t * 3, a = pos(u16[o]), b = pos(u16[o + 1]), c = pos(u16[o + 2]);
        const ux = b[0] - a[0], uy = b[1] - a[1], uz = b[2] - a[2], vx = c[0] - a[0], vy = c[1] - a[1], vz = c[2] - a[2];
        let nx = uy * vz - uz * vy, ny = uz * vx - ux * vz, nz = ux * vy - uy * vx; const l = Math.hypot(nx, ny, nz) || 1; nx /= l; ny /= l; nz /= l;
        for (const q of [a, b, c]) { face[fo++] = q[0]; face[fo++] = q[1]; face[fo++] = q[2]; face[fo++] = nx; face[fo++] = ny; face[fo++] = nz; }
        tris.set(a, t * 9); tris.set(b, t * 9 + 3); tris.set(c, t * 9 + 6);
      }
      const e0 = eo / 8;
      for (let s = 0; s < p.e[1]; s++) {
        const o = p.e[0] + s * 2, a = pos(u16[o]), b = pos(u16[o + 1]);
        for (const c of SEG_CORNERS) { edge[eo++] = a[0]; edge[eo++] = a[1]; edge[eo++] = a[2]; edge[eo++] = b[0]; edge[eo++] = b[1]; edge[eo++] = b[2]; edge[eo++] = c[0]; edge[eo++] = c[1]; }
      }
      return { name: p.name, group: p.group, box: p.box, triangles: p.t[1], tris, face: [f0, p.t[1] * 3], edge: [e0, p.e[1] * 6], grow: 1, tint: 0, shade: 0 };
    });
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bFace); gl.bufferData(gl.ARRAY_BUFFER, face, gl.STATIC_DRAW);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bEdge); gl.bufferData(gl.ARRAY_BUFFER, edge, gl.STATIC_DRAW);

    // the floor is the top of the slab; the tile grid of the layout is drawn on it
    const slab = this.parts.find(p => p.group === "Floor");
    this.floor = slab ? slab.box[1][1] : min[1];
    const g = [], tile = 500, y = this.floor + 2;
    const line = (a, b) => { for (const c of SEG_CORNERS) g.push(a[0], a[1], a[2], b[0], b[1], b[2], c[0], c[1]); };
    for (let x = min[0]; x <= max[0] + 1; x += tile) line([x, y, min[2]], [x, y, max[2]]);
    for (let z = max[2]; z >= min[2] - 1; z -= tile) line([min[0], y, z], [max[0], y, z]);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bGrid); gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(g), gl.STATIC_DRAW);
    this.nGrid = g.length / 8;

    const sx = max[0] - min[0], sy = max[1] - min[1], sz = max[2] - min[2];
    this.lo = min.slice(); this.hi = max.slice();
    this.center = [(min[0] + max[0]) / 2, (min[1] + max[1]) / 2, (min[2] + max[2]) / 2];
    this.radius = 0.5 * Math.hypot(sx, sy, sz);
    this.dirty = true;
    return this.parts;
  }

  clampEl(e) { return Math.max(EL_MIN, Math.min(EL_MAX, e)); }

  // ---- camera ----
  frame() {
    const ca = Math.cos(this.az), sa = Math.sin(this.az), ce = Math.cos(this.el), se = Math.sin(this.el);
    return { right: [ca, 0, -sa], up: [-se * sa, ce, -se * ca], back: [ce * sa, se, ce * ca] };
  }
  extents() {
    const W = this.canvas.width || 1, H = this.canvas.height || 1, asp = W / H;
    // Fit the model's box as it is seen right now. The line is long and flat, so one fixed
    // scale for every direction would leave it small from most of them; this way it fills
    // the frame from any side, and the scale changes smoothly while it is turned.
    const { right: r, up: u } = this.frame(), c = this.center, lo = this.lo, hi = this.hi;
    let needW = 1, needH = 1;
    for (let i = 0; i < 8; i++) {
      const d = [(i & 1 ? hi[0] : lo[0]) - c[0], (i & 2 ? hi[1] : lo[1]) - c[1], (i & 4 ? hi[2] : lo[2]) - c[2]];
      needW = Math.max(needW, Math.abs(r[0] * d[0] + r[1] * d[1] + r[2] * d[2]));
      needH = Math.max(needH, Math.abs(u[0] * d[0] + u[1] * d[1] + u[2] * d[2]));
    }
    const hh = Math.max(needH, needW / asp) * 1.09 / this.zoom;
    return { hw: hh * asp, hh, D: this.radius * 2.5 };
  }
  mvp() {
    const { right: r, up: u, back: b } = this.frame(), { hw, hh, D } = this.extents(), c = this.center;
    const dot = (a, v) => a[0] * v[0] + a[1] * v[1] + a[2] * v[2];
    return new Float32Array([
      r[0] / hw, u[0] / hh, -b[0] / D, 0,
      r[1] / hw, u[1] / hh, -b[1] / D, 0,
      r[2] / hw, u[2] / hh, -b[2] / D, 0,
      -dot(r, c) / hw, -dot(u, c) / hh, dot(b, c) / D, 1]);
  }
  // world point (mm) -> CSS pixel position inside the canvas box
  project(p) {
    const { right: r, up: u } = this.frame(), { hw, hh } = this.extents(), c = this.center;
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const x = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / hw, y = (u[0] * d[0] + u[1] * d[1] + u[2] * d[2]) / hh;
    const box = this.canvas.getBoundingClientRect();
    return [(x * .5 + .5) * box.width, (1 - (y * .5 + .5)) * box.height];
  }
  // CSS pixel position -> index of the nearest visible part under it, or -1
  pick(cx, cy) {
    const box = this.canvas.getBoundingClientRect();
    const x = (cx - box.left) / box.width * 2 - 1, y = 1 - (cy - box.top) / box.height * 2;
    const { right: r, up: u, back: b } = this.frame(), { hw, hh, D } = this.extents(), c = this.center;
    const o0 = [0, 1, 2].map(i => c[i] + r[i] * x * hw + u[i] * y * hh + b[i] * D), d0 = [-b[0], -b[1], -b[2]];
    let best = -1, bestT = Infinity;
    this.parts.forEach((p, pi) => {
      if (p.grow <= 0.002) return;
      // A part that has not grown to full height is the same geometry squeezed toward the floor,
      // so the ray is stretched the other way instead; the distance along it stays comparable.
      const o = [o0[0], this.floor + (o0[1] - this.floor) / p.grow, o0[2]], d = [d0[0], d0[1] / p.grow, d0[2]];
      // slab test against the part's box first
      let t0 = -Infinity, t1 = Infinity;
      for (let i = 0; i < 3; i++) {
        if (Math.abs(d[i]) < 1e-9) { if (o[i] < p.box[0][i] || o[i] > p.box[1][i]) return; continue; }
        let a = (p.box[0][i] - o[i]) / d[i], e = (p.box[1][i] - o[i]) / d[i]; if (a > e) [a, e] = [e, a];
        t0 = Math.max(t0, a); t1 = Math.min(t1, e);
      }
      if (t0 > t1 || t0 > bestT) return;
      const T = p.tris;
      for (let k = 0; k < T.length; k += 9) {
        const e1x = T[k + 3] - T[k], e1y = T[k + 4] - T[k + 1], e1z = T[k + 5] - T[k + 2];
        const e2x = T[k + 6] - T[k], e2y = T[k + 7] - T[k + 1], e2z = T[k + 8] - T[k + 2];
        const px = d[1] * e2z - d[2] * e2y, py = d[2] * e2x - d[0] * e2z, pz = d[0] * e2y - d[1] * e2x;
        const det = e1x * px + e1y * py + e1z * pz; if (Math.abs(det) < 1e-9) continue;
        const inv = 1 / det, sx = o[0] - T[k], sy = o[1] - T[k + 1], sz = o[2] - T[k + 2];
        const uu = (sx * px + sy * py + sz * pz) * inv; if (uu < 0 || uu > 1) continue;
        const qx = sy * e1z - sz * e1y, qy = sz * e1x - sx * e1z, qz = sx * e1y - sy * e1x;
        const vv = (d[0] * qx + d[1] * qy + d[2] * qz) * inv; if (vv < 0 || uu + vv > 1) continue;
        const t = (e2x * qx + e2y * qy + e2z * qz) * inv;
        if (t > 0 && t < bestT) { bestT = t; best = pi; }
      }
    });
    return best;
  }

  resize() {
    const dpr = Math.min(2, window.devicePixelRatio || 1), box = this.canvas.getBoundingClientRect();
    const w = Math.max(2, Math.round(box.width * dpr)), h = Math.max(2, Math.round(box.height * dpr));
    if (this.canvas.width !== w || this.canvas.height !== h) { this.canvas.width = w; this.canvas.height = h; this.dirty = true; }
    this.dpr = dpr;
  }

  render() {
    if (this._lost) return;
    this.resize();
    if (!this.dirty) return;
    this.dirty = false;
    const gl = this.gl, W = this.canvas.width, H = this.canvas.height, dpr = this.dpr, C = this.col;
    const mvp = this.mvp();
    gl.viewport(0, 0, W, H);
    gl.clearColor(C.paper[0], C.paper[1], C.paper[2], 1);
    gl.clearDepth(1);
    gl.clear(gl.COLOR_BUFFER_BIT | gl.DEPTH_BUFFER_BIT);
    gl.enable(gl.DEPTH_TEST); gl.depthFunc(gl.LEQUAL); gl.depthMask(true);
    gl.disable(gl.CULL_FACE);
    gl.enable(gl.BLEND); gl.blendFunc(gl.SRC_ALPHA, gl.ONE_MINUS_SRC_ALPHA);
    const slots = n => { for (let i = 0; i < 3; i++) i < n ? gl.enableVertexAttribArray(i) : gl.disableVertexAttribArray(i); };

    // faces, one part at a time
    let P = this.pFace; gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, mvp);
    gl.uniform3fv(P.u.u_tone, this.tone); gl.uniform3fv(P.u.u_paper, C.paper); gl.uniform3fv(P.u.u_ink, C.ink); gl.uniform3fv(P.u.u_accent, C.red);
    gl.uniform1f(P.u.u_floor, this.floor);
    gl.bindBuffer(gl.ARRAY_BUFFER, this.bFace);
    slots(2);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    for (const p of this.parts) {
      if (p.grow <= 0.002) continue;
      gl.uniform1f(P.u.u_grow, p.grow); gl.uniform1f(P.u.u_shade, this.dark ? p.shade * 0.7 : p.shade); gl.uniform1f(P.u.u_tint, p.tint * 0.62);
      gl.drawArrays(gl.TRIANGLES, p.face[0], p.face[1]);
    }
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // lines
    P = this.pSeg; gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, mvp);
    gl.uniform2f(P.u.u_px, 2 / W, 2 / H);
    gl.uniform1f(P.u.u_floor, this.floor);
    slots(3);
    const bind = buf => {
      gl.bindBuffer(gl.ARRAY_BUFFER, buf);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
    };
    const unit = 300 / this.extents().D;   // 300 mm of depth, in clip units
    gl.depthMask(false);
    if (this.nGrid) {
      bind(this.bGrid);
      gl.uniform1f(P.u.u_grow, 1); gl.uniform1f(P.u.u_w, 1 * dpr); gl.uniform1f(P.u.u_bias, 0.02 * unit);
      gl.uniform4f(P.u.u_col, C.ink2[0], C.ink2[1], C.ink2[2], this.dark ? 0.22 : 0.2);
      gl.drawArrays(gl.TRIANGLES, 0, this.nGrid);
    }
    bind(this.bEdge);
    gl.uniform1f(P.u.u_w, 1.1 * dpr); gl.uniform1f(P.u.u_bias, 0.03 * unit);
    const a = this.dark ? 0.6 : 0.74, mix = (x, y, t) => x + (y - x) * t;
    for (const p of this.parts) {
      if (p.grow <= 0.002) continue;
      const t = p.tint * 0.8;
      gl.uniform1f(P.u.u_grow, p.grow);
      gl.uniform4f(P.u.u_col, mix(C.ink[0], C.red[0], t), mix(C.ink[1], C.red[1], t), mix(C.ink[2], C.red[2], t), a);
      gl.drawArrays(gl.TRIANGLES, p.edge[0], p.edge[1]);
    }
    gl.depthMask(true);
  }

  destroy() {
    const ext = this.gl.getExtension("WEBGL_lose_context");
    if (ext) ext.loseContext();
  }
}
