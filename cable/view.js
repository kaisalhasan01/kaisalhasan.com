// Engine-bay viewer: a small WebGL renderer that draws a voxel scene the way a
// technical illustration is drawn. Flat-toned faces, crease edges, an orthographic
// camera, and a cable with a paper-colored halo so crossings stay readable.
// Parts of the cable that are behind geometry are drawn dashed, like hidden lines.
// No dependencies.

const VS_FACE = `
attribute vec3 a_pos; attribute vec3 a_nrm;
uniform mat4 u_mvp; uniform vec3 u_tone;
varying float v_t;
void main(){
  gl_Position = u_mvp * vec4(a_pos, 1.0);
  vec3 n = abs(a_nrm);
  v_t = n.y * u_tone.x + n.x * u_tone.y + n.z * u_tone.z;
}`;
const FS_FACE = `
precision mediump float;
uniform vec3 u_paper; uniform vec3 u_ink;
varying float v_t;
void main(){ gl_FragColor = vec4(mix(u_paper, u_ink, v_t), 1.0); }`;

// A line segment drawn as a screen-space quad, so it has a real width in pixels.
const VS_SEG = `
attribute vec3 a_p0; attribute vec3 a_p1; attribute vec2 a_c;
uniform mat4 u_mvp; uniform vec2 u_px; uniform float u_w; uniform float u_bias;
varying float v_d;
void main(){
  vec4 c0 = u_mvp * vec4(a_p0, 1.0);
  vec4 c1 = u_mvp * vec4(a_p1, 1.0);
  vec2 d = (c1.xy - c0.xy) / u_px;
  float len = length(d);
  vec2 n = len > 1e-4 ? vec2(-d.y, d.x) / len : vec2(0.0, 1.0);
  vec4 c = mix(c0, c1, a_c.x);
  c.xy += n * a_c.y * u_w * 0.5 * u_px;
  c.z -= u_bias;
  v_d = a_c.x * len;
  gl_Position = c;
}`;
const FS_SEG = `
precision mediump float;
uniform vec4 u_col; uniform vec2 u_dash;
varying float v_d;
void main(){
  if (u_dash.y > 0.0 && mod(v_d, u_dash.y) > u_dash.x) discard;
  gl_FragColor = u_col;
}`;

const VS_PT = `
attribute vec3 a_pos;
uniform mat4 u_mvp; uniform float u_size; uniform float u_bias;
void main(){
  vec4 c = u_mvp * vec4(a_pos, 1.0);
  c.z -= u_bias;
  gl_Position = c;
  gl_PointSize = u_size;
}`;
const FS_PT = `
precision mediump float;
uniform vec4 u_col; uniform float u_ring;
void main(){
  vec2 p = gl_PointCoord * 2.0 - 1.0;
  float r = dot(p, p);
  if (r > 1.0) discard;
  if (u_ring > 0.0 && r < u_ring) discard;
  gl_FragColor = u_col;
}`;

function program(gl, vs, fs, attrs) {
  const mk = (type, src) => {
    const s = gl.createShader(type);
    gl.shaderSource(s, src); gl.compileShader(s);
    if (!gl.getShaderParameter(s, gl.COMPILE_STATUS)) throw new Error(gl.getShaderInfoLog(s) || "shader");
    return s;
  };
  const p = gl.createProgram();
  gl.attachShader(p, mk(gl.VERTEX_SHADER, vs)); gl.attachShader(p, mk(gl.FRAGMENT_SHADER, fs));
  attrs.forEach((name, i) => gl.bindAttribLocation(p, i, name));   // fixed slots, shared by all three programs
  gl.linkProgram(p);
  if (!gl.getProgramParameter(p, gl.LINK_STATUS)) throw new Error(gl.getProgramInfoLog(p) || "link");
  const loc = { a: {}, u: {} };
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_ATTRIBUTES); i < n; i++) { const x = gl.getActiveAttrib(p, i); loc.a[x.name] = gl.getAttribLocation(p, x.name); }
  for (let i = 0, n = gl.getProgramParameter(p, gl.ACTIVE_UNIFORMS); i < n; i++) { const x = gl.getActiveUniform(p, i); loc.u[x.name] = gl.getUniformLocation(p, x.name); }
  return { p, ...loc };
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

// 6 vertices per segment, 8 floats each: p0(3) p1(3) along(1) side(1)
function segmentArray(segs) {
  const out = new Float32Array(segs.length * 48);
  const C = [[0, -1], [1, -1], [1, 1], [0, -1], [1, 1], [0, 1]];
  let o = 0;
  for (const [a, b] of segs) for (const c of C) {
    out[o++] = a[0]; out[o++] = a[1]; out[o++] = a[2];
    out[o++] = b[0]; out[o++] = b[1]; out[o++] = b[2];
    out[o++] = c[0]; out[o++] = c[1];
  }
  return out;
}
const polySegs = pts => { const s = []; for (let i = 1; i < pts.length; i++) s.push([pts[i - 1], pts[i]]); return s; };
const flat = pts => { const a = new Float32Array(pts.length * 3); pts.forEach((p, i) => a.set(p, i * 3)); return a; };

export class BayView {
  constructor(canvas, opts = {}) {
    this.canvas = canvas;
    const gl = canvas.getContext("webgl", { antialias: true, alpha: false, preserveDrawingBuffer: !!opts.preserve });
    if (!gl) throw new Error("WebGL is not available");
    this.gl = gl;
    this.pFace = program(gl, VS_FACE, FS_FACE, ["a_pos", "a_nrm"]);
    this.pSeg = program(gl, VS_SEG, FS_SEG, ["a_p0", "a_p1", "a_c"]);
    this.pPt = program(gl, VS_PT, FS_PT, ["a_pos"]);
    this.buf = {};
    for (const k of ["face", "edge", "box", "ghost", "base", "rays", "hits", "cable", "joints", "marks"]) this.buf[k] = { b: gl.createBuffer(), n: 0 };
    this.az = opts.az ?? -0.85; this.el = opts.el ?? 0.6; this.zoom = opts.zoom ?? 1;
    this.size = [1, 1, 1]; this.center = [0, 0, 0]; this.radius = 1;
    this.show = { rays: true, ghost: true, base: false };
    this.start = null; this.goal = null; this.head = null;
    this.cableColor = "red";
    this.dirty = true;
    this.readTheme();
    this._lost = false;
    canvas.addEventListener("webglcontextlost", e => { e.preventDefault(); this._lost = true; });
  }

  readTheme() {
    const cs = getComputedStyle(this.canvas);
    const v = n => parseColor(cs.getPropertyValue(n));
    this.col = { paper: v("--bg2"), ink: v("--ink"), ink2: v("--ink2"), line: v("--line"), red: v("--red"), yellow: v("--yellow"), bg3: v("--bg3") };
    const lum = this.col.paper[0] * 0.3 + this.col.paper[1] * 0.59 + this.col.paper[2] * 0.11;
    this.dark = lum < 0.4;
    // tone = how far each face leans from paper toward ink: top, x-sides, z-sides
    this.tone = this.dark ? [0.19, 0.12, 0.075] : [0.035, 0.105, 0.17];
    this.dirty = true;
  }

  // scene: { size:[nx,ny,nz], solid:(x,y,z)=>boolean }
  setScene(scene) {
    const gl = this.gl, [nx, ny, nz] = scene.size, S = scene.solid;
    this.size = scene.size; this.solid = S;
    this.center = [(nx - 1) / 2, (ny - 1) / 2, (nz - 1) / 2];
    this.radius = 0.5 * Math.hypot(nx, ny, nz);
    // Half-extents that hold the volume at any azimuth and any allowed tilt, so the
    // picture does not change scale while it is turned.
    const diag = Math.hypot(nx, nz);
    this.fitW = 0.5 * diag; this.fitH = 0;
    for (let e = -0.2; e <= 1.41; e += 0.05) this.fitH = Math.max(this.fitH, 0.5 * (ny * Math.cos(e) + diag * Math.abs(Math.sin(e))));
    const inb = (x, y, z) => x >= 0 && y >= 0 && z >= 0 && x < nx && y < ny && z < nz;
    const sol = (x, y, z) => inb(x, y, z) && S(x, y, z);

    // faces between a solid cell and an empty one
    const f = [];
    const D = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    const quad = (x, y, z, d) => {
      const a = d[0] ? 0 : d[1] ? 1 : 2, u = (a + 1) % 3, w = (a + 2) % 3, s = d[a];
      const c = [x, y, z]; c[a] += 0.5 * s;
      const corner = (du, dw) => { const p = c.slice(); p[u] += du; p[w] += dw; return p; };
      const q = [corner(-.5, -.5), corner(.5, -.5), corner(.5, .5), corner(-.5, .5)];
      for (const i of [0, 1, 2, 0, 2, 3]) f.push(q[i][0], q[i][1], q[i][2], d[0], d[1], d[2]);
    };
    for (let x = 0; x < nx; x++) for (let y = 0; y < ny; y++) for (let z = 0; z < nz; z++) {
      if (!S(x, y, z)) continue;
      for (const d of D) if (!sol(x + d[0], y + d[1], z + d[2])) quad(x, y, z, d);
    }
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.face.b);
    gl.bufferData(gl.ARRAY_BUFFER, new Float32Array(f), gl.STATIC_DRAW);
    this.buf.face.n = f.length / 6;

    // crease edges: lattice lines where the surface turns a corner, merged into runs
    const segs = [], n3 = [nx, ny, nz];
    for (let a = 0; a < 3; a++) {
      const b = (a + 1) % 3, c = (a + 2) % 3;
      const at = (i, j, k) => { const p = [0, 0, 0]; p[a] = i; p[b] = j; p[c] = k; return sol(p[0], p[1], p[2]); };
      for (let j = 0; j <= n3[b]; j++) for (let k = 0; k <= n3[c]; k++) {
        let run = -1;
        for (let i = 0; i <= n3[a]; i++) {
          let crease = false;
          if (i < n3[a]) {
            const s00 = at(i, j - 1, k - 1), s10 = at(i, j, k - 1), s01 = at(i, j - 1, k), s11 = at(i, j, k);
            const n = s00 + s10 + s01 + s11;
            crease = n === 1 || n === 3 || (n === 2 && s00 === s11);
          }
          if (crease && run < 0) run = i;
          if (!crease && run >= 0) {
            const p0 = [0, 0, 0], p1 = [0, 0, 0];
            p0[a] = run - .5; p1[a] = i - .5; p0[b] = p1[b] = j - .5; p0[c] = p1[c] = k - .5;
            segs.push([p0, p1]); run = -1;
          }
        }
      }
    }
    this.fill("edge", segmentArray(segs), gl.STATIC_DRAW, 8);

    // outline of the routing volume
    const lo = [-.5, -.5, -.5], hi = [nx - .5, ny - .5, nz - .5], bs = [];
    const P = (i, j, k) => [i ? hi[0] : lo[0], j ? hi[1] : lo[1], k ? hi[2] : lo[2]];
    for (const [p, q] of [[[0, 0, 0], [1, 0, 0]], [[0, 0, 1], [1, 0, 1]], [[0, 1, 0], [1, 1, 0]], [[0, 1, 1], [1, 1, 1]],
    [[0, 0, 0], [0, 1, 0]], [[1, 0, 0], [1, 1, 0]], [[0, 0, 1], [0, 1, 1]], [[1, 0, 1], [1, 1, 1]],
    [[0, 0, 0], [0, 0, 1]], [[1, 0, 0], [1, 0, 1]], [[0, 1, 0], [0, 1, 1]], [[1, 1, 0], [1, 1, 1]]]) bs.push([P(...p), P(...q)]);
    this.fill("box", segmentArray(bs), gl.STATIC_DRAW, 8);
    this.dirty = true;
  }

  fill(name, arr, usage, stride) {
    const gl = this.gl, b = this.buf[name];
    gl.bindBuffer(gl.ARRAY_BUFFER, b.b);
    gl.bufferData(gl.ARRAY_BUFFER, arr, usage || gl.DYNAMIC_DRAW);
    b.n = arr.length / stride;
  }

  setEndpoints(start, goal) { this.start = start; this.goal = goal; this.marks(); }
  marks() {
    const pts = []; if (this.start) pts.push(this.start); if (this.goal) pts.push(this.goal);
    this.fill("marks", flat(pts), 0, 3); this.dirty = true;
  }
  setCable(points, color) {
    this.cableColor = color || "red";
    this.head = points.length ? points[points.length - 1] : null;
    this.fill("cable", segmentArray(polySegs(points)), 0, 8);
    this.fill("joints", flat(points), 0, 3);
    this.dirty = true;
  }
  setGhost(cells) { this.fill("ghost", segmentArray(polySegs(cells || [])), 0, 8); this.dirty = true; }
  setBaseline(points) { this.fill("base", segmentArray(polySegs(points || [])), 0, 8); this.dirty = true; }
  setRays(rays) {
    const segs = [], hits = [];
    for (const r of rays || []) {
      const e = [r.origin[0] + r.dir[0] * r.dist, r.origin[1] + r.dir[1] * r.dist, r.origin[2] + r.dir[2] * r.dist];
      segs.push([r.origin, e]); if (r.hit) hits.push(e);
    }
    this.fill("rays", segmentArray(segs), 0, 8);
    this.fill("hits", flat(hits), 0, 3);
    this.dirty = true;
  }

  // ---- camera ----
  frame() {
    const ca = Math.cos(this.az), sa = Math.sin(this.az), ce = Math.cos(this.el), se = Math.sin(this.el);
    return { right: [ca, 0, -sa], up: [-se * sa, ce, -se * ca], back: [ce * sa, se, ce * ca] };
  }
  extents() {
    const W = this.canvas.width || 1, H = this.canvas.height || 1, asp = W / H;
    const m = 1.06 / this.zoom;
    const hh = Math.max(this.fitH || 1, (this.fitW || 1) / asp) * m;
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
  // world point -> CSS pixel position inside the canvas box
  project(p) {
    const { right: r, up: u } = this.frame(), { hw, hh } = this.extents(), c = this.center;
    const d = [p[0] - c[0], p[1] - c[1], p[2] - c[2]];
    const x = (r[0] * d[0] + r[1] * d[1] + r[2] * d[2]) / hw, y = (u[0] * d[0] + u[1] * d[1] + u[2] * d[2]) / hh;
    const box = this.canvas.getBoundingClientRect();
    return [(x * .5 + .5) * box.width, (1 - (y * .5 + .5)) * box.height];
  }
  // CSS pixel position -> first solid cell under it and the free cell just in front of it
  pick(cx, cy) {
    const box = this.canvas.getBoundingClientRect();
    const x = (cx - box.left) / box.width * 2 - 1, y = 1 - (cy - box.top) / box.height * 2;
    const { right: r, up: u, back: b } = this.frame(), { hw, hh, D } = this.extents(), c = this.center;
    const o = [0, 1, 2].map(i => c[i] + r[i] * x * hw + u[i] * y * hh + b[i] * D + 0.5);   // +0.5: cells become [i, i+1)
    const d = [-b[0], -b[1], -b[2]], n = this.size;
    let t0 = 0, t1 = Infinity;
    for (let i = 0; i < 3; i++) {
      if (Math.abs(d[i]) < 1e-9) { if (o[i] < 0 || o[i] >= n[i]) return null; continue; }
      let a = (0 - o[i]) / d[i], e = (n[i] - o[i]) / d[i]; if (a > e) [a, e] = [e, a];
      t0 = Math.max(t0, a); t1 = Math.min(t1, e);
    }
    if (t0 >= t1) return null;
    let t = t0 + 1e-4;
    const cell = [0, 1, 2].map(i => Math.min(n[i] - 1, Math.max(0, Math.floor(o[i] + d[i] * t))));
    const step = d.map(v => v > 0 ? 1 : -1);
    const tMax = [0, 1, 2].map(i => Math.abs(d[i]) < 1e-9 ? Infinity : ((d[i] > 0 ? cell[i] + 1 : cell[i]) - o[i]) / d[i]);
    const tDelta = d.map(v => Math.abs(v) < 1e-9 ? Infinity : Math.abs(1 / v));
    let prev = null;
    for (let guard = 0; guard < 400; guard++) {
      if (this.solid(cell[0], cell[1], cell[2])) return { solid: cell.slice(), free: prev };
      prev = cell.slice();
      const a = tMax[0] < tMax[1] ? (tMax[0] < tMax[2] ? 0 : 2) : (tMax[1] < tMax[2] ? 1 : 2);
      cell[a] += step[a]; tMax[a] += tDelta[a];
      if (cell[a] < 0 || cell[a] >= n[a]) return null;
    }
    return null;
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

    // faces
    let P = this.pFace; gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, mvp);
    gl.uniform3fv(P.u.u_tone, this.tone); gl.uniform3fv(P.u.u_paper, C.paper); gl.uniform3fv(P.u.u_ink, C.ink);
    const slots = n => { for (let i = 0; i < 3; i++) i < n ? gl.enableVertexAttribArray(i) : gl.disableVertexAttribArray(i); };
    gl.bindBuffer(gl.ARRAY_BUFFER, this.buf.face.b);
    slots(2);
    gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 24, 0);
    gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 24, 12);
    gl.enable(gl.POLYGON_OFFSET_FILL); gl.polygonOffset(1, 1);
    gl.drawArrays(gl.TRIANGLES, 0, this.buf.face.n);
    gl.disable(gl.POLYGON_OFFSET_FILL);

    // lines
    P = this.pSeg; gl.useProgram(P.p);
    gl.uniformMatrix4fv(P.u.u_mvp, false, mvp);
    gl.uniform2f(P.u.u_px, 2 / W, 2 / H);
    const cell = 1 / this.extents().D;   // one grid cell of depth, in clip units
    const seg = (name, col, alpha, width, dash, bias) => {
      const b = this.buf[name]; if (!b.n) return;
      gl.useProgram(P.p);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.b);
      slots(3);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 32, 0);
      gl.vertexAttribPointer(1, 3, gl.FLOAT, false, 32, 12);
      gl.vertexAttribPointer(2, 2, gl.FLOAT, false, 32, 24);
      gl.uniform4f(P.u.u_col, col[0], col[1], col[2], alpha);
      gl.uniform1f(P.u.u_w, width * dpr);
      gl.uniform2f(P.u.u_dash, dash ? dash[0] * dpr : 0, dash ? dash[1] * dpr : 0);
      gl.uniform1f(P.u.u_bias, (bias || 0) * cell);
      gl.drawArrays(gl.TRIANGLES, 0, b.n);
    };
    const pts = (name, col, alpha, size, bias, ring) => {
      const b = this.buf[name]; if (!b.n) return;
      const Q = this.pPt; gl.useProgram(Q.p);
      gl.uniformMatrix4fv(Q.u.u_mvp, false, mvp);
      gl.bindBuffer(gl.ARRAY_BUFFER, b.b);
      slots(1);
      gl.vertexAttribPointer(0, 3, gl.FLOAT, false, 12, 0);
      gl.uniform4f(Q.u.u_col, col[0], col[1], col[2], alpha);
      gl.uniform1f(Q.u.u_size, size * dpr); gl.uniform1f(Q.u.u_bias, (bias || 0) * cell); gl.uniform1f(Q.u.u_ring, ring || 0);
      gl.drawArrays(gl.POINTS, 0, b.n);
    };
    const cab = this.cableColor === "fail" ? C.ink2 : C.red, w = 3.4;

    gl.depthMask(false);
    seg("box", C.ink2, 0.35, 1, [3, 7], 0);
    seg("edge", C.ink, this.dark ? 0.55 : 0.72, 1.1, null, 0.03);
    if (this.show.ghost) seg("ghost", C.ink2, 0.75, 1.3, [2, 6], 0.04);
    if (this.show.base) seg("base", C.ink, 0.9, 1.6, null, 0.04);
    if (this.show.rays) { seg("rays", C.ink2, 0.3, 1, null, 0.04); pts("hits", C.yellow, 1, 4.5, 0.06); }

    // hidden part of the cable, endpoints included
    gl.depthFunc(gl.GREATER);
    seg("cable", cab, 0.4, w * 0.7, [5, 9], 0);
    pts("marks", C.red, 0.35, 11, 0);
    gl.depthFunc(gl.LEQUAL);

    // Halo, then cable, both writing depth, so a nearer strand covers a farther one where they
    // cross. The halo sits most of a cell behind its own strand: closer than that and it would
    // bite into the neighbouring segments of the same strand wherever the cable recedes.
    gl.depthMask(true);
    seg("cable", C.paper, 1, w + 3.2, null, -0.85);
    pts("joints", C.paper, 1, w + 3.2, -0.85);
    seg("cable", cab, 1, w, null, 0.1);
    pts("joints", cab, 1, w, 0.1);
    gl.depthMask(false);

    // start and goal
    pts("marks", C.paper, 1, 15, 0.2);
    pts("marks", C.red, 1, 15, 0.22, 0.5);
    pts("marks", C.red, 1, 5, 0.24);
    gl.depthMask(true);
  }

  destroy() {
    const ext = this.gl.getExtension("WEBGL_lose_context");
    if (ext) ext.loseContext();
  }
}
