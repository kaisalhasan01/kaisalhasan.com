// The CATIA figure: a walkthrough of how the layout becomes a product in CATIA V5.
//   Layout    the placed components appear on the tile grid, seen from above
//   Route     the conveyor modules the planner routed appear, still as footprints
//   Skeleton  the plan is tilted into 3D (the skeleton part itself holds only points)
//   Build     one PowerCopy instance after the other, in the order of the product tree
//   Check     the finished product
// The geometry is the real product, exported from CATIA as STL. A caption above the figure says
// what each step does; the steps can be played, picked one by one or scrubbed with the slider.
// (The loop on the project card is a recording of the same timeline.)
import { LineView } from "./view.js";

const TXT = {
  en: {
    loading: "Loading the CATIA geometry (65 kB)",
    failed: "The 3D figure could not start in this browser. The picture shows the finished product.",
    count: (k, n) => `${k} of ${n} PowerCopy instances`,
    product: "Factory_demo-line.CATProduct",
    groups: { Floor: "Floor (not a PowerCopy)", Building: "Building", Stations: "Stations", Conveyor: "Conveyor" },
    parts: n => n === 1 ? "1 part" : `${n} parts`,
    kind: { slab: "floor slab", pillar: "pillar", robot: "robot arm", drill: "drill", xray: "X-ray tunnel", inlet: "conveyor start", outlet: "conveyor end", straight: "conveyor module, straight", turn: "conveyor module, 90° turn" },
    skeleton: "Origin and Ahead points for the stations, the pillars and the start of the conveyor",
    inst: (k, n) => `instance ${k} of ${n}`,
    play: "Play", pause: "Pause", again: "Play again", next: "Next step",
    slider: "Move through the walkthrough",
    stepsLabel: "Steps",
    steps: ["Layout", "Route", "Skeleton", "Build", "Check"],
    cap: {
      layout: "The layout file: eleven components placed on 500 mm tiles.",
      route: "The planner routes the conveyor from IN to OUT: a start piece, 34 modules and an end piece.",
      skeleton: "The builder writes a skeleton part: an Origin point and an Ahead point for each station and pillar, and one pair where the conveyor starts.",
      Building: "Each instance is a PowerCopy of one of ten templates. Its inputs are Origin, Ahead and the floor plane.",
      Stations: "For each instance the builder creates the part, pastes its points as a result with link and instantiates the PowerCopy.",
      Conveyor: "Each conveyor module starts on the output points of the module before it.",
      check: "After the build every part is measured in CATIA: 45 instances, none failed, every part on its tile, the top of the conveyor at 800 mm.",
    },
    tip: "Drag to rotate",
    a11y: "3D figure: a factory layout becomes a product in CATIA V5, step by step. Arrow keys turn the view.",
    tree: "Product tree",
  },
  sv: {
    loading: "Laddar CATIA-geometrin (65 kB)",
    failed: "3D-figuren kunde inte starta i den här webbläsaren. Bilden visar den färdiga produkten.",
    count: (k, n) => `${k} av ${n} PowerCopy-instanser`,
    product: "Factory_demo-line.CATProduct",
    groups: { Floor: "Golv (ingen PowerCopy)", Building: "Byggnad", Stations: "Stationer", Conveyor: "Transportband" },
    parts: n => n === 1 ? "1 del" : `${n} delar`,
    kind: { slab: "golvplatta", pillar: "pelare", robot: "robotarm", drill: "borrstation", xray: "röntgentunnel", inlet: "bandets början", outlet: "bandets slut", straight: "bandmodul, rak", turn: "bandmodul, 90° sväng" },
    skeleton: "Origin- och Ahead-punkter för stationerna, pelarna och bandets början",
    inst: (k, n) => `instans ${k} av ${n}`,
    play: "Spela upp", pause: "Pausa", again: "Spela upp igen", next: "Nästa steg",
    slider: "Flytta dig genom stegen",
    stepsLabel: "Steg",
    steps: ["Layout", "Dragning", "Skelett", "Bygge", "Kontroll"],
    cap: {
      layout: "Layoutfilen: elva komponenter placerade på rutor på 500 × 500 mm.",
      route: "Planeraren drar bandet från IN till OUT: en startdel, 34 moduler och en slutdel.",
      skeleton: "Byggprogrammet skapar en skelettdel: en Origin-punkt och en Ahead-punkt för varje station och pelare, och ett par där bandet börjar.",
      Building: "Varje instans är en PowerCopy av en av tio mallar. Indata är Origin, Ahead och golvplanet.",
      Stations: "För varje instans skapar byggprogrammet delen, klistrar in punkterna som resultat med länk och instansierar mallens PowerCopy.",
      Conveyor: "Varje bandmodul börjar i utpunkterna på föregående modul.",
      check: "Efter bygget mäts varje del i CATIA: 45 instanser, ingen misslyckad, varje del på sin ruta, bandets ovansida på 800 mm höjd.",
    },
    tip: "Dra för att vrida",
    a11y: "3D-figur: en fabrikslayout blir en produkt i CATIA V5, steg för steg. Piltangenterna vrider vyn.",
    tree: "Produktträd",
  },
};

let asset = null;
function loadModel() {
  if (!asset) {
    asset = fetch(new URL("demo-line.bin", import.meta.url)).then(r => { if (!r.ok) throw new Error("demo-line.bin"); return r.arrayBuffer(); });
    asset.catch(() => { asset = null; });
  }
  return asset;
}

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const clamp = x => Math.max(0, Math.min(1, x)), ease = x => 1 - Math.pow(1 - clamp(x), 3), smooth = x => { x = clamp(x); return x * x * (3 - 2 * x); };
const SHADE = { Floor: 0, Building: 0.035, Stations: 0.1, Conveyor: 0.2 };

// A part that is placed but not built yet is drawn as its footprint: this fraction of its height.
export const FLAT = 0.012;
// The two views: the plan seen straight from above, and the view the product is built in.
export const PLAN = { az: 0, el: Math.PI / 2 - 0.0005 }, ISO = { az: -0.62, el: 0.6 };
// How long everything takes, in seconds. PACE is the figure on the page, where each caption
// needs time to be read; LOOP_PACE is the short recording on the project card.
const PACE = { lead: 0.5, place: 0.2, hold1: 0.8, route: 0.075, hold2: 0.9, tilt: 1.8, hold3: 2.0, gap: { Building: 1.1, Stations: 0.9, Conveyor: 0.11 }, grow: 0.42, tail: 1.3 };
export const LOOP_PACE = { lead: 0.35, place: 0.13, hold1: 0.3, route: 0.055, hold2: 0.45, tilt: 1.4, hold3: 0.1, gap: { Building: 0.16, Stations: 0.2, Conveyor: 0.07 }, grow: 0.4, tail: 0.5 };

function kindOf(p) {
  const k = p.name.split("_").pop();
  if (p.group === "Floor") return "slab";
  if (k === "IN") return "inlet";
  if (k === "OUT") return "outlet";
  if (k[0] === "P") return "pillar";
  if (k[0] === "R") return "robot";
  if (k[0] === "D") return "drill";
  if (k[0] === "X") return "xray";
  return p.triangles > 120 ? "turn" : "straight";
}
const isModule = p => p.kind === "straight" || p.kind === "turn";

// When each part is placed on the plan and when it is built. The slab is there from the start.
// On the plan: the conveyor's two ends, then the building, then the stations, as in the layout
// file; after them the modules of the route from IN to OUT. The build follows the product tree.
// Returns the instance list, the start time of each chapter and the total length.
export function makeTimeline(parts, pace = PACE) {
  const inst = [];
  parts.forEach((p, i) => {
    p.shade = SHADE[p.group] || 0; p.kind = kindOf(p);
    if (p.group === "Floor") { p.plan = p.at = -1; return; }
    p.k = inst.length + 1; inst.push(i);
  });
  const rank = p => p.kind === "inlet" ? 0 : p.kind === "outlet" ? 1 : p.group === "Building" ? 2 : 3;
  const mine = inst.map(i => parts[i]);
  const placed = mine.filter(p => !isModule(p)).sort((a, b) => rank(a) - rank(b)), modules = mine.filter(isModule);
  let t = pace.lead;
  for (const p of placed) { p.plan = t; t += pace.place; }
  t += pace.hold1; const route = t;
  for (const p of modules) { p.plan = t; t += pace.route; }
  t += pace.hold2; const skeleton = t;
  t += pace.tilt + pace.hold3; const build = t;
  for (const p of mine) { p.at = t; t += pace.gap[p.group] || 0.2; }
  const lastAt = mine[mine.length - 1].at;
  return { inst, pace, placed: placed.length, modules: modules.length, ch: [0, route, skeleton, build, lastAt + 0.8], end: lastAt + pace.tail };
}
// How everything looks at time T: every part's height and how red it still is, the newest
// built instance, how many are built, the chapter (0 to 4) and the camera.
export function poseAt(parts, tl, T) {
  let last = -1, n = 0;
  parts.forEach((p, i) => {
    if (p.at < 0) { p.grow = 1; p.tint = 0; return; }
    if (T < p.plan) { p.grow = 0; p.tint = 0; return; }
    if (T < p.at) { p.grow = FLAT; p.tint = 1 - clamp((T - p.plan - 0.25) / 0.6); return; }
    p.grow = FLAT + (1 - FLAT) * ease((T - p.at) / tl.pace.grow);
    p.tint = 1 - clamp((T - p.at - 0.3) / 0.75);
    last = i; n++;
  });
  const k = smooth((T - tl.ch[2]) / tl.pace.tilt);
  let chapter = 0; while (chapter < 4 && T >= tl.ch[chapter + 1]) chapter++;
  return { last, n, chapter, cam: { az: PLAN.az + (ISO.az - PLAN.az) * k, el: PLAN.el + (ISO.el - PLAN.el) * k } };
}

// calm: nothing starts by itself (reduced motion, or the page's "?still" flag)
// resume: { T, playing } from state() of an earlier mount, when the page is drawn again in the other language
export function mountLine(root, { lang = "en", fallback = "", calm = matchMedia("(prefers-reduced-motion: reduce)").matches, resume = null } = {}) {
  const t = TXT[lang] || TXT.en;
  root.textContent = "";
  root.classList.add("l3", "l3-page");

  // In reading and tab order: the steps, what the current step does, the drawing, its controls, the product tree.
  // (On a wide screen the tree sits beside the drawing; on a phone its counter sits above the controls.)
  const steps = el("div", "l3-steps"); steps.setAttribute("role", "group"); steps.setAttribute("aria-label", t.stepsLabel);
  const stepBtns = t.steps.map((name, i) => { const b = el("button", null, name); b.type = "button"; b.onclick = () => goChapter(i); steps.append(b); return b; });
  const cap = el("p", "lab-status l3-status", t.loading), live = el("p", "lab-live"); live.setAttribute("aria-live", "polite");
  const stage = el("div", "l3-stage");
  const canvas = el("canvas"); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", t.a11y); canvas.tabIndex = 0;
  const tagIn = el("span", "lab-tag", "IN"), tagOut = el("span", "lab-tag", "OUT");
  const tip = el("div", "l3-tip"); tip.hidden = true;
  stage.append(canvas, tagIn, tagOut, tip, el("span", "lab-tip", t.tip));
  const count = el("p", "l3-count", " "), now = el("p", "l3-now");
  const tree = el("ol", "l3-tree"); tree.setAttribute("aria-label", t.tree);
  const side = el("div", "l3-side"); side.append(count, now, tree);
  const playBtn = el("button", "btn", t.play); playBtn.type = "button";
  const slider = el("input", "l3-slider"); slider.type = "range"; slider.min = 0; slider.max = 1; slider.step = 0.05; slider.value = 0; slider.setAttribute("aria-label", t.slider);
  const bar = el("div", "l3-bar"); bar.append(playBtn, slider);
  const controls = [playBtn, slider, ...stepBtns]; controls.forEach(c => { c.disabled = true; });   // until the model is in
  root.append(steps, cap, stage, bar, side);
  if (fallback) { const im = el("img", "lab-fallback"); im.src = fallback; im.alt = ""; im.loading = "lazy"; root.append(im); }
  root.append(live);

  let view = null, disposed = false, raf = 0, active = false, parts = null;
  let tl = null, inst = [], N = 0, T = 0, playing = false, started = false, lastT = 0;
  let dragging = null, hlGroup = null, hlPart = -1, camAuto = true, capKey = null;
  const cleanup = [];
  const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
  const fail = () => { disposed = true; playing = false; root.classList.add("lab-failed"); cap.textContent = t.failed; stop(); };
  try { view = new LineView(canvas, ISO); } catch (e) { fail(); return { destroy() { } }; }
  const seen = () => { const r = root.getBoundingClientRect(); return document.visibilityState === "visible" && r.bottom > 0 && r.top < innerHeight; };

  // ---- timeline ----
  function apply() {
    const { last, n, chapter, cam } = poseAt(parts, tl, T);
    if (camAuto) { view.az = cam.az; view.el = cam.el; }
    stage.classList.toggle("l3-plan", camAuto && chapter < 2);   // the plan steps are not for turning
    parts.forEach((p, i) => { if ((hlGroup && p.group === hlGroup) || i === hlPart) p.tint = Math.max(p.tint, 0.5); });
    view.dirty = true;
    count.textContent = t.count(n, N);
    if (document.activeElement !== slider || playing) slider.value = T;
    const p = chapter === 3 && last >= 0 ? parts[last] : null;   // the instance being built
    slider.setAttribute("aria-valuetext", t.steps[chapter] + (p ? ", " + t.inst(n, N) + ", " + t.kind[p.kind] : ""));
    now.textContent = "";
    if (p) now.append(el("span", "mono", p.name), document.createTextNode(", " + t.kind[p.kind]));
    else now.append(el("span", "mono", chapter === 4 ? t.product : " "));
    // the caption says what this step does; while building it follows the group being built
    const key = chapter === 3 ? (p ? p.group : "Building") : ["layout", "route", "skeleton", "", "check"][chapter];
    if (key !== capKey) { capKey = key; cap.textContent = t.cap[key]; }
    stepBtns.forEach((b, i) => { if (i === chapter) b.setAttribute("aria-current", "step"); else b.removeAttribute("aria-current"); });
    // the group being built, or the one under the pointer, is the current row of the tree
    const g = hlGroup || (p ? p.group : null);
    for (const b of tree.querySelectorAll("button")) {
      const on = b.dataset.g === g; b.classList.toggle("on", on);
      if (on) b.setAttribute("aria-current", "true"); else b.removeAttribute("aria-current");
    }
  }
  function setPlaying(on) {
    if (on !== playing) {
      playing = on; root.classList.toggle("l3-playing", on);
      root.dispatchEvent(new CustomEvent(on ? "figureplay" : "figurestop", { bubbles: true }));   // the page stops its clips, or lets them go on
    }
    playBtn.textContent = calm ? t.next : on ? t.pause : (T >= tl.end - 0.01 ? t.again : t.play);
    if (on) wake();
  }
  function finish() { T = tl.end; setPlaying(false); live.textContent = t.cap.check; }
  function restart() { T = 0; camAuto = true; setPlaying(true); }
  // Show the state at time x without playing (the slider, the tree, and the steps with reduced motion).
  function show(x) { T = Math.max(0, Math.min(tl.end, x)); setPlaying(false); active = seen(); drawNow(); }
  // A step button plays from the start of that step, in the figure's own view. With reduced motion
  // it shows the step when it is done, as a still.
  function goChapter(i) {
    if (!tl) return;
    camAuto = true; active = seen();
    if (i === 4) { show(tl.end); live.textContent = cap.textContent; return; }
    if (calm) { show(i === 3 ? parts.find(p => p.group === "Conveyor").at : tl.ch[i + 1] - 0.05); live.textContent = cap.textContent; return; }
    T = tl.ch[i];
    setPlaying(true); drawNow();
  }
  // With reduced motion the button does not play: it shows the next step as a still, and after the last one the first.
  function nextStill() { const { chapter } = poseAt(parts, tl, T); goChapter(T >= tl.end - 0.01 ? 0 : chapter + 1); }

  // ---- loop ----
  function tick(nowMs) {
    raf = 0;
    if (disposed || !active) return;
    const dt = Math.min(0.1, (nowMs - (lastT || nowMs)) / 1000); lastT = nowMs;
    if (playing) { T += dt; if (T >= tl.end) finish(); }
    apply(); view.render(); place();
    if (playing || dragging) raf = requestAnimationFrame(tick);
  }
  function wake() { if (!raf && active && !disposed && parts) { lastT = 0; raf = requestAnimationFrame(tick); } }
  function place() {
    for (const [tag, key] of [[tagIn, "inlet"], [tagOut, "outlet"]]) {
      const p = parts && parts.find(q => q.kind === key);
      if (!p || p.grow <= 0.002) { tag.style.display = "none"; continue; }
      const [x, y] = view.project([(p.box[0][0] + p.box[1][0]) / 2, view.floor + (p.box[1][1] - view.floor) * p.grow, (p.box[0][2] + p.box[1][2]) / 2]);
      tag.style.display = ""; tag.style.transform = `translate(${Math.round(x - 12)}px, ${Math.round(y - 30)}px)`;
    }
  }
  function drawNow() { if (view && parts && !raf) { apply(); view.render(); place(); } }

  // ---- pointer: a drag turns the line, the pointer names the part under it ----
  // The canvas keeps the pointer from the press on, so a release outside it still ends the drag.
  // Once the visitor has turned the view it stays theirs, until they start a step or play again.
  const down = e => {
    active = seen(); if (e.button || (dragging && dragging.id !== e.pointerId)) return;
    dragging = { x: e.clientX, y: e.clientY, az: 0, el: 0, moved: false, id: e.pointerId };
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { }
  };
  const move = e => {
    if (dragging && e.pointerId === dragging.id && e.pointerType === "mouse" && !e.buttons) dragging = null;
    if (dragging && e.pointerId === dragging.id) {
      const dx = e.clientX - dragging.x, dy = e.clientY - dragging.y;
      if (!dragging.moved && Math.hypot(dx, dy) < 5) return;
      if (!dragging.moved) {   // the drag starts here, from the view as it is at this moment
        dragging.moved = true; camAuto = false; dragging.az = view.az; dragging.el = view.el; dragging.x = e.clientX; dragging.y = e.clientY;
        root.classList.add("lab-touched"); hover(null); wake(); return;
      }
      view.az = dragging.az - dx * 0.008;
      if (e.pointerType !== "touch") view.el = view.clampEl(dragging.el + dy * 0.006);
      view.dirty = true; wake(); drawNow();
    } else if (e.pointerType === "mouse" && parts) hover(e);
  };
  const up = e => {
    if (!dragging || e.pointerId !== dragging.id) return;
    const wasClick = !dragging.moved; dragging = null;
    if (wasClick && parts) hover(e);
  };
  function hover(e) {
    const i = e ? view.pick(e.clientX, e.clientY) : -1;
    if (i === hlPart && (i < 0 || !e)) { if (i < 0) tip.hidden = true; return; }
    hlPart = i;
    if (i < 0) tip.hidden = true;
    else {
      const p = parts[i], box = stage.getBoundingClientRect();
      tip.textContent = "";
      tip.append(el("b", "mono", p.name), document.createTextNode(" " + t.kind[p.kind] + (p.k ? ", " + t.inst(p.k, N) : "")));
      tip.hidden = false;
      const x = Math.min(box.width - 12, Math.max(12, e.clientX - box.left)), y = e.clientY - box.top;
      tip.style.left = x + "px"; tip.style.top = y + "px";
      tip.classList.toggle("flip", x > box.width * 0.62);
    }
    drawNow();
  }
  canvas.addEventListener("pointerdown", down); canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  const endDrag = e => { if (dragging && e.pointerId === dragging.id) dragging = null; };
  canvas.addEventListener("pointercancel", endDrag); canvas.addEventListener("lostpointercapture", endDrag);
  canvas.addEventListener("pointerleave", e => { if (!dragging && e.pointerType === "mouse") hover(null); });
  canvas.addEventListener("keydown", e => {
    const d = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
    if (!d || !parts) return;
    e.preventDefault(); root.classList.add("lab-touched"); camAuto = false;
    view.az += d[0]; view.el = view.clampEl(view.el + d[1]);
    active = seen(); drawNow();
  });
  // a lost WebGL context is not restored: show the still picture instead of an empty box
  canvas.addEventListener("webglcontextlost", () => { if (!disposed) fail(); });

  // ---- controls ----
  playBtn.onclick = () => { if (!parts) return; active = seen(); if (calm) { nextStill(); return; } if (playing) setPlaying(false); else if (T >= tl.end - 0.01) restart(); else setPlaying(true); drawNow(); };
  // a clip that starts while the walkthrough plays takes over: one thing moves at a time
  const onVideo = e => { if (e.target.tagName === "VIDEO" && playing) { setPlaying(false); drawNow(); } };
  document.addEventListener("play", onVideo, true); cleanup.push(() => document.removeEventListener("play", onVideo, true));
  slider.oninput = () => { if (parts) show(+slider.value); };
  // From the keyboard the slider goes one event at a time: the end of each of the first three
  // steps, then one instance per press. Page Up and Page Down go a whole step. Dragging stays fine.
  slider.addEventListener("keydown", e => {
    const dir = { ArrowRight: 1, ArrowUp: 1, ArrowLeft: -1, ArrowDown: -1, PageUp: 2, PageDown: -2 }[e.key];
    if (!dir || !tl) return;
    e.preventDefault();
    const ends = [0, tl.ch[1] - 0.05, tl.ch[2] - 0.05, tl.ch[3] - 0.05];
    // an instance is shown as far built as it gets before the next one starts, so the count names it
    const ats = inst.map(i => parts[i].at), built = ats.map((a, k) => Math.min(a + tl.pace.grow, (ats[k + 1] ?? Infinity) - 0.01));
    const stops = Math.abs(dir) === 2 ? [...ends, tl.end] : [...ends, ...built, tl.end];
    const x = dir > 0 ? stops.find(v => v > T + 0.005) : [...stops].reverse().find(v => v < T - 0.005);
    if (x != null) { camAuto = true; show(x); slider.value = T; }
  });
  function buildTree() {
    tree.textContent = "";
    for (const g of ["Floor", "Building", "Stations", "Conveyor"]) {
      const mine = parts.filter(p => p.group === g); if (!mine.length) continue;
      const li = el("li"), b = el("button"); b.type = "button"; b.dataset.g = g;
      b.append(el("span", "mono", "demo-line_" + g), el("small", null, `${t.groups[g]}, ${t.parts(mine.length)}`));
      const on = () => { hlGroup = g; drawNow(); }, off = () => { if (hlGroup === g) { hlGroup = null; drawNow(); } };
      b.addEventListener("pointerenter", on); b.addEventListener("pointerleave", off); b.addEventListener("focus", on); b.addEventListener("blur", off);
      // a click shows the product with this group just built (the floor: before anything is built)
      b.onclick = () => { const at = Math.max(-1, ...mine.map(p => p.at)); camAuto = true; show(at < 0 ? tl.ch[3] - 0.05 : at + tl.pace.grow + 0.3); hlGroup = g; drawNow(); };
      li.append(b); tree.append(li);
    }
    // the skeleton has no solid geometry: it holds the points the instances are placed on
    const li = el("li", "l3-skel"); li.append(el("span", "mono", "demo-line_Skeleton"), el("small", null, t.skeleton)); tree.append(li);
  }

  // ---- lifecycle ----
  // The walkthrough plays once, the first time most of the drawing is in view.
  const onSight = () => {
    if (disposed) return;
    active = seen();
    if (!active) { stop(); return; }
    if (!started && parts) { const r = stage.getBoundingClientRect(); if (r.top < innerHeight * 0.6 && r.bottom > innerHeight * 0.2) { started = true; if (calm) show(tl.end); else restart(); } }
    wake(); drawNow();
  };
  const io = new IntersectionObserver(onSight, { threshold: [0, 0.25, 0.5, 0.75, 1] });
  io.observe(stage); cleanup.push(() => io.disconnect());
  // the observer reports at a few fixed points; until the walkthrough has started, scrolling asks too
  const onScroll = () => { if (started || disposed) removeEventListener("scroll", onScroll); else onSight(); };
  addEventListener("scroll", onScroll, { passive: true }); cleanup.push(() => removeEventListener("scroll", onScroll));
  document.addEventListener("visibilitychange", onSight); cleanup.push(() => document.removeEventListener("visibilitychange", onSight));
  const retheme = () => { if (view) { view.readTheme(); drawNow(); } };
  const mo = new MutationObserver(retheme); mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] }); cleanup.push(() => mo.disconnect());
  const mq = matchMedia("(prefers-color-scheme: dark)"); mq.addEventListener?.("change", retheme); cleanup.push(() => mq.removeEventListener?.("change", retheme));
  const ro = new ResizeObserver(drawNow); ro.observe(stage); cleanup.push(() => ro.disconnect());

  loadModel().then(buf => {
    if (disposed) return;
    parts = view.setModel(buf);
    tl = makeTimeline(parts); inst = tl.inst; N = inst.length;
    slider.max = tl.end.toFixed(2);
    buildTree(); controls.forEach(c => { c.disabled = false; });
    root.classList.add("lab-ready");
    if (resume) { started = true; T = Math.max(0, Math.min(tl.end, +resume.T || 0)); }   // stay where it was
    else T = tl.end;   // until it plays, the finished line is what you see
    apply();
    playBtn.textContent = calm ? t.next : t.play;
    drawNow(); onSight();
    if (resume) setPlaying(!!resume.playing && !calm);
  }).catch(e => { console.error(e); if (!disposed) fail(); });

  return {
    destroy() { disposed = true; playing = false; root.classList.remove("l3-playing"); stop(); cleanup.forEach(f => f()); try { view.destroy(); } catch (_) { } },
    state() { return tl && started ? { T, playing } : null; },   // null until the walkthrough has started once
  };
}
