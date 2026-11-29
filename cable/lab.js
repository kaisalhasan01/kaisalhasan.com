// The cable-routing figure: the trained policy routing cables through the voxelized
// engine-bay model, computed in the visitor's browser. Two modes:
//   "home": draws one benchmark route and then rests; a button asks for the next one.
//   "lab":  the visitor moves the endpoints, adds obstacles and can run the whole test.
import { BayView } from "./view.js";
import { Policy, GridWorld, routeSteps, routeAll, classicalRoute } from "./engine.js";

const TXT = {
  en: {
    loading: "Loading the trained model (0.4 MB)",
    failed: home => "The live demo could not start in this browser. " + (home ? "The project page has recordings of the agent." : "The recordings further down this page show the agent in its training arena."),
    route: (i, n, mm, set) => (set > 1 ? `Set ${set}, test route ${i} of ${n}` : `Test route ${i} of ${n}`) + (mm ? `, ${mm} mm cells` : ""),
    own: "Your route",
    step: s => `step ${s}`,
    step2: s => `second try from B, step ${s}`,
    ok: (len, opt) => `Reached B with ${len} mm of cable. The guide route, which cannot cut corners, is ${opt} mm.`,
    okHome: len => `Reached B with ${len} mm of cable.`,
    fail: (steps, why) => `Stopped after ${steps} steps without reaching B: ${why}.`,
    failHome: "The agent did not reach B.",
    okFlip: len => `The agent failed from A, so it tried again from B and reached A with ${len} mm of cable.`,
    failBoth: "The agent failed from both A and B. The classical route, which reaches B, is now drawn.",
    noroute: "There is no free route between A and B with these blocks.",
    noway: "No free route reaches that spot. A and B stay where they were.",
    noblock: "A block there would leave no free route between A and B, so it was not added.",
    nearEnd: "A block cannot go right next to A or B.",
    sameSpot: "A and B cannot be in the same cell.",
    why: { "crashed (collided)": "it hit an obstacle or its own cable", timeout: "it ran out of steps" },
    next: "Next route", replay: "Replay", randomAB: "Random A and B", runall: n => `Run all ${n} test routes`, showfail: "Show a failed route", lab: "Open the lab",
    click: "Click in the model to", moveB: "move B", moveA: "move A", block: "add or remove a block",
    clickHelp: "Drag to turn the view. Every change starts a new route. If the agent fails on a route of your own, it tries once more from B. The 90 test routes get one try.",
    show: "Show", rays: "Sensor rays", ghost: "Guide route", base: "Classical route",
    showHelp: "These only change what is drawn. The agent always gets the guide route as its hint.",
    more: "Cell size and route set",
    cell: "Cell size", cellHelp: "The same engine bay at three grid resolutions. The 90 test routes are split evenly, 30 on each grid. On a finer grid each step is shorter, so a route takes more steps.",
    set: "Route set", setName: i => `Set ${i}`, setHelp: "Set 1 and Set 2 are the two rows of the results table below. Set 2 has 90 new pairs of start and end points, as a re-check.",
    tip: "Drag to rotate",
    tally: (k, n) => `${k} of ${n} solved so far`,
    done: (k, n, ms) => `${k} of ${n} test routes solved. Computed in ${ms} ms in this browser.`,
    failures: "Replay a failed route:",
    a11y: "3D figure: a trained agent routing a cable through a simplified engine-bay model. Arrow keys turn the view.",
    a11yLab: "Moving A, B or a block by hand needs a mouse or a touch screen. The buttons below, including Random A and B, work from the keyboard.",
  },
  sv: {
    loading: "Laddar den tränade modellen (0,4 MB)",
    failed: home => "3D-figuren kunde inte starta i den här webbläsaren. " + (home ? "På projektsidan finns inspelningar av agenten." : "Inspelningarna längre ner på sidan visar agenten i träningsarenan."),
    route: (i, n, mm, set) => (set > 1 ? `Uppsättning ${set}, testrutt ${i} av ${n}` : `Testrutt ${i} av ${n}`) + (mm ? `, celler på ${mm} mm` : ""),
    own: "Din rutt",
    step: s => `steg ${s}`,
    step2: s => `andra försöket från B, steg ${s}`,
    ok: (len, opt) => `Framme vid B med ${len} mm kabel. Hjälprutten, som inte kan gena, är ${opt} mm.`,
    okHome: len => `Framme vid B med ${len} mm kabel.`,
    fail: (steps, why) => `Stannade efter ${steps} steg utan att nå B: ${why}.`,
    failHome: "Agenten nådde inte fram till B.",
    okFlip: len => `Agenten kom inte fram från A, så den startade om från B och nådde A med ${len} mm kabel.`,
    failBoth: "Agenten kom inte fram, varken från A eller från B. Den klassiska rutten, som nu visas, når B.",
    noroute: "Det finns ingen fri väg mellan A och B med de här blocken.",
    noway: "Dit går ingen fri väg. A och B står kvar där de var.",
    noblock: "Ett block där skulle spärra vägen mellan A och B, så det lades inte till.",
    nearEnd: "Ett block kan inte ligga direkt intill A eller B.",
    sameSpot: "A och B kan inte ligga i samma cell.",
    why: { "crashed (collided)": "den körde in i ett hinder eller sin egen kabel", timeout: "den hann inte fram innan stegen tog slut" },
    next: "Nästa rutt", replay: "Spela upp igen", randomAB: "Slumpa A och B", runall: n => `Kör alla ${n} testrutter`, showfail: "Visa en rutt den inte klarar", lab: "Öppna labbet",
    click: "Klicka i modellen för att", moveB: "flytta B", moveA: "flytta A", block: "lägga till eller ta bort ett block",
    clickHelp: "Dra för att vrida vyn. Varje ändring startar en ny rutt. Kommer agenten inte fram på en egen rutt gör den ett nytt försök från B. De 90 testrutterna får ett försök.",
    show: "Visa", rays: "Sensorstrålar", ghost: "Hjälprutt", base: "Klassisk rutt",
    showHelp: "De här ändrar bara vad som ritas. Agenten får alltid hjälprutten som ledtråd.",
    more: "Cellstorlek och ruttuppsättning",
    cell: "Cellstorlek", cellHelp: "Samma motorrum i tre upplösningar. De 90 testrutterna är jämnt fördelade, 30 på varje rutnät. I ett finare rutnät är varje steg kortare, så en rutt kräver fler steg.",
    set: "Ruttuppsättning", setName: i => `Uppsättning ${i}`, setHelp: "Uppsättning 1 och 2 är de två raderna i resultattabellen nedan. Uppsättning 2 har 90 nya par av start- och slutpunkter, som kontroll.",
    tip: "Dra för att vrida",
    tally: (k, n) => `${k} av ${n} lösta hittills`,
    done: (k, n, ms) => `${k} av ${n} testrutter lösta. Det tog ${ms} ms i den här webbläsaren.`,
    failures: "Spela upp en misslyckad rutt:",
    a11y: "3D-figur: en tränad agent drar en kabel genom en förenklad motorrumsmodell. Piltangenterna vrider vyn.",
    a11yLab: "Att flytta A, B eller ett block för hand kräver mus eller pekskärm. Knappen Slumpa A och B och de andra knapparna nedan fungerar med tangentbordet.",
  },
};

let assets = null;
function loadAssets() {
  if (!assets) {
    const at = f => new URL(f, import.meta.url);
    assets = Promise.all([
      fetch(at("policy.f32")).then(r => { if (!r.ok) throw new Error("policy.f32"); return r.arrayBuffer(); }),
      fetch(at("scenes.json")).then(r => { if (!r.ok) throw new Error("scenes.json"); return r.json(); }),
    ]).then(([buf, data]) => ({ policy: new Policy(buf), data }));
    assets.catch(() => { assets = null; });
  }
  return assets;
}

const el = (tag, cls, text) => { const e = document.createElement(tag); if (cls) e.className = cls; if (text != null) e.textContent = text; return e; };
const num = (v, lang) => Math.round(v).toLocaleString(lang === "sv" ? "sv-SE" : "en-US");

export function mountLab(root, { mode = "lab", lang = "en", fallback = "", poster = "", first = 12, calm = matchMedia("(prefers-reduced-motion: reduce)").matches } = {}) {
  const t = TXT[lang] || TXT.en, home = mode === "home";
  root.textContent = "";
  root.classList.add("lab", home ? "lab-home" : "lab-full");

  const stage = el("div", "lab-stage");
  const canvas = el("canvas"); canvas.setAttribute("role", "img"); canvas.setAttribute("aria-label", home ? t.a11y : t.a11y + " " + t.a11yLab); canvas.tabIndex = 0;
  const tagA = el("span", "lab-tag", "A"), tagB = el("span", "lab-tag", "B");
  const status = el("p", "lab-status"); status.textContent = t.loading;
  const live = el("p", "lab-live"); live.setAttribute("aria-live", "polite");   // only finished results are read out
  const tip = el("span", "lab-tip", t.tip);
  if (poster) { const im = el("img", "lab-poster"); im.src = poster; im.alt = ""; stage.append(im); }
  stage.append(canvas, tagA, tagB, tip);
  const bar = el("div", "lab-bar");
  root.append(stage, status, live, bar);
  const ghostRow = (cls, inner) => { const r = el("div", cls), x = el("span", inner, "\u00a0"); x.style.visibility = "hidden"; r.append(x); return r; };
  bar.append(ghostRow("lab-row", "btn"));
  if (!home) { const d = el("details", "lab-more"), sm = el("summary", null, "\u00a0"); sm.style.visibility = "hidden"; d.append(sm); bar.append(ghostRow("lab-opts lab-cols", "chip"), d); }
  if (fallback) { const im = el("img", "lab-fallback"); im.src = fallback; im.alt = ""; im.loading = "lazy"; root.insertBefore(im, status); }

  let view = null, disposed = false, raf = 0, active = false;
  let A = null, S = null, set = null;     // assets, current scene, current route set
  let world = null, blocks = [];
  let ri = -1, start = null, goal = null, custom = false;
  let gen = null, acc = 0, lastT = 0, rate = home ? 26 : 30;
  let tool = "goal", sway = !calm, az0 = -0.85, swayT = 0, batch = null;
  const cleanup = [];
  // One thing moves at a time on the page. While this figure draws a route (or runs the whole
  // test) on screen, it says so and the page holds its clips; when it is done they may go on.
  let busy = false;
  function sync() {
    const on = !disposed && active && !!(gen || batch);
    if (on === busy) return;
    busy = on; root.classList.toggle("lab-playing", on);
    root.dispatchEvent(new CustomEvent(on ? "figureplay" : "figurestop", { bubbles: true }));
  }

  const stop = () => { if (raf) cancelAnimationFrame(raf); raf = 0; };
  const fail = () => { disposed = true; gen = null; batch = null; root.classList.add("lab-failed"); status.textContent = t.failed(home); stop(); sync(); };
  try { view = new BayView(canvas); } catch (e) { fail(); return { destroy() { } }; }

  // on screen right now? (the observer below keeps this current; clicks re-check it directly)
  const seen = () => { const r = root.getBoundingClientRect(); return document.visibilityState === "visible" && r.bottom > 0 && r.top < innerHeight; };

  // ---------- scene and world ----------
  function buildWorld() {
    world = new GridWorld({ grid_size: S.grid_size, obstacles: S.obstacles.concat(blocks) });
    view.setScene({ size: S.grid_size, solid: (x, y, z) => world.isSolid(x, y, z) });
  }
  function setScene(res) {
    S = A.data.scenes[res]; blocks = []; buildWorld();
    bar.querySelectorAll("[data-res]").forEach(b => b.setAttribute("aria-pressed", String(+b.dataset.res === +res)));
  }
  const options = () => ({ maxSteps: S.max_steps });

  // ---------- routing ----------
  // A route the visitor has set up gets two tries: from A and, if that fails, from B. Measured on
  // 600 pairs per grid with both ends against a surface, as a click places them: 507, 509 and 513
  // solved from A alone, 575, 573 and 585 with the second try. The test routes always run once
  // from A, as in the published test.
  // try2: null, "flip" (the second try reached A) or "both" (both failed; the first one is drawn).
  let try2 = null;
  let asked = false;   // has the visitor asked for a route yet? The figure's own first route is not read out.
  const checks = {};   // the Show checkboxes, by key
  function begin() {
    batch = null; gen = null; try2 = null;
    view.setEndpoints(start, goal);
    view.setCable([start]); view.setRays([]); view.setGhost([]); view.setBaseline([]);
    acc = 0;
    // The classical route for the same pair: the guide route pulled tight along clear lines of
    // sight, with every corner rounded to the bend radius. No learning involved.
    const classic = classicalRoute(world, start, goal);
    if (!classic) { status.textContent = `${label()}. ${t.noroute}`; return; }
    view.setBaseline(classic.pulled);
    let from = start, to = goal;
    if (custom && routeAll(A.policy, world, start, goal, options()).status !== "success") {
      if (routeAll(A.policy, world, goal, start, options()).status === "success") { try2 = "flip"; from = goal; to = start; view.setCable([from]); }
      else try2 = "both";
    }
    gen = routeSteps(A.policy, world, from, to, options());
    const first = gen.next().value;
    view.setGhost(first.ghost || []);
    let r = first;
    if (calm) while (r.status === "running") { const n = gen.next(); if (n.done) break; r = n.value; }
    apply(r);
  }
  function apply(r) {
    const running = r.status === "running";
    view.setCable(r.points, running || r.status === "success" ? "red" : "fail");
    view.setRays(running ? r.rays : []);
    // a second try draws the cable from B toward A: the line says so while it runs
    if (running) status.textContent = `${label()}, ${try2 === "flip" ? t.step2(r.step) : t.step(r.step)}`;
    else finish(r);
  }
  // the lab also says how large the cells of this route's grid are; the home figure keeps it short
  const label = () => custom ? t.own : t.route(ri + 1, set.routes.length, home ? 0 : S.voxel_mm, A.data.route_sets.indexOf(set) + 1);
  function finish(r) {
    gen = null;
    const steps = r.points.length - 1;
    if (r.status === "success") {
      // lengths in millimeters: the tip moves half a cell per step, the guide route a whole cell
      const opt = custom ? world.bfs_optimal(start, goal, 1) : set.routes[ri].bfs;
      const len = num(steps * 0.5 * S.voxel_mm, lang);
      status.textContent = `${label()}. ${home ? t.okHome(len) : try2 === "flip" ? t.okFlip(len) : t.ok(len, num(opt * S.voxel_mm, lang))}`;
    } else if (try2 === "both") {
      // neither end worked: say so, and show the route that a classical planner finds
      status.textContent = `${label()}. ${t.failBoth}`;
      view.show.base = true; if (checks.base) checks.base.checked = true;
    } else {
      status.textContent = `${label()}. ${home ? t.failHome : t.fail(steps, t.why[r.status] || r.status)}`;
    }
    if (asked || custom) live.textContent = status.textContent;
  }
  function showRoute(i) {
    custom = false; ri = i;
    const r = set.routes[i];
    if (!S || S.resolution !== r.res || blocks.length) setScene(r.res);
    start = r.start.slice(); goal = r.goal.slice();
    begin();
  }
  const nextRoute = () => showRoute((ri + 1) % set.routes.length);

  // ---------- the whole test, in the browser ----------
  function runAll() {
    gen = null; custom = false;
    batch = { i: 0, ok: 0, ms: 0, fails: [] };
    view.setRays([]); view.setGhost([]); view.setBaseline([]);
    bar.querySelector(".lab-fails")?.remove();
  }
  function batchStep() {
    const b = batch, r = set.routes[b.i];
    if (!S || S.resolution !== r.res || blocks.length) setScene(r.res);
    const t0 = performance.now();
    const out = routeAll(A.policy, world, r.start, r.goal, options());
    b.ms += performance.now() - t0;
    if (out.status === "success") b.ok++; else b.fails.push(b.i);
    ri = b.i; start = r.start; goal = r.goal;
    view.setEndpoints(start, goal);
    view.setCable(out.points, out.status === "success" ? "red" : "fail");
    b.i++;
    status.textContent = t.tally(b.ok, b.i);
    if (b.i >= set.routes.length) {
      status.textContent = t.done(b.ok, set.routes.length, num(b.ms, lang)); live.textContent = status.textContent;
      if (b.fails.length) {
        const box = el("div", "lab-fails"); box.append(el("span", null, t.failures));
        b.fails.forEach(i => { const k = el("button", "chip", String(i + 1)); k.type = "button"; k.onclick = () => { showRoute(i); wake(); }; box.append(k); });
        bar.append(box);
      }
      batch = null;
    }
  }

  // ---------- loop ----------
  let dragging = null;
  function tick(now) {
    raf = 0;
    if (disposed || !active) return;
    const dt = Math.min(0.1, (now - (lastT || now)) / 1000); lastT = now;
    if (sway && (gen || batch)) { swayT += dt; view.az = az0 + 0.2 * Math.sin(swayT * 0.33); view.dirty = true; }
    if (batch) batchStep();
    else if (gen) {
      acc += dt * rate;
      let r = null;
      while (acc >= 1 && gen) { acc -= 1; const n = gen.next(); if (n.done) { gen = null; break; } r = n.value; if (r.status !== "running") break; }
      if (r) apply(r);
    }
    view.render();
    place(tagA, start); place(tagB, goal);
    if (gen || batch || dragging) raf = requestAnimationFrame(tick);
    sync();
  }
  function wake() { if (!raf && active && !disposed) { lastT = 0; raf = requestAnimationFrame(tick); } }
  function place(tag, p) {
    if (!p || !view) { tag.style.display = "none"; return; }
    const [x, y] = view.project(p);
    tag.style.display = ""; tag.style.transform = `translate(${Math.round(x + 9)}px, ${Math.round(y - 26)}px)`;
  }
  function drawNow() { if (!view) return; view.dirty = true; if (!raf) { view.render(); place(tagA, start); place(tagB, goal); } }

  // ---------- pointer: a drag turns the bay, a click places the selected item ----------
  // The canvas keeps the pointer from the press on, so a release outside it still ends the drag.
  const down = e => {
    active = seen(); if (e.button || (dragging && dragging.id !== e.pointerId)) return;
    dragging = { x: e.clientX, y: e.clientY, az: view.az, el: view.el, moved: false, id: e.pointerId };
    try { canvas.setPointerCapture(e.pointerId); } catch (_) { }
  };
  const move = e => {
    if (!dragging || e.pointerId !== dragging.id) return;
    if (e.pointerType === "mouse" && !e.buttons) { dragging = null; return; }   // the button was released outside the window
    const dx = e.clientX - dragging.x, dy = e.clientY - dragging.y;
    if (!dragging.moved && Math.hypot(dx, dy) < 5) return;
    if (!dragging.moved) { dragging.moved = true; sway = false; root.classList.add("lab-touched"); }
    view.az = dragging.az - dx * 0.008; az0 = view.az;
    if (e.pointerType !== "touch") view.el = Math.max(-0.2, Math.min(1.4, dragging.el + dy * 0.006));
    view.dirty = true; wake(); drawNow();
  };
  const up = e => {
    if (!dragging || e.pointerId !== dragging.id) return;
    const wasClick = !dragging.moved; dragging = null;
    if (wasClick && !home && A && !batch) click(e);
  };
  canvas.addEventListener("pointerdown", down); canvas.addEventListener("pointermove", move);
  canvas.addEventListener("pointerup", up);
  const endDrag = e => { if (dragging && e.pointerId === dragging.id) dragging = null; };
  canvas.addEventListener("pointercancel", endDrag); canvas.addEventListener("lostpointercapture", endDrag);
  // a lost WebGL context is not restored: show the still picture instead of an empty box
  canvas.addEventListener("webglcontextlost", () => { if (!disposed) fail(); });
  canvas.addEventListener("keydown", e => {
    const d = { ArrowLeft: [0.12, 0], ArrowRight: [-0.12, 0], ArrowUp: [0, 0.08], ArrowDown: [0, -0.08] }[e.key];
    if (!d) return;
    e.preventDefault(); sway = false; root.classList.add("lab-touched");
    view.az += d[0]; az0 = view.az; view.el = Math.max(-0.2, Math.min(1.4, view.el + d[1]));
    active = seen(); wake(); drawNow();
  });

  // A clip that starts while a route is being drawn takes over: the route is finished at once.
  // (The whole test is left to finish; it is a count, and it is over in a few seconds.)
  // draw the rest of the route that is under way in one go
  function runOut() {
    if (!gen) return;
    let r = null;
    for (;;) { const n = gen.next(); if (n.done) break; r = n.value; if (r.status !== "running") break; }
    gen = null; if (r) apply(r);
  }
  const onVideo = e => {
    if (e.target.tagName !== "VIDEO" || !gen || batch) return;
    runOut(); drawNow(); sync();
  };
  document.addEventListener("play", onVideo, true); cleanup.push(() => document.removeEventListener("play", onVideo, true));

  // A click that cannot be carried out changes nothing and says why. The route under way is
  // finished first, so the explanation is not overwritten by the next step. The read-out line is
  // emptied and filled a moment later, so that the same refusal twice in a row is read out twice.
  function refuse(msg) {
    runOut(); status.textContent = msg; live.textContent = "";
    setTimeout(() => { if (status.textContent === msg) live.textContent = msg; }, 60);
    drawNow(); sync();
  }

  // Two random ends for a route of the visitor's own, placed as a click places them: in a free cell
  // against a surface. With this button the visitor's own routes, and the two tries they get, can
  // be reached from the keyboard too.
  function randomEnds() {
    const nb = [[1, 0, 0], [-1, 0, 0], [0, 1, 0], [0, -1, 0], [0, 0, 1], [0, 0, -1]];
    const cand = world.free_cells().filter(c => nb.some(d => world.isSolid(c[0] + d[0], c[1] + d[1], c[2] + d[2])));
    for (let i = 0; i < 200 && cand.length > 1; i++) {
      const a = cand[Math.floor(Math.random() * cand.length)], b = cand[Math.floor(Math.random() * cand.length)];
      if (a === b || !classicalRoute(world, a, b)) continue;
      start = a.slice(); goal = b.slice(); custom = true; begin(); return;
    }
  }

  function click(e) {
    const hit = view.pick(e.clientX, e.clientY); if (!hit) return;
    const same = (a, b) => a[0] === b[0] && a[1] === b[1] && a[2] === b[2];
    if (tool === "block") {
      const at = blocks.findIndex(b => [0, 1, 2].every(k => hit.solid[k] >= b.min[k] && hit.solid[k] < b.min[k] + b.size[k]));
      if (at >= 0) { blocks.splice(at, 1); buildWorld(); }
      else if (hit.free) {
        // a 2x2x2 block resting against the clicked surface
        const n = S.grid_size, min = hit.free.map((v, k) => Math.max(0, Math.min(n[k] - 2, hit.free[k] < hit.solid[k] ? v - 1 : v)));
        const b = { min, size: [2, 2, 2] };
        const near = p => [0, 1, 2].every(k => p[k] >= b.min[k] - 1 && p[k] < b.min[k] + b.size[k] + 1);
        if (near(start) || near(goal)) { refuse(t.nearEnd); return; }
        blocks.push(b); buildWorld();
        // a block that leaves no way between A and B is taken out again
        if (!classicalRoute(world, start, goal)) { blocks.pop(); buildWorld(); refuse(t.noblock); return; }
      } else return;
    } else {
      if (!hit.free || world.isSolid(hit.free[0], hit.free[1], hit.free[2])) return;
      const which = (tool === "start") !== e.shiftKey ? "start" : "goal";
      const ns = which === "start" ? hit.free : start, ng = which === "start" ? goal : hit.free;
      if (same(ns, ng)) { refuse(t.sameSpot); return; }
      // a spot that no route can reach (a closed pocket) is not accepted
      if (!classicalRoute(world, ns, ng)) { refuse(t.noway); return; }
      start = ns; goal = ng;
    }
    custom = true; begin(); wake(); drawNow(); sync();
  }

  // ---------- controls ----------
  function button(text, cls, fn) { const b = el("button", cls, text); b.type = "button"; b.onclick = () => { asked = true; active = seen(); fn(b); wake(); drawNow(); sync(); }; return b; }
  function group(label, items, isOn, pick) {
    const g = el("div", "lab-seg"); g.setAttribute("role", "group"); if (label) { g.setAttribute("aria-label", label); g.append(el("span", "lab-lbl", label)); }
    for (const [text, value, data] of items) {
      const b = button(text, "chip", () => { pick(value); g.querySelectorAll("button").forEach(x => x.setAttribute("aria-pressed", String(x === b))); });
      b.setAttribute("aria-pressed", String(isOn(value))); if (data) b.dataset[data[0]] = data[1]; g.append(b);
    }
    return g;
  }
  // a switch for one of the drawn lines, with a sample of that line beside its name
  function toggle(text, key) {
    const l = el("label", "lab-check"), c = el("input"); c.type = "checkbox"; c.checked = view.show[key];
    c.onchange = () => { view.show[key] = c.checked; wake(); drawNow(); }; checks[key] = c;
    l.append(c, el("i", "lab-sw lab-sw-" + key), document.createTextNode(text)); return l;
  }
  // a group of controls with one line under it that says what they do
  function withHelp(cls, help, ...items) { const b = el("div", cls); b.append(...items, el("p", "lab-help", help)); return b; }
  function buildBar() {
    bar.textContent = "";
    const row1 = el("div", "lab-row");
    row1.append(button(t.next, home ? "btn" : "btn primary", () => nextRoute()));
    if (home) { const a = el("a", "lab-link", t.lab); a.href = "#/projects/cable-routing"; row1.append(a); bar.append(row1); return; }
    const all = button(t.runall(set.routes.length), "btn", () => runAll());
    const showFail = button(t.showfail, "btn", () => {
      const fails = set.routes.map((r, i) => r.status !== "success" ? i : -1).filter(i => i >= 0);
      if (fails.length) showRoute(custom ? fails[0] : (fails.find(i => i > ri) ?? fails[0]));
    });
    row1.append(button(t.replay, "btn", () => { if (start) begin(); }), button(t.randomAB, "btn", () => randomEnds()), all, showFail);
    const shown = el("div", "lab-seg"); shown.setAttribute("role", "group"); shown.setAttribute("aria-label", t.show);
    shown.append(el("span", "lab-lbl", t.show), toggle(t.rays, "rays"), toggle(t.ghost, "ghost"), toggle(t.base, "base"));
    const row2 = el("div", "lab-opts lab-cols");
    row2.append(
      withHelp("lab-set", t.clickHelp, group(t.click, [[t.moveB, "goal"], [t.moveA, "start"], [t.block, "block"]], v => v === tool, v => { tool = v; })),
      withHelp("lab-set", t.showHelp, shown));
    // The 90 test routes are 30 at each of three grid resolutions, and there is a second set of 90.
    const more = el("details", "lab-more"), row3 = el("div", "lab-opts lab-cols");
    more.append(el("summary", null, t.more), row3);
    row3.append(
      withHelp("lab-set", t.cellHelp, group(t.cell, Object.keys(A.data.scenes).map(k => [`${A.data.scenes[k].voxel_mm} mm`, +k, ["res", k]]), v => S && v === S.resolution, v => showRoute(Math.max(0, set.routes.findIndex(r => r.res === v))))),
      withHelp("lab-set", t.setHelp, group(t.set, A.data.route_sets.map((s, i) => [t.setName(i + 1), i]), v => A.data.route_sets[v] === set, v => { set = A.data.route_sets[v]; all.textContent = t.runall(set.routes.length); bar.querySelector(".lab-fails")?.remove(); showRoute(0); })));
    bar.append(row1, row2, more);
  }

  // ---------- lifecycle ----------
  // The observer only says that something changed; where the figure is gets measured at that moment,
  // so a notification that arrives late can never switch off a figure that is on screen.
  const io = new IntersectionObserver(() => { active = seen(); if (active) wake(); else stop(); sync(); }, { threshold: [0, 0.15] });
  io.observe(root); cleanup.push(() => io.disconnect());
  const vis = () => { active = seen(); if (active) wake(); else stop(); sync(); };
  document.addEventListener("visibilitychange", vis); cleanup.push(() => document.removeEventListener("visibilitychange", vis));
  const retheme = () => { if (view) { view.readTheme(); wake(); drawNow(); } };
  const mo = new MutationObserver(retheme); mo.observe(document.documentElement, { attributes: true, attributeFilter: ["data-theme"] }); cleanup.push(() => mo.disconnect());
  const mq = matchMedia("(prefers-color-scheme: dark)"); mq.addEventListener?.("change", retheme); cleanup.push(() => mq.removeEventListener?.("change", retheme));
  const ro = new ResizeObserver(drawNow); ro.observe(stage); cleanup.push(() => ro.disconnect());

  loadAssets().then(a => {
    if (disposed) return;
    A = a; set = A.data.route_sets[0];
    // the home figure always starts with the same route, the one its poster shows
    showRoute(home ? Math.min(first, set.routes.length - 1) : 0);
    buildBar();
    root.classList.add("lab-ready");
    active = seen(); drawNow(); wake(); sync();
  }).catch(e => { console.error(e); if (!disposed) fail(); });

  return { destroy() { disposed = true; stop(); root.classList.remove("lab-playing"); cleanup.forEach(f => f()); try { view.destroy(); } catch (_) { } } };
}
