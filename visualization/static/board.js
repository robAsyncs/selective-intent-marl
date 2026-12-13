// Shared three.js kitchen board for the CACL viewers (live and offline replay).
// Needs window.THREE (three.js r170, inlined ahead of this file by visualization/visualize.py).
//
// Page API: buildPanel(div, layoutInfo, title) -> panel, drawFrame(panel, frame),
// setStepInterval(ms), setupViewToggle(), setupLegend(), paintRange(input), pretty* helpers.
// A frame is what step_and_capture in visualize.py records.

const T = window.THREE;
const $ = id => document.getElementById(id);
let MOVE_MS = 110;
let VIEW = (() => { try { return localStorage.getItem("cacl-view") || "iso"; } catch (e) { return "iso"; } })();
const PANELS = new Set();

// Display names: data keeps snake_case ids; the UI shows words.
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const prettyLayout = s => cap(s.replace(/_/g, " "));
// Gate names and one-line descriptions for an audience.
function gateInfo(s) {
  if (s === "never") return ["Never talk", "Chefs never share their plans"];
  if (s === "always") return ["Always talk", "Both chefs announce their plan every step"];
  if (s === "heuristic") return ["Heuristic", "Talks when a clash with the teammate looks likely"];
  if (s === "learned (live c)") return ["Learned", "Talks only when it is worth the cost"];
  const m = /^learned c=(.+)$/.exec(s || "");
  if (m) return [`Learned, cost ${m[1]}`, `Trained to talk only when it is worth a message cost of ${m[1]}`];
  return [cap(s), ""];
}
const prettyGate = s => gateInfo(s)[0];
// Tasks: [short label for bubbles, sentence for the chef lines]
const TASK_WORDS = {
  get_onion: ["Getting onion", "Fetching an onion"], put_onion: ["Onion to pot", "Putting an onion in the pot"],
  get_dish: ["Getting plate", "Fetching a plate"], get_soup: ["Picking up soup", "Picking up soup from the pot"],
  pickup_soup: ["Picking up soup", "Picking up soup from the pot"], start_cook: ["Starting pot", "Starting the pot"],
  deliver: ["Serving", "Serving the soup"], handoff: ["Handing off", "Leaving an item on the counter for the teammate"],
  drop: ["Setting down", "Setting an item down"], idle: ["Waiting", "Waiting"],
};
const taskKind = t => (t || "").split("@")[0];
const taskShort = t => (TASK_WORDS[taskKind(t)] || [cap(taskKind(t).replace(/_/g, " "))])[0];
const taskLong = t => (TASK_WORDS[taskKind(t)] || [, cap(taskKind(t).replace(/_/g, " "))])[1];
const prettyTask = taskLong;
const fmtNum = v => Number.isInteger(+v) ? String(v) : (+v).toFixed(1);

// Chefs glide between cells over most of one step; very fast playback snaps instead.
function setStepInterval(ms) { MOVE_MS = ms < 60 ? 0 : Math.min(ms * 0.85, 350); }

// Range inputs paint their filled part through --p.
function paintRange(r) { const span = (+r.max - +r.min) || 1; r.style.setProperty("--p", `${((+r.value - +r.min) / span) * 100}%`); }

// ---------------------------------------------------------------------------------------
// palette & shared resources
// ---------------------------------------------------------------------------------------
const COL = {
  a: "#1fa9a2", b: "#f0853a", bad: "#ff3b30", good: "#34c759",
  base: "#23262d", floor: "#b7babd", floor2: "#aeb1b4", top: "#efe3cb", cab: "#d27a3c", handle: "#7a3f18",
  stove: "#2a2c31", pot: "#3c4047", potIn: "#1b1c1f", soup: "#f4cf6a", crate: "#c88443", slat: "#9a5a26",
  onion: "#f2b53a", leaf: "#5c9b3d", plate: "#f6f6f3", serve: "#a9d9a9", hatch: "#5d6166",
  jacket: "#ffffff", skin: "#f6cfa8", pants: "#3a3f4a", eye: "#2a2a2a", track: "#3a3f48",
};
const TOP = 0.96;           // counter-top height
const geoCache = new Map(), matCache = new Map(), texCache = new Map();
const geo = (key, make) => geoCache.get(key) || (geoCache.set(key, make()), geoCache.get(key));
function mat(color, opts = {}) {
  const key = color + JSON.stringify(opts);
  if (!matCache.has(key)) {
    const basic = opts.basic; delete opts.basic;
    matCache.set(key, basic ? new T.MeshBasicMaterial({color, ...opts})
                            : new T.MeshStandardMaterial({color, roughness: .82, metalness: 0, ...opts}));
  }
  return matCache.get(key);
}
const G = {
  box: (w, h, d) => geo(`b${w},${h},${d}`, () => new T.BoxGeometry(w, h, d)),
  cyl: (rt, rb, h, n = 24) => geo(`c${rt},${rb},${h},${n}`, () => new T.CylinderGeometry(rt, rb, h, n)),
  sph: (r, n = 16) => geo(`s${r},${n}`, () => new T.SphereGeometry(r, n, Math.max(8, n * .75 | 0))),
  cone: (r, h) => geo(`k${r},${h}`, () => new T.ConeGeometry(r, h, 12)),
  disc: r => geo(`d${r}`, () => new T.CircleGeometry(r, 20).rotateX(-Math.PI / 2)),
  ring: (a, b) => geo(`r${a},${b}`, () => new T.RingGeometry(a, b, 40).rotateX(-Math.PI / 2)),
};
function mesh(g, m, parent, x = 0, y = 0, z = 0) {
  const o = new T.Mesh(g, m); o.position.set(x, y, z); if (parent) parent.add(o); return o;
}

function canvasTex(key, w, h, draw) {
  if (texCache.has(key)) return texCache.get(key);
  const c = document.createElement("canvas"); c.width = w; c.height = h;
  draw(c.getContext("2d"), w, h);
  const t = new T.CanvasTexture(c); t.colorSpace = T.SRGBColorSpace; t.anisotropy = 4;
  texCache.set(key, t); return t;
}
function stripeTex() {
  return canvasTex("stripe", 128, 128, (g, w, h) => {
    g.fillStyle = COL.floor; g.fillRect(0, 0, w, h);
    g.strokeStyle = "rgba(240,190,60,.32)"; g.lineWidth = 12;
    for (let i = -h; i < w + h; i += 40) { g.beginPath(); g.moveTo(i, h); g.lineTo(i + h, 0); g.stroke(); }
  });
}
function roundRect(g, x, y, w, h, r) {
  g.beginPath(); g.moveTo(x + r, y); g.arcTo(x + w, y, x + w, y + h, r); g.arcTo(x + w, y + h, x, y + h, r);
  g.arcTo(x, y + h, x, y, r); g.arcTo(x, y, x + w, y, r); g.closePath();
}
const FONT = `-apple-system, BlinkMacSystemFont, "SF Pro Text", "Helvetica Neue", sans-serif`;

// A speech bubble (white, team-coloured outline) or a round badge, as a camera-facing sprite.
function bubbleSprite(text, color) {
  const key = `bub|${text}|${color}`;
  let tex = texCache.get(key), w;
  if (!tex) {
    const meas = document.createElement("canvas").getContext("2d");
    meas.font = `600 44px ${FONT}`;
    w = Math.ceil(meas.measureText(text).width) + 64;
    tex = canvasTex(key, w, 112, (g, W) => {
      g.fillStyle = "#fff"; g.strokeStyle = color; g.lineWidth = 6;
      roundRect(g, 3, 3, W - 6, 80, 26); g.fill(); g.stroke();
      g.beginPath(); g.moveTo(W / 2 - 14, 80); g.lineTo(W / 2, 104); g.lineTo(W / 2 + 14, 80); g.closePath();
      g.fill(); g.beginPath(); g.moveTo(W / 2 - 14, 83); g.lineTo(W / 2, 104); g.lineTo(W / 2 + 14, 83); g.stroke();
      g.fillStyle = "#1d1d1f"; g.font = `600 44px ${FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
      g.fillText(text, W / 2, 44);
    });
  }
  const img = tex.image, s = new T.Sprite(new T.SpriteMaterial({map: tex, depthTest: false, transparent: true}));
  const H = 0.44; s.scale.set(H * img.width / img.height, H, 1); s.center.set(.5, 0); s.renderOrder = 10;
  return s;
}
function badgeSprite(sym, color, size = .34) {
  const tex = canvasTex(`badge|${sym}|${color}`, 96, 96, (g) => {
    g.fillStyle = color; g.strokeStyle = "#fff"; g.lineWidth = 7;
    g.beginPath(); g.arc(48, 48, 40, 0, Math.PI * 2); g.fill(); g.stroke();
    g.fillStyle = "#fff"; g.font = `800 54px ${FONT}`; g.textAlign = "center"; g.textBaseline = "middle";
    g.fillText(sym, 48, 52);
  });
  const s = new T.Sprite(new T.SpriteMaterial({map: tex, depthTest: false, transparent: true}));
  s.scale.set(size, size, 1); s.renderOrder = 11; return s;
}

// ---------------------------------------------------------------------------------------
// models
// ---------------------------------------------------------------------------------------
function onionModel(s = 1) {
  const g = new T.Group();
  const b = mesh(G.sph(.11), mat(COL.onion), g, 0, .1, 0); b.scale.set(1, .92, 1);
  const l = mesh(G.cone(.035, .09), mat(COL.leaf), g, 0, .22, 0); l.rotation.z = .25;
  g.scale.setScalar(s); return g;
}
function plateModel(soup = false) {
  const g = new T.Group();
  mesh(G.cyl(.19, .14, .04), mat(COL.plate), g, 0, .02, 0);
  if (soup) {
    mesh(G.cyl(.13, .13, .03), mat(COL.soup), g, 0, .05, 0);
    mesh(G.sph(.035, 8), mat("#e9a640"), g, .04, .07, .02);
  }
  return g;
}
function itemModel(name) {
  if (name === "onion") return onionModel();
  if (name === "dish") return plateModel(false);
  if (name === "soup") return plateModel(true);
  return null;
}

function counter(g, ch, x, z) {
  // cabinets are a hair narrower than the cell, so neighbouring units read as separate
  mesh(G.box(.96, .86, .96), mat(COL.cab), g, x, .43, z);
  const topCol = ch === "P" ? COL.stove : ch === "S" ? COL.serve : COL.top;
  mesh(G.box(1, .1, 1), mat(topCol), g, x, TOP - .05, z);
  for (const [dx, dz, w, d] of [[0, .485, .32, .03], [0, -.485, .32, .03], [.485, 0, .03, .32], [-.485, 0, .03, .32]])
    mesh(G.box(w, .045, d), mat(COL.handle), g, x + dx, .72, z + dz);
  if (ch === "O") {
    mesh(G.box(.74, .16, .74), mat(COL.crate), g, x, TOP + .08, z);
    for (const dz of [-.2, 0, .2]) mesh(G.box(.76, .03, .04), mat(COL.slat), g, x, TOP + .13, z + dz);
    [[-.17, -.16], [.15, -.17], [-.02, .02], [-.18, .17], [.17, .16], [.02, -.02]].forEach(([dx, dz], i) => {
      const o = onionModel(i === 2 ? 1.1 : 1); o.position.set(x + dx, TOP + .15 + (i === 2 ? .05 : 0), z + dz); g.add(o);
    });
  } else if (ch === "D") {
    for (let i = 0; i < 5; i++) { const p = plateModel(); p.position.set(x, TOP + i * .045, z); g.add(p); }
  } else if (ch === "P") {
    mesh(G.cyl(.36, .36, .012, 32), mat("#17181b"), g, x, TOP + .006, z);
    mesh(G.cyl(.3, .27, .34, 28), mat(COL.pot, {roughness: .5, metalness: .25}), g, x, TOP + .18, z);
    mesh(G.cyl(.31, .31, .03, 28), mat("#2b2e33", {roughness: .5, metalness: .25}), g, x, TOP + .35, z);
    mesh(G.cyl(.26, .26, .01, 28), mat(COL.potIn), g, x, TOP + .366, z);
    mesh(G.box(.12, .04, .06), mat("#2b2e33"), g, x + .36, TOP + .3, z);
    mesh(G.box(.12, .04, .06), mat("#2b2e33"), g, x - .36, TOP + .3, z);
  } else if (ch === "S") {
    mesh(G.cyl(.3, .3, .03, 32), mat(COL.hatch, {roughness: .4, metalness: .3}), g, x, TOP + .015, z);
  }
}

function chefModel(a) {
  const g = new T.Group(), body = new T.Group(); g.add(body);
  const apron = mat(a ? COL.b : COL.a);
  for (const s of [-1, 1]) mesh(G.cyl(.065, .06, .2, 12), mat(COL.pants), body, s * .085, .1, 0);
  mesh(G.cyl(.2, .24, .36, 24), apron, body, 0, .38, 0);              // team-coloured body
  mesh(G.cyl(.16, .2, .06, 24), mat(COL.jacket), body, 0, .565, 0);   // white collar
  mesh(G.box(.14, .2, .05), mat(COL.jacket), body, 0, .4, .2);        // white apron front
  mesh(G.sph(.17, 20), mat(COL.skin), body, 0, .72, 0);
  for (const s of [-1, 1]) mesh(G.sph(.022, 8), mat(COL.eye), body, s * .065, .74, .155);
  mesh(G.cyl(.15, .15, .1, 20), mat(COL.jacket), body, 0, .87, 0);
  mesh(G.sph(.17, 18), mat(COL.jacket), body, 0, 1.0, 0).scale.set(1.05, .78, 1.05);
  for (const [dx, dz] of [[-.11, 0], [.11, 0], [0, .1], [0, -.1]]) mesh(G.sph(.1, 12), mat(COL.jacket), body, dx, .97, dz);
  const hands = new T.Group(); body.add(hands);
  for (const s of [-1, 1]) mesh(G.sph(.06, 10), mat(COL.skin), hands, s * .18, .44, .12);
  const holder = new T.Group(); holder.position.set(0, .5, .17); holder.scale.setScalar(.8); body.add(holder);
  body.scale.setScalar(.88);   // keeps the whole chef, held item included, within ~0.36 of the cell centre
  g.traverse(o => { if (o.isMesh) o.castShadow = true; });
  return {g, body, holder, held: "", from: null, to: null, t0: 0, dur: 0, rot: 0, rotFrom: 0, rotTo: 0};
}

// ---------------------------------------------------------------------------------------
// panels
// ---------------------------------------------------------------------------------------
function webglOK() {
  try { const c = document.createElement("canvas"); return !!(c.getContext("webgl2") || c.getContext("webgl")); } catch (e) { return false; }
}

// Builds the static kitchen for one layout ({terrain, pots, narrow}) and returns a panel handle.
function buildPanel(div, L, title) {
  if (div._panel) div._panel.dispose();
  div.innerHTML = "";
  const H = L.terrain.length, W = L.terrain[0].length;
  const stage = document.createElement("div"); stage.className = "stage";
  stage.setAttribute("role", "img"); stage.setAttribute("aria-label", `${title}: kitchen`);
  div.appendChild(stage);
  const stats = document.createElement("div"); stats.className = "stats"; div.appendChild(stats);
  const tasks = document.createElement("div"); tasks.className = "tasks"; div.appendChild(tasks);
  const P = {stage, stats, tasks, L, W, H, frames: [], lastT: null, dispose() {}};
  div._panel = P;
  if (!T || !webglOK()) {
    stage.innerHTML = `<div class="fallback">This view needs WebGL, which this browser has turned off.</div>`;
    P.noGL = true; return P;
  }

  const renderer = new T.WebGLRenderer({antialias: true});
  renderer.setPixelRatio(Math.min(window.devicePixelRatio || 1, 2));
  renderer.setClearColor(0x141821, 1);
  renderer.shadowMap.enabled = true; renderer.shadowMap.type = T.PCFSoftShadowMap;
  stage.appendChild(renderer.domElement);

  const scene = new T.Scene();
  const cx = (W - 1) / 2, cz = (H - 1) / 2;
  scene.add(new T.HemisphereLight(0xffffff, 0x445066, 1.45));
  const sun = new T.DirectionalLight(0xffffff, 1.9);
  sun.position.set(cx - 3, 9, cz + 5); sun.target.position.set(cx, 0, cz);
  sun.castShadow = true; sun.shadow.mapSize.set(1024, 1024); sun.shadow.bias = -0.0015; sun.shadow.radius = 3;
  const sc = sun.shadow.camera, ext = Math.max(W, H) * .9 + 1;
  sc.left = -ext; sc.right = ext; sc.top = ext; sc.bottom = -ext; sc.near = .5; sc.far = 30;
  scene.add(sun, sun.target);

  // static kitchen
  const board = new T.Group(); scene.add(board);
  const narrow = new Set((L.narrow || []).map(([x, y]) => `${x},${y}`));
  mesh(G.box(W + .5, .32, H + .5), mat(COL.base), board, cx, -.21, cz);
  const stripes = new T.MeshStandardMaterial({map: stripeTex(), roughness: .9});
  L.terrain.forEach((row, y) => [...row].forEach((ch, x) => {
    if (ch === " " || /\d/.test(ch)) {
      const m = narrow.has(`${x},${y}`) ? stripes : mat((x + y) % 2 ? COL.floor : COL.floor2);
      mesh(G.box(1, .1, 1), m, board, x, -.05, y);
    } else counter(board, ch, x, y);
  }));
  board.traverse(o => { if (o.isMesh) { o.castShadow = true; o.receiveShadow = true; } });

  const dyn = new T.Group(); scene.add(dyn);
  const chefs = [chefModel(0), chefModel(1)];
  chefs.forEach(c => { c.g.visible = false; scene.add(c.g); });
  const fx = [new T.Group(), new T.Group()];   // per-chef overlays (bubble, blocked badge) that follow the chef
  fx.forEach((f, i) => chefs[i].g.add(f));

  const camera = new T.OrthographicCamera(-1, 1, 1, -1, .1, 200);
  Object.assign(P, {renderer, scene, camera, dyn, chefs, fx, dirty: true});

  P.fit = () => {
    const w = stage.clientWidth || 400, h = stage.clientHeight || 380, aspect = w / h;
    renderer.setSize(w, h, false);
    const c = new T.Vector3(cx, .4, cz);
    if (VIEW === "top") { camera.up.set(0, 0, -1); camera.position.set(cx, 40, cz); }
    else { camera.up.set(0, 1, 0); camera.position.copy(c).add(new T.Vector3(1, 1.75, 1.12).normalize().multiplyScalar(40)); }
    camera.lookAt(c); camera.updateMatrixWorld();
    const inv = camera.matrixWorldInverse, v = new T.Vector3();
    let x0 = Infinity, x1 = -Infinity, y0 = Infinity, y1 = -Infinity;
    for (const X of [-.75, W - .25]) for (const Y of [-.37, 1.35]) for (const Z of [-.75, H - .25]) {
      v.set(X, Y, Z).applyMatrix4(inv);
      x0 = Math.min(x0, v.x); x1 = Math.max(x1, v.x); y0 = Math.min(y0, v.y); y1 = Math.max(y1, v.y);
    }
    let hw = (x1 - x0) / 2 * 1.03, hh = (y1 - y0) / 2 * 1.03;
    if (hw / hh > aspect) hh = hw / aspect; else hw = hh * aspect;
    const mx = (x0 + x1) / 2, my = (y0 + y1) / 2;
    Object.assign(camera, {left: mx - hw, right: mx + hw, top: my + hh, bottom: my - hh});
    camera.updateProjectionMatrix(); P.dirty = true; kick();
  };
  const ro = new ResizeObserver(() => P.fit()); ro.observe(stage);
  P.dispose = () => {
    ro.disconnect(); PANELS.delete(P);
    clearDyn(P);
    renderer.dispose(); renderer.forceContextLoss(); renderer.domElement.remove();
  };
  PANELS.add(P);
  P.fit();
  return P;
}

// Per-frame objects own only their sprite materials; geometry and meshes come from the caches.
function clearDyn(P) {
  for (const grp of [P.dyn, ...P.fx]) {
    for (const o of [...grp.children]) {
      o.traverse(n => { if (n.isSprite) n.material.dispose(); if (n.userData.ownGeo) n.geometry.dispose(); });
      grp.remove(o);
    }
  }
}

function setView(mode) {
  VIEW = mode; try { localStorage.setItem("cacl-view", mode); } catch (e) {}
  document.querySelectorAll("[data-view]").forEach(b => b.classList.toggle("on", b.dataset.view === mode));
  PANELS.forEach(P => P.fit());
}
function setupViewToggle() {
  document.querySelectorAll("[data-view]").forEach(b => b.onclick = () => setView(b.dataset.view));
  setView(VIEW);
}

// --- the announced intention: dotted route to the destination, with a pin on it ---------
function drawIntent(P, a, ip, fresh) {
  const color = a ? COL.b : COL.a, op = fresh ? 1 : .7;
  // route markers ignore depth so they stay visible behind counters in the 3D view
  const dotM = mat(color, {basic: true, transparent: true, opacity: op, depthTest: false});
  const off = a ? .08 : -.08, g = new T.Group(); P.dyn.add(g);
  const pts = ip.path;
  for (let i = 0; i + 1 < pts.length; i++) {
    const [x0, z0] = pts[i], [x1, z1] = pts[i + 1];
    for (const s of [.34, .67, 1]) {
      if (s === 1 && i + 2 === pts.length) continue;   // the pin marks the last cell
      mesh(G.disc(.095), dotM, g, x0 + (x1 - x0) * s + off, .012, z0 + (z1 - z0) * s + off);
    }
  }
  const [tx, tz] = pts[pts.length - 1];
  mesh(G.ring(.25, .36), dotM, g, tx, .014, tz);
  mesh(G.disc(.25), mat(color, {basic: true, transparent: true, opacity: .25, depthTest: false}), g, tx, .013, tz);
  g.children.forEach(m => m.renderOrder = 5);
  // pin: a thin post with a ball, standing on the destination
  const pinM = mat(color, {emissive: color, emissiveIntensity: fresh ? .35 : .15});
  mesh(G.cyl(.022, .022, 1.1, 8), mat("#e8e8ec"), g, tx + off, .55, tz + off);   // tall enough to show over counters
  mesh(G.sph(.11, 16), pinM, g, tx + off, 1.15, tz + off);
}

// Stat columns: [frame key, label, which direction is better (+1 higher, -1 lower, 0 neutral)]
const STATS = [["r", "Reward", 1], ["m", "Messages sent", 0], ["b", "Blocked moves", -1], ["d", "Duplicate work", -1]];
const STAT_TIPS = {r: "Points for soups served", m: "Messages the chefs sent each other",
                   b: "Steps a chef tried to move but its teammate was in the way",
                   d: "Steps both chefs were chasing the same job"};

// Draws one recorded frame into a panel. `ref` (optional) is the baseline's frame at the same
// step: the panel then shows its difference from the baseline under each number.
function drawFrame(P, f, ref) {
  if (!f) {
    P.stats.innerHTML = ""; P.tasks.innerHTML = ""; P.lastT = null;
    if (!P.noGL) { clearDyn(P); P.chefs.forEach(c => c.g.visible = false); P.dirty = true; kick(); }
    return;
  }
  const animate = P.lastT !== null && f.t === P.lastT + 1 && MOVE_MS > 0;
  P.lastT = f.t;
  P.stats.innerHTML = STATS.map(([k, label, better]) => {
    let delta = "";
    if (ref) {
      const d = f[k] - ref[k], cls = !d || !better ? "same" : d * better > 0 ? "up" : "down";
      delta = `<em class="${cls}">${d > 0 ? "+" : d < 0 ? "−" : "±"}${fmtNum(Math.abs(d))} vs baseline</em>`;
    } else delta = `<em class="same">&nbsp;</em>`;
    return `<div class="stat" title="${STAT_TIPS[k]}"><span>${label}</span><b>${fmtNum(f[k])}</b>${delta}</div>`;
  }).join("");
  const ip = f.ip || [null, null];
  P.tasks.innerHTML = [0, 1].map(a => {
    const c = a ? COL.b : COL.a;
    const chip = f.spk[a] ? `<span class="chip" style="background:${c}">Telling teammate</span>`
               : ip[a] ? `<span class="chip soft">Plan shared</span>` : "";
    return `<div title="${f.task[a]}"><i class="dot" style="background:${c}"></i><span class="who">Chef ${a ? "B" : "A"}</span>` +
           `<span class="what">${taskLong(f.task[a])}</span>${chip}</div>`;
  }).join("");
  if (P.noGL) return;

  clearDyn(P);
  const now = performance.now();
  // cells a chef tried to enter but was blocked from
  f.blk.forEach(c => {
    if (!Array.isArray(c)) return;
    mesh(G.box(.92, .02, .92), mat(COL.bad, {basic: true, transparent: true, opacity: .45}), P.dyn, c[0], .012, c[1]);
  });
  // announced intentions (drawn under the chefs)
  ip.forEach((x, a) => { if (x && x.path && x.path.length) drawIntent(P, a, x, f.spk[a]); });
  // items left on counters
  f.o.forEach(([x, y, n]) => { const m = itemModel(n); if (m) { m.position.set(x, TOP, y); P.dyn.add(m); } });
  // pots: onions, soup, cooking ring, ready badge
  P.L.pots.forEach(([x, z], j) => {
    const [n, status, remain] = f.pots[j];
    if (status === "cooking" || status === "ready") {
      mesh(G.cyl(.255, .255, .02, 28), mat(COL.soup), P.dyn, x, TOP + .38, z);  // above the pot interior (TOP + .371)
    } else {
      [[-.1, -.05], [.1, -.05], [0, .1]].slice(0, n).forEach(([dx, dz]) => {
        const o = onionModel(.9); o.position.set(x + dx, TOP + .24, z + dz); P.dyn.add(o);
      });
    }
    if (status === "cooking") {
      const frac = Math.max(.02, Math.min(1, 1 - remain / 20));
      mesh(G.ring(.38, .46), mat(COL.track, {basic: true}), P.dyn, x, TOP + .008, z);
      const arc = new T.RingGeometry(.38, .46, 40, 1, Math.PI / 2 - Math.PI * 2 * frac, Math.PI * 2 * frac).rotateX(-Math.PI / 2);
      const m = mesh(arc, mat("#ff9f0a", {basic: true}), P.dyn, x, TOP + .01, z); m.userData.ownGeo = true;
    }
    if (status === "ready") { const s = badgeSprite("✓", COL.good); s.position.set(x, TOP + .75, z); P.dyn.add(s); }
  });
  // chefs
  f.p.forEach(([x, y, ox, oy, held], a) => {
    const ch = P.chefs[a];
    const target = new T.Vector3(x, 0, y), rot = Math.atan2(ox, oy);
    if (!ch.g.visible || !animate) {
      ch.g.visible = true; ch.g.position.copy(target); ch.from = ch.to = target; ch.dur = 0;
      ch.rot = ch.rotFrom = ch.rotTo = rot; ch.g.rotation.y = rot;
    } else {
      ch.from = ch.g.position.clone(); ch.to = target; ch.t0 = now; ch.dur = MOVE_MS;
      let d = rot - ch.rot; d = Math.atan2(Math.sin(d), Math.cos(d));
      ch.rotFrom = ch.rot; ch.rotTo = ch.rot + d;
    }
    if (ch.held !== held) {
      ch.holder.clear(); ch.held = held;
      const m = itemModel(held); if (m) ch.holder.add(m);
    }
    // overlays ride on the chef group; undo its yaw so they stay upright
    if (f.spk[a]) {
      const s = bubbleSprite(`💬 ${taskShort(ip[a] ? ip[a].task : f.task[a])}`, a ? COL.b : COL.a);
      s.position.set(0, 1.1, 0); P.fx[a].add(s);
    }
    if (Array.isArray(f.blk[a])) { const s = badgeSprite("!", COL.bad, .3); s.position.set(.2, 1.08, 0); P.fx[a].add(s); }
  });
  P.dirty = true; kick();
}

// one shared animation loop; it stops itself when nothing moves
let rafOn = false;
function kick() { if (!rafOn) { rafOn = true; requestAnimationFrame(tick); } }
function tick(now) {
  let busy = false;
  for (const P of PANELS) {
    for (const ch of P.chefs) {
      if (!ch.dur || !ch.g.visible) continue;
      const k = Math.min(1, (now - ch.t0) / ch.dur);
      ch.g.position.lerpVectors(ch.from, ch.to, k);
      ch.rot = ch.rotFrom + (ch.rotTo - ch.rotFrom) * Math.min(1, k * 2);
      ch.g.rotation.y = ch.rot;
      const moving = ch.from.distanceToSquared(ch.to) > 1e-6;
      ch.body.position.y = moving ? Math.abs(Math.sin(k * Math.PI * 2)) * .05 : 0;
      if (k >= 1) ch.dur = 0; else busy = true;
      P.dirty = true;
    }
    if (P.dirty) { P.renderer.render(P.scene, P.camera); P.dirty = false; }
  }
  if (busy) requestAnimationFrame(tick); else rafOn = false;
}

// Panel header: gate description line.
function describeGate(noteEl, name, extra = "") {
  const d = gateInfo(name)[1];
  noteEl.textContent = d + (extra ? ` · ${extra}` : "");
}

// ---------------------------------------------------------------------------------------
// legend
// ---------------------------------------------------------------------------------------
function setupLegend() {
  const dlg = $("legendDlg"), div = $("legend");
  if (!dlg) return;
  const sw = (bg, inner = "", extra = "") => `<i style="background:${bg};${extra}">${inner}</i>`;
  const rows = [
    [sw(COL.a), "Chef A (teal apron)"],
    [sw(COL.b), "Chef B (orange apron)"],
    [sw("#fff", `<span style="color:${COL.a}">💬</span>`, `border:2px solid ${COL.a}`), "Speech bubble: the chef messaged its task this step"],
    [sw("#141821", `<span style="color:${COL.a};letter-spacing:1px">•••</span>`), "Dotted route: the path the chef announced, shown while it is still following it"],
    [sw("#141821", `<span style="width:12px;height:12px;border-radius:50%;background:${COL.b};display:block"></span>`), "Pin and ring: where the chef said it is going"],
    [sw(COL.bad, "!"), "Red badge and tile: a move blocked by the teammate"],
    [sw("#ff9f0a", "◔"), "Orange ring around a pot: cooking progress"],
    [sw(COL.good, "✓"), "Green badge: soup is ready"],
    [sw(COL.crate), "Onion crate"],
    [sw(COL.plate, "", "border:1px solid #d2d2d7"), "Stack of plates"],
    [sw(COL.stove), "Stove with a pot"],
    [sw(COL.serve), "Serving counter"],
    [sw(COL.top, "", "border:1px solid #d2d2d7"), "Counter: items can be left here"],
    [sw(`repeating-linear-gradient(45deg, ${COL.floor} 0 5px, #e6be5a 5px 9px)`), "Striped floor: a corridor one chef wide"],
  ];
  div.innerHTML = rows.map(([i, t]) => `<div>${i}<span>${t}</span></div>`).join("");
  $("legendBtn").onclick = () => dlg.showModal();
  $("legendClose").onclick = () => dlg.close();
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });
}
