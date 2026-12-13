"""Watch two send policies play the same Overcooked episode side by side.

    .venv/bin/python experiments/viewer.py                 # opens http://127.0.0.1:8000
    .venv/bin/python experiments/viewer.py --port 8010 --no-browser

The server runs full episodes with the same controller and seeds as the
experiments, records every tick, and the page plays them back. Both panels
use the same seed, so any difference between them comes from the messages.

The learned gate is fitted at the page's message cost. The first time a
layout needs it, the server collects that layout's paired training replays
(the same data as ``experiments.py learned``) and caches them under
``.viewer-cache/``. After that, each new cost is a quick refit.

Standard library only. Built for one browser tab at a time.
"""

from __future__ import annotations

import argparse
import json
import pickle
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import parse_qs, urlparse

from overcooked_ai_py.mdp.overcooked_mdp import OvercookedGridworld

from experiments import random_policy
import learned
from learned import collect_send_probes, fit_send_policy
from pilot import HORIZON, LAYOUTS, Controller, Tick, always_send, conflict_rule, run_episode, silent

POLICIES = ("silent", "always", "heuristic", "learned", "random")
CACHE_DIR = Path(__file__).parent.parent / ".viewer-cache"
# Each delivered soup is worth 20 team reward.
SOUP_REWARD = 20


class Viewer:
    """Controllers, learned-gate data and fitted gates, shared across requests."""

    def __init__(self, cache_dir: Path = CACHE_DIR):
        self.cache_dir = cache_dir
        self.controllers = {
            layout: Controller(OvercookedGridworld.from_layout_name(layout)) for layout in LAYOUTS
        }
        self.lock = threading.Lock()
        self.probes: dict[str, dict] = {}
        self.fitted: dict[tuple[str, float], object] = {}

    def learned_ready(self, layout: str) -> bool:
        return layout in self.probes or self._probe_file(layout).exists()

    def _probe_file(self, layout: str) -> Path:
        # The name records how the replays were collected, so a cache built
        # with other training seeds or probe counts is never loaded.
        seeds = learned.TRAINING_SEEDS
        return self.cache_dir / (
            f"probes-{layout}-seeds{seeds.start}-{seeds.stop}"
            f"-probes{learned.PROBES_PER_EPISODE}.pickle"
        )

    def learned_policy(self, layout: str, cost: float):
        # One lock: two requests must not collect the same layout's probes twice.
        with self.lock:
            if (layout, cost) in self.fitted:
                return self.fitted[layout, cost]
            if layout not in self.probes:
                path = self._probe_file(layout)
                if path.exists():
                    self.probes[layout] = pickle.loads(path.read_bytes())
                else:
                    print(f"Collecting learned-gate training data for {layout} (one time)…", flush=True)
                    self.probes[layout] = collect_send_probes(self.controllers[layout])
                    self.cache_dir.mkdir(exist_ok=True)
                    path.write_bytes(pickle.dumps(self.probes[layout]))
            policy = fit_send_policy(self.probes[layout], cost)
            self.fitted[layout, cost] = policy
            return policy

    def policy(self, layout: str, name: str, seed: int, cost: float, rate: float):
        if name == "silent":
            return silent
        if name == "always":
            return always_send
        if name == "heuristic":
            return conflict_rule
        if name == "learned":
            return self.learned_policy(layout, cost)
        if name == "random":
            return random_policy(rate, seed, 0)
        raise ValueError(f"unknown policy {name!r}")

    def episode(self, layout: str, name: str, seed: int, cost: float, rate: float) -> list[dict]:
        controller = self.controllers[layout]
        frames = []
        totals = {"r": 0, "m": 0, "b": 0, "d": 0}

        def observe(tick: Tick):
            totals["r"] += tick.reward
            totals["m"] += tick.message is not None
            totals["b"] += sum(cell is not None for cell in tick.blocked)
            totals["d"] += tick.duplicate
            frames.append(capture(controller, tick, totals))

        run_episode(controller, seed, self.policy(layout, name, seed, cost, rate), observe_tick=observe)
        return frames

    def layout_info(self, layout: str) -> dict:
        mdp = self.controllers[layout].mdp
        floor = set(mdp.get_valid_player_positions())
        narrow = [
            [x, y]
            for x, y in sorted(floor)
            if ((x - 1, y) not in floor and (x + 1, y) not in floor)
            or ((x, y - 1) not in floor and (x, y + 1) not in floor)
        ]
        return {
            "terrain": ["".join(row) for row in mdp.terrain_mtx],
            "pots": [list(p) for p in mdp.get_pot_locations()],
            "narrow": narrow,
        }


def capture(controller: Controller, tick: Tick, totals: dict) -> dict:
    """One tick as drawn by the page: the state before the actions, plus the decisions.

    Totals are cumulative and include this tick's transition.
    """
    state = tick.state
    pots = set(controller.mdp.get_pot_locations())
    players = []
    for player in state.players:
        held = player.get_object().name if player.has_object() else ""
        players.append([*player.position, *player.orientation, held])
    pot_states = []
    for pos in controller.mdp.get_pot_locations():
        if not state.has_object(pos):
            pot_states.append([0, "idle", 0, 0])
            continue
        soup = state.get_object(pos)
        status = "ready" if soup.is_ready else "cooking" if soup.is_cooking else "idle"
        # The recipe, and so the cook time, is fixed only once cooking starts.
        cooking = status == "cooking"
        pot_states.append([
            len(soup.ingredients),
            status,
            soup.cook_time_remaining if cooking else 0,
            soup.cook_time if cooking else 0,
        ])
    message = tick.message
    return {
        "t": state.timestep,
        "p": players,
        "o": [[*pos, obj.name] for pos, obj in state.objects.items() if pos not in pots],
        "pots": pot_states,
        "task": [intent.task if intent else "" for intent in tick.intents],
        "tgt": [list(intent.target) if intent and intent.target else None for intent in tick.intents],
        "snd": tick.sender,
        "msg": None if message is None else
               {"task": message.task, "tgt": list(message.target) if message.target else None},
        "blk": [list(cell) if cell else None for cell in tick.blocked],
        "dup": int(tick.duplicate),
        "r": totals["r"], "m": totals["m"], "b": totals["b"], "d": totals["d"],
    }


def make_handler(viewer: Viewer):
    page = PAGE.replace("__META__", json.dumps({
        "layouts": {layout: viewer.layout_info(layout) for layout in LAYOUTS},
        "policies": POLICIES,
        "horizon": HORIZON,
        "soupReward": SOUP_REWARD,
    })).encode()

    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *args):  # keep the terminal quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str):
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Content-Length", str(len(body)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data):
            self._send(code, json.dumps(data, separators=(",", ":")).encode(), "application/json")

        def do_GET(self):
            url = urlparse(self.path)
            query = {k: v[0] for k, v in parse_qs(url.query).items()}
            try:
                if url.path in ("/", "/index.html"):
                    self._send(200, page, "text/html; charset=utf-8")
                elif url.path == "/api/learned-ready":
                    self._json(200, {"ready": viewer.learned_ready(query["layout"])})
                elif url.path == "/api/episode":
                    layout = query["layout"]
                    if layout not in LAYOUTS:
                        raise ValueError(f"unknown layout {layout!r}")
                    seed = int(query["seed"])
                    cost = min(max(float(query["cost"]), 0.0), 10.0)
                    rate = min(max(float(query["rate"]), 0.0), 1.0)
                    sides = {
                        side: viewer.episode(layout, query[side], seed, cost, rate)
                        for side in ("left", "right")
                    }
                    self._json(200, sides)
                else:
                    self._send(404, b"not found", "text/plain")
            except (KeyError, ValueError) as error:
                self._json(400, {"error": str(error)})

    return Handler


def serve(viewer: Viewer, host: str, port: int) -> ThreadingHTTPServer:
    """Bind to ``port`` or the next free one, up to ten above it."""
    handler = make_handler(viewer)
    error = None
    for candidate in range(port, port + 11):
        try:
            httpd = ThreadingHTTPServer((host, candidate), handler)
            httpd.daemon_threads = True
            return httpd
        except OSError as exc:
            error = exc
    raise error


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8000)
    parser.add_argument("--no-browser", action="store_true")
    args = parser.parse_args()

    httpd = serve(Viewer(), args.host, args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    print(f"Viewer running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


PAGE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Intent Viewer</title>
<style>
  :root {
    color-scheme: dark;
    --bg:#04080F; --surface:#0c1320; --text:#e8ebf0; --muted:#94a0b2; --border:#1f2a3b;
    --a:#6a9cf0; --b:#f0a050; --bad:#ef6b6b; --good:#4cc47c; --accent:#a08cf2; --warn:#e2b23c;
    --floor:#434955; --floor2:#3b414c; --wood:#8a6644; --woodEdge:#5a3f26; --crate:#7d5530;
    --steel:#3c4045; --potBody:#7d848c; --potEdge:#2c3034; --potMouth:#1d2023;
    --plate:#ecece6; --plateEdge:#8a9196; --soup:#d9752f; --onion:#e8b84a; --onionEdge:#9b6f14; --leaf:#4f9a3a;
    --skin:#f1c9a0; --jacket:#ffffff; --chefEdge:#2a2a2a; --serve:#2a6a44; --stripe:#e0a020; --steam:#c3c7cc; --gold:#e2b23c;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 system-ui,-apple-system,sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:24px 16px 60px; }
  h1 { font-size:1.4rem; margin:0 0 2px; }
  .sub { color:var(--muted); margin:0 0 14px; font-size:.9rem; }
  .controls { display:flex; flex-direction:column; gap:10px; background:var(--surface);
    border:1px solid var(--border); border-radius:12px; padding:12px 14px; position:sticky; top:8px; z-index:2; }
  .row { display:flex; flex-wrap:wrap; gap:10px 16px; align-items:center; }
  label { font-size:.85rem; color:var(--muted); display:flex; gap:6px; align-items:center; }
  select, button, input[type=number] { font:inherit; color:var(--text); background:var(--bg); border:1px solid var(--border);
    border-radius:8px; padding:4px 10px; }
  input[type=number] { width:76px; }
  button { cursor:pointer; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); min-width:84px; }
  input[type=range] { accent-color:var(--accent); }
  .tune input[type=range] { width:150px; }
  .tune output { font-variant-numeric:tabular-nums; min-width:2.6em; color:var(--text); }
  .tune.off { opacity:.45; }
  #scrub { flex:1 1 240px; }
  #tickLabel { font-variant-numeric:tabular-nums; min-width:120px; font-size:.9rem; }
  #status { font-size:.85rem; color:var(--warn); min-height:1.3em; }
  #status.err { color:var(--bad); }
  #status:empty { display:none; }
  .panels { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:16px; }
  @media (max-width:760px) { .panels { grid-template-columns:1fr; } }
  .panel { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px; }
  .panel-head { display:flex; align-items:center; gap:10px; margin:0 0 10px; flex-wrap:wrap; }
  .panel-head select { font-weight:600; }
  .panel svg { width:100%; height:auto; display:block; overflow:visible; border-radius:6px; }
  .stats { display:grid; grid-template-columns:repeat(3,1fr); gap:6px; margin-top:10px; }
  .stat { background:var(--bg); border-radius:8px; padding:6px 8px; }
  .stat b { display:block; font-size:1.1rem; font-variant-numeric:tabular-nums; }
  .stat span { font-size:.72rem; color:var(--muted); }
  .stat.reward b { color:var(--good); }
  .stat .final { font-size:.7rem; color:var(--muted); font-weight:400; margin-left:4px; }
  .tasks { font-size:.82rem; margin-top:8px; font-family:ui-monospace,Menlo,monospace; }
  .tasks div { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .event { font-size:.8rem; min-height:1.3em; margin-top:4px; color:var(--muted); }
  .event .dup { color:var(--warn); } .event .blk { color:var(--bad); }
  .help { margin-top:18px; font-size:.85rem; color:var(--muted); }
  .help summary { cursor:pointer; color:var(--text); }
  .legend { display:grid; grid-template-columns:repeat(auto-fill,minmax(190px,1fr)); gap:10px 16px; margin-top:10px; }
  .legend div { display:flex; align-items:center; gap:8px; font-size:.82rem; }
  .legend svg { width:36px; height:36px; flex:none; overflow:visible; }
  svg text { font-family:system-ui,sans-serif; }
  .chef { will-change: transform; }
  :focus-visible { outline:2px solid var(--accent); outline-offset:2px; }
</style>
</head>
<body>
<main>
  <h1>Selective intention communication</h1>
  <p class="sub">Two policies on the same seed. Each tick one chef (the sender) picks a task and its gate decides whether to announce it; the other chef can give way.</p>
  <div class="controls">
    <div class="row">
      <label>Layout <select id="layout"></select></label>
      <label>Seed <input type="number" id="seed" min="0" value="2000"></label>
      <span class="tune" id="costBox" title="Charged per message in the adjusted reward. The learned gate is refit at this cost.">
        <label>Message cost <input type="range" id="cost" min="0" max="1" step="0.05" value="0.25"> <output id="costVal">0.25</output></label>
      </span>
      <span class="tune" id="rateBox" title="Send probability per tick for the random policy.">
        <label>Random send rate <input type="range" id="rate" min="0" max="1" step="0.01" value="0.1"> <output id="rateVal">0.10</output></label>
      </span>
    </div>
    <div class="row">
      <button class="primary" id="play">▶ Play</button>
      <button id="back" title="Previous tick (←)">◀</button>
      <button id="fwd" title="Next tick (→)">▶︎|</button>
      <label>Speed <select id="speed"><option>2</option><option>4</option><option selected>8</option><option>16</option><option>40</option></select> ticks/s</label>
      <input type="range" id="scrub" min="0" max="0" value="0" aria-label="Tick">
      <span id="tickLabel"></span>
    </div>
    <div id="status" role="status"></div>
  </div>
  <div class="panels">
    <div class="panel"><div class="panel-head"><label>Policy <select id="left" aria-label="Left panel policy"></select></label></div><div id="pL"></div></div>
    <div class="panel"><div class="panel-head"><label>Policy <select id="right" aria-label="Right panel policy"></select></label></div><div id="pR"></div></div>
  </div>
  <details class="help">
    <summary>What am I looking at?</summary>
    <p><b>Silent</b> never sends. <b>Always</b> sends every tick. <b>Heuristic</b> sends only when the teammate could want the same exclusive target and the sender can get there at least as fast. <b>Learned</b> is the Q-learned gate fitted at the current message cost. <b>Random</b> sends each tick with the chosen probability.</p>
    <p><b>Adjusted reward</b> is team reward minus message cost × messages. A <b>blocked move</b> is a step canceled by a collision. A <b>duplicate commitment</b> is a tick where both chefs chose the same exclusive target. Keys: space plays or pauses, ← and → step.</p>
    <div class="legend" id="legend"></div>
  </details>
</main>
<script>
const META = __META__;
const C = 64, NS = "http://www.w3.org/2000/svg";
const $ = id => document.getElementById(id);
const css = v => `var(--${v})`;
let MOVE_MS = 110, PANEL_SEQ = 0;

const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const prettyLayout = s => s.split("_").map(cap).join(" ");
const prettyTask = t => t ? cap(t.replace(/_/g, " ")) : "Stepping aside or waiting";
function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const at = (g, x, y, s = 1) => el("g", {transform: `translate(${x},${y}) scale(${s})`}, g);

// ---------- icons ----------
function onionIcon(g, x, y, s = 1) {
  const o = at(g, x, y, s);
  el("path", {d: "M0,-9 C2,-6 8,-4 8,2 C8,7 4,9 0,9 C-4,9 -8,7 -8,2 C-8,-4 -2,-6 0,-9 Z", fill: css("onion"), stroke: css("onionEdge"), "stroke-width": 1.2}, o);
  el("path", {d: "M-3,-4 C-5,0 -5,5 -2,8 M3,-4 C5,0 5,5 2,8", stroke: css("onionEdge"), "stroke-width": .8, fill: "none", opacity: .7}, o);
  el("path", {d: "M0,-9 C-1,-12 -3,-13 -4,-15 M0,-9 C1,-12 3,-13 3,-16", stroke: css("leaf"), "stroke-width": 1.8, fill: "none", "stroke-linecap": "round"}, o);
  return o;
}
function plateIcon(g, x, y, s = 1, soup = false) {
  const o = at(g, x, y, s);
  el("ellipse", {cx: 0, cy: 2, rx: 12, ry: 8, fill: css("plate"), stroke: css("plateEdge"), "stroke-width": 1.2}, o);
  el("ellipse", {cx: 0, cy: 2, rx: 7.5, ry: 4.8, fill: soup ? css("soup") : "none", stroke: css("plateEdge"), "stroke-width": .8}, o);
  if (soup) el("path", {d: "M-3,-3 c-2,-3 2,-5 0,-8 M3,-3 c-2,-3 2,-5 0,-8", stroke: css("steam"), "stroke-width": 1.4, fill: "none", "stroke-linecap": "round"}, o);
  return o;
}
function bellIcon(g, x, y, s = 1) {
  const o = at(g, x, y, s);
  el("path", {d: "M-9,4 C-9,-6 9,-6 9,4 Z", fill: css("gold"), stroke: "#8a6a12", "stroke-width": 1}, o);
  el("rect", {x: -11, y: 4, width: 22, height: 3, rx: 1.5, fill: "#8a6a12"}, o);
  el("circle", {cx: 0, cy: -6, r: 2, fill: "#8a6a12"}, o);
  return o;
}
function flameIcon(g, x, y, s = 1) {
  const o = at(g, x, y, s);
  el("path", {d: "M0,-9 C5,-3 7,1 4,6 C3,8 -3,8 -4,6 C-7,1 -4,-3 0,-9 Z", fill: "#f28c28"}, o);
  el("path", {d: "M0,-3 C3,0 3,3 1,5 C0,6 -2,6 -2,4 C-3,2 -1,0 0,-3 Z", fill: "#ffd23f"}, o);
  return o;
}
function itemIcon(g, name, x, y, s = 1) {
  if (name === "onion") return onionIcon(g, x, y, s);
  if (name === "dish") return plateIcon(g, x, y, s);
  if (name === "soup") return plateIcon(g, x, y, s, true);
}
function taskIcon(g, task, x, y, s = 1) {
  if (task === "fetch_onion" || task === "add_onion" || task === "finish_filling") return onionIcon(g, x, y, s);
  if (task === "fetch_dish") return plateIcon(g, x, y, s);
  if (task === "plate_soup") return plateIcon(g, x, y, s, true);
  if (task === "deliver_soup") return bellIcon(g, x, y, s);
  if (task === "start_soup") return flameIcon(g, x, y, s);
  el("text", {x, y: y + 5, "text-anchor": "middle", "font-size": 14 * s, "font-weight": 700, fill: css("muted")}, g, "…");
}

// ---------- kitchen ----------
function drawCell(g, ch, x, y, narrow, pid) {
  const X = x * C, Y = y * C, cx = X + C / 2, cy = Y + C / 2;
  const cell = el("g", {}, g);
  el("title", {}, cell, narrow ? "narrow corridor" : ({X: "counter", P: "stove with pot", O: "onion crate", D: "stack of plates", S: "serving window"}[ch] || "floor"));
  if (ch === " " || /\d/.test(ch)) {
    el("rect", {x: X, y: Y, width: C, height: C, fill: css((x + y) % 2 ? "floor" : "floor2")}, cell);
    if (narrow && pid) el("rect", {x: X, y: Y, width: C, height: C, fill: `url(#${pid})`, opacity: .22}, cell);
    return;
  }
  if (ch === "S") {
    el("rect", {x: X, y: Y, width: C, height: C, fill: css("serve")}, cell);
    el("rect", {x: X + 6, y: Y + 6, width: C - 12, height: C - 12, rx: 6, fill: "none", stroke: "#ffffff55", "stroke-width": 2}, cell);
    bellIcon(cell, cx, cy - 6, 1.2);
    el("text", {x: cx, y: Y + C - 10, "text-anchor": "middle", "font-size": 10, "font-weight": 700, fill: "#fff", "letter-spacing": 1}, cell, "SERVE");
    return;
  }
  if (ch === "P") {
    el("rect", {x: X, y: Y, width: C, height: C, fill: css("steel")}, cell);
    el("circle", {cx, cy: cy + 4, r: 22, fill: "none", stroke: "#00000055", "stroke-width": 3}, cell);
    el("path", {d: `M${cx - 17},${cy - 4} L${cx - 15},${cy + 13} Q${cx},${cy + 19} ${cx + 15},${cy + 13} L${cx + 17},${cy - 4} Z`, fill: css("potBody"), stroke: css("potEdge"), "stroke-width": 1.2}, cell);
    el("ellipse", {cx, cy: cy - 4, rx: 17, ry: 6, fill: css("potMouth"), stroke: css("potEdge"), "stroke-width": 1.2}, cell);
    return;
  }
  el("rect", {x: X, y: Y, width: C, height: C, fill: css("wood")}, cell);
  el("rect", {x: X + 1.5, y: Y + 1.5, width: C - 3, height: C - 3, fill: "none", stroke: css("woodEdge"), "stroke-width": 2, opacity: .6}, cell);
  if (ch === "O") {
    el("rect", {x: X + 8, y: Y + 22, width: C - 16, height: 32, rx: 3, fill: css("crate"), stroke: "#5c3a18", "stroke-width": 1.2}, cell);
    onionIcon(cell, cx - 12, Y + 20, .85); onionIcon(cell, cx + 12, Y + 20, .85); onionIcon(cell, cx, Y + 16, .95);
  } else if (ch === "D") {
    [12, 6, 0].forEach(dy => plateIcon(cell, cx, cy + dy, 1.25));
  }
}
function hazardPattern(svg, pid) {
  const p = el("pattern", {id: pid, width: 12, height: 12, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, el("defs", {}, svg));
  el("rect", {width: 6, height: 12, fill: css("stripe")}, p);
}

// ---------- chefs ----------
function makeChef(parent, a) {
  const g = el("g", {class: "chef"}, parent);
  const team = css(a ? "b" : "a");
  el("ellipse", {cx: 0, cy: 23, rx: 16, ry: 4, fill: "#000", opacity: .18}, g);
  el("path", {d: "M-15,22 C-15,6 -10,2 0,2 C10,2 15,6 15,22 Z", fill: css("jacket"), stroke: css("chefEdge"), "stroke-width": 1}, g);
  el("path", {d: "M-10,22 L-10,9 C-6,7 6,7 10,9 L10,22 Z", fill: team}, g);
  el("rect", {x: -5.5, y: 12, width: 11, height: 8, rx: 2, fill: "#fff"}, g);
  el("text", {x: 0, y: 18.6, "text-anchor": "middle", "font-size": 7.5, "font-weight": 800, fill: team}, g, a ? "B" : "A");
  el("circle", {cx: 0, cy: -5, r: 9.5, fill: css("skin"), stroke: css("chefEdge"), "stroke-width": 1}, g);
  el("rect", {x: -8, y: -17, width: 16, height: 6, rx: 1.5, fill: css("jacket"), stroke: css("chefEdge"), "stroke-width": 1}, g);
  el("path", {d: "M-9,-15 C-14,-17 -12,-27 -6,-25 C-5,-31 5,-31 6,-25 C12,-27 14,-17 9,-15 Z", fill: css("jacket"), stroke: css("chefEdge"), "stroke-width": 1}, g);
  return {g, a, team, face: el("g", {}, g), hands: el("g", {}, g), extra: el("g", {}, g)};
}
function drawChefParts(ch, ox, oy, held, message, blocked) {
  ch.face.innerHTML = ""; ch.hands.innerHTML = ""; ch.extra.innerHTML = "";
  if (oy !== -1) {
    for (const s of [-1, 1]) el("circle", {cx: s * 3.3 + ox * 2.4, cy: -5 + oy * 1.5, r: 1.4, fill: "#2a2a2a"}, ch.face);
    el("path", {d: `M${-2.5 + ox * 2.4},${-1 + oy} q2.5,2 5,0`, stroke: "#2a2a2a", "stroke-width": 1, fill: "none", "stroke-linecap": "round"}, ch.face);
  }
  const hx = ox * 13, hy = 10 + oy * 6, px = -oy * 5, py = ox * 5;
  for (const s of [-1, 1]) el("circle", {cx: hx + s * px, cy: hy + s * py, r: 3.2, fill: css("skin"), stroke: css("chefEdge"), "stroke-width": .8}, ch.hands);
  if (held) itemIcon(ch.hands, held, hx, hy - 1, .8);
  if (blocked) {
    const b = at(ch.extra, 15, -20, 1);
    el("polygon", {points: "0,-10 3,-4 10,-5 5,0 9,6 2,4 0,10 -2,4 -9,6 -5,0 -10,-5 -3,-4", fill: css("bad"), stroke: "#fff", "stroke-width": 1}, b);
    el("text", {x: 0, y: 4, "text-anchor": "middle", "font-size": 10, "font-weight": 900, fill: "#fff"}, b, "!");
  }
  if (message) {
    const b = el("g", {}, ch.extra);
    el("path", {d: "M-15,-56 h30 a8,8 0 0 1 8,8 v10 a8,8 0 0 1 -8,8 h-11 l-4,6 l-4,-6 h-11 a8,8 0 0 1 -8,-8 v-10 a8,8 0 0 1 8,-8 Z", fill: css("surface"), stroke: ch.team, "stroke-width": 2}, b);
    taskIcon(b, message.task, 0, -43, .8);
  }
}
function placeChef(ch, x, y, animate) {
  ch.g.style.transition = animate && MOVE_MS ? `transform ${MOVE_MS}ms linear` : "none";
  ch.g.style.transform = `translate(${x * C + C / 2}px, ${y * C + C / 2 + 2}px)`;
}

// ---------- panels ----------
function buildPanel(div, L) {
  const H = L.terrain.length, W = L.terrain[0].length, pid = `hz${++PANEL_SEQ}`;
  const narrow = new Set(L.narrow.map(([x, y]) => `${x},${y}`));
  div.innerHTML = "";
  const svg = el("svg", {viewBox: `0 0 ${W * C} ${H * C}`, role: "img", "aria-label": "Kitchen"}, div);
  hazardPattern(svg, pid);
  const terrain = el("g", {}, svg);
  L.terrain.forEach((row, y) => [...row].forEach((ch, x) => drawCell(terrain, ch, x, y, narrow.has(`${x},${y}`), pid)));
  const dyn = el("g", {}, svg), chefLayer = el("g", {}, svg), over = el("g", {}, svg);
  const chefs = [makeChef(chefLayer, 0), makeChef(chefLayer, 1)];
  const stats = document.createElement("div"); stats.className = "stats"; div.appendChild(stats);
  const tasks = document.createElement("div"); tasks.className = "tasks"; div.appendChild(tasks);
  const event = document.createElement("div"); event.className = "event"; div.appendChild(event);
  return {svg, dyn, over, chefs, stats, tasks, event, L, lastT: null};
}
const center = ([x, y]) => [x * C + C / 2, y * C + C / 2];
function targetMark(g, tile, a, strong) {
  const [x, y] = tile, inset = a ? 8 : 4;
  el("rect", {x: x * C + inset, y: y * C + inset, width: C - 2 * inset, height: C - 2 * inset, rx: 8, fill: "none",
              stroke: css(a ? "b" : "a"), "stroke-width": strong ? 4 : 2.5, "stroke-dasharray": strong ? "" : "6 5"}, g);
}
function drawFrame(P, f, final, cost) {
  const g = P.dyn, over = P.over; g.innerHTML = ""; over.innerHTML = "";
  if (!f) { P.chefs.forEach(c => c.g.style.display = "none"); P.stats.innerHTML = ""; P.tasks.innerHTML = ""; P.event.innerHTML = ""; P.lastT = null; return; }
  const animate = P.lastT !== null && f.t === P.lastT + 1;
  P.lastT = f.t;
  f.blk.forEach(c => { if (c) el("rect", {x: c[0] * C + 2, y: c[1] * C + 2, width: C - 4, height: C - 4, rx: 6, fill: css("bad"), "fill-opacity": .35, stroke: css("bad"), "stroke-width": 3}, g); });
  f.o.forEach(([x, y, n]) => itemIcon(g, n, x * C + C / 2, y * C + C / 2, 1.1));
  P.L.pots.forEach(([x, y], j) => {
    const [n, status, remain, cookTime] = f.pots[j], cx = x * C + C / 2, cy = y * C + C / 2;
    if (status === "cooking" || status === "ready") el("ellipse", {cx, cy: cy - 4, rx: 15, ry: 4.6, fill: css("soup")}, g);
    else [[-8, -4], [0, -6], [8, -4]].slice(0, n).forEach(([dx, dy]) => onionIcon(g, cx + dx, cy + dy, .55));
    if (status === "cooking") {
      flameIcon(g, cx, cy + 22, .7);
      const r = 27, frac = Math.max(0, Math.min(1, 1 - remain / (cookTime || 20))), len = 2 * Math.PI * r;
      el("circle", {cx, cy, r, fill: "none", stroke: "#00000033", "stroke-width": 4}, g);
      el("circle", {cx, cy, r, fill: "none", stroke: css("soup"), "stroke-width": 4, "stroke-linecap": "round", "stroke-dasharray": `${len * frac} ${len}`, transform: `rotate(-90 ${cx} ${cy})`}, g);
    }
    if (status === "ready") {
      el("circle", {cx: cx + 21, cy: cy - 21, r: 8, fill: css("good"), stroke: "#fff", "stroke-width": 1.5}, g);
      el("path", {d: `M${cx + 17},${cy - 21} l3,3 l5,-6`, stroke: "#fff", "stroke-width": 2, fill: "none", "stroke-linecap": "round"}, g);
    }
  });
  // Each chef's private target (dashed); the announced target is solid, with a line from the sender.
  f.tgt.forEach((tile, a) => { if (tile) targetMark(over, tile, a, f.msg && a === f.snd); });
  if (f.msg && f.msg.tgt) {
    const [x1, y1] = center(f.p[f.snd]), [x2, y2] = center(f.msg.tgt);
    el("line", {x1, y1, x2, y2, stroke: css(f.snd ? "b" : "a"), "stroke-width": 3, "stroke-dasharray": "2 7", "stroke-linecap": "round", opacity: .9}, over);
  }
  f.p.forEach(([x, y, ox, oy, held], a) => {
    const ch = P.chefs[a];
    ch.g.style.display = "";
    placeChef(ch, x, y, animate);
    drawChefParts(ch, ox, oy, held, a === f.snd ? f.msg : null, f.blk[a]);
  });
  const adj = (r, m) => (r - cost * m).toFixed(cost ? 2 : 0).replace(/\.00$/, "");
  const s = (v, l, fin, cls = "") => `<div class="stat ${cls}"><b>${v}<span class="final">/ ${fin} final</span></b><span>${l}</span></div>`;
  P.stats.innerHTML =
    s(f.r, "Team reward", final.r, "reward") + s(adj(f.r, f.m), "Adjusted reward", adj(final.r, final.m), "reward") +
    s(f.r / META.soupReward, "Orders", final.r / META.soupReward) + s(f.m, "Messages", final.m) +
    s(f.b, "Blocked moves", final.b) + s(f.d, "Duplicate commitments", final.d);
  P.tasks.innerHTML = [0, 1].map(a => `<div style="color:${css(a ? "b" : "a")}">Chef ${a ? "B" : "A"}${a === f.snd ? " (sender)" : ""}: ${prettyTask(f.task[a])}${a === f.snd && f.msg ? "  💬 sent" : ""}</div>`).join("");
  const ev = [];
  if (f.dup) ev.push(`<span class="dup">Duplicate commitment: both chefs chose the same target</span>`);
  if (f.blk.some(Boolean)) ev.push(`<span class="blk">Move blocked by a collision</span>`);
  P.event.innerHTML = ev.join(" · ");
}

// ---------- page state ----------
let episode = null, view = 0, playing = false, timer = null, request = 0, panels = null, builtLayout = null;
const fill = (sel, opts, val, fmt = String) => { sel.innerHTML = opts.map(o => `<option value="${o}">${fmt(o)}</option>`).join(""); sel.value = val; };
// Starting settings can come from the URL, e.g. ?layout=cramped_room&left=heuristic&tick=120
const URLQ = new URLSearchParams(location.search);
const pick = (key, options, fallback) => options.includes(URLQ.get(key)) ? URLQ.get(key) : fallback;
fill($("layout"), Object.keys(META.layouts), pick("layout", Object.keys(META.layouts), "coordination_ring"), prettyLayout);
fill($("left"), META.policies, pick("left", META.policies, "silent"), cap);
fill($("right"), META.policies, pick("right", META.policies, "learned"), cap);
for (const key of ["seed", "cost", "rate"]) if (URLQ.get(key) !== null && !isNaN(+URLQ.get(key))) $(key).value = URLQ.get(key);
view = Math.max(0, (+URLQ.get("tick") || 1) - 1);

function status(text, err = false) { $("status").textContent = text; $("status").classList.toggle("err", err); }
function uses(name) { return $("left").value === name || $("right").value === name; }
function updateTuneBoxes() {
  $("rateBox").classList.toggle("off", !uses("random"));
  $("costVal").textContent = (+$("cost").value).toFixed(2);
  $("rateVal").textContent = (+$("rate").value).toFixed(2);
}
function setPlaying(p) {
  playing = p && !!episode; $("play").textContent = playing ? "❚❚ Pause" : "▶ Play";
  clearInterval(timer);
  if (playing) {
    if (view >= META.horizon - 1) show(0);
    const ms = 1000 / +$("speed").value;
    MOVE_MS = ms < 60 ? 0 : Math.min(ms * 0.85, 350);
    timer = setInterval(() => { if (view >= META.horizon - 1) setPlaying(false); else show(view + 1); }, ms);
  }
}
function show(i) {
  if (!episode) return;
  view = Math.max(0, Math.min(i, META.horizon - 1));
  const cost = +$("cost").value;
  ["left", "right"].forEach((side, k) => {
    const frames = episode[side];
    drawFrame(panels[k], frames[view], frames[frames.length - 1], cost);
  });
  $("scrub").max = META.horizon - 1; $("scrub").value = view;
  $("tickLabel").textContent = `Tick ${view + 1} / ${META.horizon}`;
}
async function load({keepTick}) {
  const id = ++request, layout = $("layout").value;
  updateTuneBoxes();
  const params = new URLSearchParams({layout, seed: +$("seed").value || 0, left: $("left").value, right: $("right").value,
                                      cost: $("cost").value, rate: $("rate").value});
  if (uses("learned")) {
    const r = await fetch(`/api/learned-ready?layout=${layout}`).then(r => r.json()).catch(() => ({ready: true}));
    if (!r.ready && id === request) status("Collecting training data for the learned gate on this layout. This happens once and takes about half a minute…");
    else if (id === request) status("Loading…");
  } else status("Loading…");
  let data;
  try {
    const res = await fetch(`/api/episode?${params}`);
    data = await res.json();
    if (!res.ok) throw new Error(data.error || res.statusText);
  } catch (e) {
    if (id === request) status(`Could not load the episode: ${e.message}. Is viewer.py still running?`, true);
    return;
  }
  if (id !== request) return;  // a newer request superseded this one
  status("");
  if (builtLayout !== layout) {
    panels = [buildPanel($("pL"), META.layouts[layout]), buildPanel($("pR"), META.layouts[layout])];
    builtLayout = layout;
  }
  episode = data;
  panels.forEach(p => p.lastT = null);  // don't glide across a new episode
  show(keepTick ? view : 0);
}

let debounce;
const soon = fn => { clearTimeout(debounce); debounce = setTimeout(fn, 200); };
$("layout").onchange = () => { setPlaying(false); load({keepTick: false}); };
$("seed").onchange = () => { setPlaying(false); load({keepTick: false}); };
$("left").onchange = $("right").onchange = () => load({keepTick: true});
$("cost").oninput = () => { updateTuneBoxes(); if (episode) show(view); if (uses("learned")) soon(() => load({keepTick: true})); };
$("rate").oninput = () => { updateTuneBoxes(); if (uses("random")) soon(() => load({keepTick: true})); };
$("play").onclick = () => setPlaying(!playing);
$("back").onclick = () => { setPlaying(false); show(view - 1); };
$("fwd").onclick = () => { setPlaying(false); show(view + 1); };
$("speed").onchange = () => { if (playing) setPlaying(true); };
$("scrub").oninput = e => { panels && panels.forEach(p => p.lastT = null); show(+e.target.value); };
document.addEventListener("keydown", e => {
  if (["SELECT", "INPUT"].includes(e.target.tagName) && e.target.type !== "range") return;
  if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowLeft") { e.preventDefault(); $("back").click(); }
  if (e.code === "ArrowRight") { e.preventDefault(); $("fwd").click(); }
});

// ---------- legend ----------
(function buildLegend(div) {
  const entry = (label, vb, draw) => {
    const d = document.createElement("div");
    draw(el("svg", {viewBox: vb, "aria-hidden": "true"}, d));
    d.appendChild(document.createTextNode(label));
    div.appendChild(d);
  };
  const chef = (a, held, msg, blk) => g => { const c = makeChef(g, a); c.g.setAttribute("transform", "translate(32,36)"); drawChefParts(c, 0, 1, held, msg, blk); };
  entry("Chef A (blue)", "0 0 64 64", chef(0, "", null, null));
  entry("Chef B (orange)", "0 0 64 64", chef(1, "", null, null));
  entry("Speech bubble: announced task", "0 -30 64 94", chef(1, "", {task: "fetch_dish"}, null));
  entry("Blocked by a collision", "0 0 64 64", chef(0, "", null, [0, 0]));
  entry("Dashed outline: private target", "0 0 64 64", g => targetMark(g, [0, 0], 0, false));
  entry("Solid outline: announced target", "0 0 64 64", g => targetMark(g, [0, 0], 1, true));
  entry("Red tile: where a blocked move was headed", "0 0 64 64", g => el("rect", {x: 2, y: 2, width: 60, height: 60, rx: 6, fill: css("bad"), "fill-opacity": .35, stroke: css("bad"), "stroke-width": 3}, g));
  entry("Onion crate", "0 0 64 64", g => drawCell(g, "O", 0, 0, false, null));
  entry("Stack of plates", "0 0 64 64", g => drawCell(g, "D", 0, 0, false, null));
  entry("Pot: ring fills while cooking", "0 0 64 64", g => {
    drawCell(g, "P", 0, 0, false, null); el("ellipse", {cx: 32, cy: 28, rx: 15, ry: 4.6, fill: css("soup")}, g); flameIcon(g, 32, 54, .7);
  });
  entry("Serving window", "0 0 64 64", g => drawCell(g, "S", 0, 0, false, null));
  entry("Narrow corridor", "0 0 64 64", g => { hazardPattern(g, "hzlegend"); drawCell(g, " ", 0, 0, true, "hzlegend"); });
})($("legend"));

updateTuneBoxes();
load({keepTick: true});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
