"""Live viewer: Python runs the simulation and streams each step to the browser as it happens.

    ../.venv/bin/python -m cacl.live                 # opens http://127.0.0.1:8000
    ../.venv/bin/python -m cacl.live --port 8010 --layout cramped_room --no-browser

Architecture (standard library only):
    browser --POST /control {cmd: play|pause|step|speed|cost|config}--> Python
    browser <--GET /stream  (server-sent events: reset / frame / status / done)-- Python sim thread

One background thread owns two Teams (left gate vs right gate, same seed) and steps them
together. The page keeps every frame it receives, so you can scrub back through what has
already played. Built for one browser tab at a time.

The "learned (live c)" gate uses the counterfactual gate trained at c=0 and speaks when
Q(speak) - Q(silent) > c, with c set by the page's slider. Because the training target
for speaking is (benefit - c), this approximates a gate trained at that c.
"""
from __future__ import annotations

import argparse
import json
import threading
import time
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

from .gates import SILENT, SPEAK, AlwaysGate, Gate, HeuristicGate, LearnedGate, NeverGate
from .kitchen import LAYOUTS, Kitchen
from .team import Team
from .train_gate import gate_path
from .visualize import (DRAW_JS, KEY_STRIP, LEGEND, LEGEND_BUTTON, STYLE, VIEW_TOGGLE, layout_info,
                        step_and_capture)

LIVE_C = "learned (live c)"
SPEEDS = (2, 4, 8, 16, 40)  # steps per second offered in the page
MIN_STEPS, MAX_STEPS = 10, 5000  # allowed episode lengths


class LiveCostGate(Gate):
    """Counterfactual gate trained at c=0, thresholded at the session's current cost."""

    name = LIVE_C

    def __init__(self, base: LearnedGate, session: "Session"):
        self.base, self.session = base, session

    def decide(self, ctx, f):
        q = self.base.q(f)
        return bool(q[SPEAK] - q[SILENT] > self.session.cost)


class Session:
    """Simulation state shared between the sim thread and the HTTP handlers."""

    def __init__(self, gate_dir: Path, layout: str, left: str, right: str | None, seed: int,
                 speed: float = 8, cost: float = 1.0, horizon: int = 400, autostart: bool = True):
        self.gate_dir, self.horizon = gate_dir, horizon
        self.cond = threading.Condition()
        self.kitchens: dict[str, Kitchen] = {}
        self.speed, self.cost = float(speed), float(cost)
        self.playing, self.pending = autostart, 0
        self.version, self.events = 0, []
        with self.cond:
            self.configure(layout, left, right, seed)
        self.thread = threading.Thread(target=self._loop, daemon=True)
        self.thread.start()

    # ---- gates -----------------------------------------------------------
    def kitchen(self, layout: str) -> Kitchen:
        if layout not in self.kitchens:
            self.kitchens[layout] = Kitchen(layout)
        return self.kitchens[layout]

    def gate_names(self, layout: str) -> list[str]:
        names = ["never", "always", "heuristic"]
        for c in (0.0, 0.5, 1.0, 2.0, 4.0):
            if gate_path(self.gate_dir, layout, "counterfactual", c).exists():
                names.append(f"learned c={c:g}")
        if gate_path(self.gate_dir, layout, "counterfactual", 0.0).exists():
            names.append(LIVE_C)
        return names

    def default_right(self, layout: str) -> str:
        names = self.gate_names(layout)
        return LIVE_C if LIVE_C in names else "heuristic"

    def make_gate(self, layout: str, name: str) -> Gate:
        if name == "never":
            return NeverGate()
        if name == "always":
            return AlwaysGate()
        if name == "heuristic":
            return HeuristicGate()
        if name == LIVE_C:
            return LiveCostGate(LearnedGate.load(gate_path(self.gate_dir, layout, "counterfactual", 0.0)), self)
        if name.startswith("learned c="):
            c = float(name.split("=", 1)[1])
            return LearnedGate.load(gate_path(self.gate_dir, layout, "counterfactual", c))
        raise ValueError(f"unknown gate {name!r}")

    # ---- episode control (call with self.cond held, or from __init__) ---------
    def configure(self, layout: str, left: str | None, right: str | None, seed: int,
                  steps: int | None = None):
        if steps is not None:
            self.horizon = min(max(int(steps), MIN_STEPS), MAX_STEPS)
        if layout not in LAYOUTS:
            raise ValueError(f"unknown layout {layout!r}")
        names = self.gate_names(layout)
        left = left if left in names else "never"
        right = right if right in names else self.default_right(layout)
        k = self.kitchen(layout)
        self.layout, self.left, self.right, self.seed = layout, left, right, int(seed)
        self.teams = {
            "L": Team(k, (g := self.make_gate(layout, left), g), seed=self.seed, horizon=self.horizon),
            "R": Team(k, (g := self.make_gate(layout, right), g), seed=self.seed, horizon=self.horizon),
        }
        self.blk = {"L": [0, 0], "R": [0, 0]}
        self.version += 1
        self.events = [self._reset_event()]
        self.cond.notify_all()

    def _reset_event(self) -> dict:
        return {"type": "reset", "version": self.version, "layout": self.layout, "seed": self.seed,
                "left": self.left, "right": self.right, "info": layout_info(self.kitchen(self.layout)),
                "layouts": list(LAYOUTS), "gates": self.gate_names(self.layout), "speeds": list(SPEEDS),
                **self._status()}

    def _status(self) -> dict:
        return {"playing": self.playing, "speed": self.speed, "cost": self.cost, "horizon": self.horizon}

    @property
    def done(self) -> bool:
        return self.teams["L"].done

    def control(self, msg: dict) -> dict:
        cmd = msg.get("cmd")
        with self.cond:
            if cmd == "play":
                if self.done:  # replay the same matchup from the start
                    self.configure(self.layout, self.left, self.right, self.seed)
                self.playing = True
            elif cmd == "pause":
                self.playing = False
            elif cmd == "step":
                self.playing = False
                self.pending += int(msg.get("n", 1))
            elif cmd == "speed":
                self.speed = min(max(float(msg["value"]), 0.5), 100.0)
            elif cmd == "cost":
                self.cost = min(max(float(msg["value"]), 0.0), 50.0)
            elif cmd == "config":
                self.configure(msg.get("layout", self.layout), msg.get("left", self.left),
                               msg.get("right", self.right), int(msg.get("seed", self.seed)),
                               msg.get("steps", self.horizon))
            else:
                raise ValueError(f"unknown command {cmd!r}")
            if cmd != "config":
                self.events.append({"type": "status", **self._status()})
            self.cond.notify_all()
            return {"ok": True, **self._status()}

    # ---- simulation thread -----------------------------------------------
    def _loop(self):
        while True:
            with self.cond:
                while not ((self.playing or self.pending) and not self.done):
                    self.cond.wait(timeout=0.5)
                k = self.kitchen(self.layout)
                fl, self.blk["L"] = step_and_capture(k, self.teams["L"], self.blk["L"])
                fr, self.blk["R"] = step_and_capture(k, self.teams["R"], self.blk["R"])
                self.events.append({"type": "frame", "L": fl, "R": fr})
                self.pending = max(0, self.pending - 1)
                if self.done:
                    self.playing, self.pending = False, 0
                    self.events.append({"type": "done", **self._status()})
                self.cond.notify_all()
                delay = 1.0 / self.speed if self.playing else 0.0
            if delay:
                time.sleep(delay)


def make_handler(session: Session):
    page = (LIVE_TEMPLATE.replace("__STYLE__", STYLE).replace("__LEGEND__", LEGEND)
            .replace("__LEGEND_BUTTON__", LEGEND_BUTTON).replace("__VIEW_TOGGLE__", VIEW_TOGGLE)
            .replace("__KEY_STRIP__", KEY_STRIP).replace("__DRAW_JS__", DRAW_JS)).encode()  # last: three.js is large and has no placeholders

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

        def do_GET(self):
            if self.path in ("/", "/index.html"):
                self._send(200, page, "text/html; charset=utf-8")
            elif self.path == "/stream":
                self._stream()
            else:
                self._send(404, b"not found", "text/plain")

        def do_POST(self):
            if self.path != "/control":
                return self._send(404, b"not found", "text/plain")
            try:
                n = int(self.headers.get("Content-Length", 0))
                result = session.control(json.loads(self.rfile.read(n) or b"{}"))
                self._send(200, json.dumps(result).encode(), "application/json")
            except (ValueError, KeyError, TypeError) as e:
                self._send(400, json.dumps({"ok": False, "error": str(e)}).encode(), "application/json")

        def _stream(self):
            self.send_response(200)
            self.send_header("Content-Type", "text/event-stream")
            self.send_header("Cache-Control", "no-store")
            self.send_header("Connection", "keep-alive")
            self.end_headers()
            version, idx = None, 0
            try:
                while True:
                    with session.cond:
                        if session.version != version:  # new episode: start from its reset event
                            version, idx = session.version, 0
                        while idx >= len(session.events) and session.version == version:
                            if not session.cond.wait(timeout=15):
                                break
                        if session.version != version:
                            continue
                        batch = session.events[idx:]
                        idx += len(batch)
                    if not batch:
                        self.wfile.write(b": keepalive\n\n")
                    for ev in batch:
                        self.wfile.write(f"data: {json.dumps(ev, separators=(',', ':'))}\n\n".encode())
                    self.wfile.flush()
            except (BrokenPipeError, ConnectionResetError):
                return

    return Handler


def serve(session: Session, host: str = "127.0.0.1", port: int = 8000) -> ThreadingHTTPServer:
    """Bind to `port` (or the next free one up to +10; 0 = any free port)."""
    handler = make_handler(session)
    last_err = None
    for p in ([0] if port == 0 else range(port, port + 11)):
        try:
            httpd = ThreadingHTTPServer((host, p), handler)
            httpd.daemon_threads = True
            return httpd
        except OSError as e:
            last_err = e
    raise last_err


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--layout", default="coordination_ring", choices=LAYOUTS)
    ap.add_argument("--left", default="never")
    ap.add_argument("--right", default=None, help=f"default: '{LIVE_C}' if trained gates exist, else heuristic")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400, help="episode length (total steps)")
    ap.add_argument("--speed", type=float, default=8, help="steps per second")
    ap.add_argument("--cost", type=float, default=1.0, help="initial message cost for the live-c gate")
    ap.add_argument("--gates", type=Path, default=Path("results/gates"))
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8000)
    ap.add_argument("--no-browser", action="store_true")
    args = ap.parse_args()

    session = Session(args.gates, args.layout, args.left, args.right, args.seed, args.speed, args.cost,
                      horizon=args.steps)
    httpd = serve(session, args.host, args.port)
    url = f"http://{args.host}:{httpd.server_address[1]}/"
    print(f"CACL live viewer running at {url}  (Ctrl+C to stop)", flush=True)
    if not args.no_browser:
        threading.Timer(0.3, lambda: webbrowser.open(url)).start()
    try:
        httpd.serve_forever()
    except KeyboardInterrupt:
        print("\nstopped")
    finally:
        httpd.server_close()


LIVE_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CACL Live Viewer</title>
<style>__STYLE__</style>
</head>
<body>
<main>
  <header class="bar">
    <div class="row">
      <select id="layout" class="title-select" aria-label="Layout"></select>
      <label class="field">Seed <input type="number" id="seed" min="0" value="0"></label>
      <label class="field" title="Episode length: total steps before the episode ends">Steps <select id="steps"></select></label>
      <span class="spacer"></span>
      <span id="conn" class="conn">Connecting…</span>
      __LEGEND_BUTTON__
      __VIEW_TOGGLE__
    </div>
    <div class="row">
      <button class="btn primary" id="play">▶ Play</button>
      <button class="btn" id="step" title="Advance one step (→ when live)">Step</button>
      <button class="btn icon" id="restart" title="Restart the episode" aria-label="Restart">↻</button>
      <select id="speed" title="Steps per second"></select>
      <input type="range" id="scrub" class="scrub" min="0" max="0" value="0" aria-label="Step">
      <button class="pill" id="live" title="Jump back to the newest step" hidden>Live</button>
      <span id="stepLabel" class="count"></span>
    </div>
  </header>
  __KEY_STRIP__
  <div class="panels">
    <section class="panel">
      <div class="panel-head"><div><h2>Baseline</h2><span class="note" id="noteL"></span></div>
        <div class="tools"><label class="costBox" id="costBoxL" hidden title="Message cost: the learned rule only talks when it expects the message to be worth more than this">Cost <input type="range" class="cost" data-cost min="0" max="6" step="0.1" value="1"><span class="val" data-costval>1.0</span></label><select id="left" aria-label="Baseline: when chefs talk"></select></div></div>
      <div id="pL"></div>
    </section>
    <section class="panel">
      <div class="panel-head"><div><h2>Candidate</h2><span class="note" id="noteR"></span></div>
        <div class="tools"><label class="costBox" id="costBoxR" hidden title="Message cost: the learned rule only talks when it expects the message to be worth more than this">Cost <input type="range" class="cost" data-cost min="0" max="6" step="0.1" value="1"><span class="val" data-costval>1.0</span></label><select id="right" aria-label="Candidate: when chefs talk"></select></div></div>
      <div id="pR"></div>
    </section>
  </div>
  __LEGEND__
</main>
<script>
__DRAW_JS__
const LIVE_C = "learned (live c)";
const STEP_CHOICES = [100, 200, 400, 800, 1600];
let cfg = null, history = [], follow = true, view = 0, playing = false, finished = false, PL, PR;

function send(cmd, extra = {}) {
  return fetch("/control", {method: "POST", headers: {"Content-Type": "application/json"},
                            body: JSON.stringify({cmd, ...extra})}).catch(() => {});
}
let cost = 1;
const costInputs = () => document.querySelectorAll("[data-cost]");
function setPlaying(p) { playing = p; $("play").textContent = p ? "❚❚ Pause" : "▶ Play"; }
function setSpeed(v) { setStepInterval(1000 / v); }
setupLegend(); setupViewToggle();
// The message-cost slider only matters for the learned (live c) rule, so it sits in that panel's header.
function updateCostBox() {
  if (!cfg) return;
  $("costBoxL").hidden = cfg.left !== LIVE_C; $("costBoxR").hidden = cfg.right !== LIVE_C;
  costInputs().forEach(r => { r.value = cost; paintRange(r); });
  document.querySelectorAll("[data-costval]").forEach(v => v.textContent = cost.toFixed(1));
  describeGate($("noteL"), cfg.left); describeGate($("noteR"), cfg.right);
}
function show(i) {
  $("live").hidden = follow || !history.length;
  if (!history.length) { drawFrame(PL, null); drawFrame(PR, null); $("stepLabel").textContent = `0 / ${cfg ? cfg.horizon : 0}`; return; }
  view = Math.max(0, Math.min(i, history.length - 1));
  const ev = history[view];
  drawFrame(PL, ev.L); drawFrame(PR, ev.R, ev.L);
  $("scrub").max = history.length - 1; $("scrub").value = view; paintRange($("scrub"));
  const done = finished && view === history.length - 1 ? " · Done" : "";
  $("stepLabel").textContent = `${ev.L.t + 1} / ${cfg.horizon}${done}`;
}
function fill(sel, options, value, fmt = String) {
  sel.innerHTML = options.map(o => `<option value="${o}">${fmt(o)}</option>`).join(""); sel.value = String(value);
}

const es = new EventSource("/stream");
es.onopen = () => { $("conn").textContent = "Connected"; $("conn").classList.remove("off"); };
es.onerror = () => { $("conn").textContent = "Disconnected"; $("conn").title = "Is `python -m cacl.live` still running?"; $("conn").classList.add("off"); };
es.onmessage = e => {
  const ev = JSON.parse(e.data);
  if (ev.type === "reset") {
    cfg = ev; history = []; follow = true; finished = false;
    fill($("layout"), ev.layouts, ev.layout, prettyLayout);
    fill($("left"), ev.gates, ev.left, prettyGate);
    fill($("right"), ev.gates, ev.right, prettyGate);
    const speeds = ev.speeds.includes(ev.speed) ? ev.speeds : [...ev.speeds, ev.speed].sort((a, b) => a - b);
    fill($("speed"), speeds, ev.speed, v => `${v}×`);
    const steps = STEP_CHOICES.includes(ev.horizon) ? STEP_CHOICES : [...STEP_CHOICES, ev.horizon].sort((a, b) => a - b);
    fill($("steps"), steps, ev.horizon);
    $("seed").value = ev.seed;
    cost = +ev.cost;
    PL = buildPanel($("pL"), ev.info, ev.left);
    PR = buildPanel($("pR"), ev.info, ev.right);
    setPlaying(ev.playing); setSpeed(ev.speed); updateCostBox(); show(0);
  } else if (ev.type === "frame") {
    history.push(ev);
    if (follow) show(history.length - 1); else { $("scrub").max = history.length - 1; paintRange($("scrub")); }
  } else if (ev.type === "status") {
    setPlaying(ev.playing); setSpeed(ev.speed);
  } else if (ev.type === "done") {
    finished = true; setPlaying(false); show(follow ? history.length - 1 : view);
  }
};

function config(extra) { send("config", {layout: $("layout").value, left: $("left").value, right: $("right").value,
                                         seed: +$("seed").value || 0, steps: +$("steps").value || 400, ...extra}); }
$("layout").onchange = () => config({left: "never", right: ""});   // server picks the default right gate
$("left").onchange = $("right").onchange = () => config();
$("seed").onchange = () => config();
$("steps").onchange = () => config();
$("restart").onclick = () => config();
$("play").onclick = () => send(playing ? "pause" : "play");
$("step").onclick = () => { follow = true; send("step"); };
$("speed").onchange = () => { setSpeed(+$("speed").value); send("speed", {value: +$("speed").value}); };
costInputs().forEach(r => r.oninput = () => { cost = +r.value; updateCostBox(); send("cost", {value: cost}); });
$("scrub").oninput = e => { follow = +e.target.value === history.length - 1; show(+e.target.value); };
$("live").onclick = () => { follow = true; show(history.length - 1); };
document.addEventListener("keydown", e => {
  if (["SELECT", "INPUT"].includes(e.target.tagName)) return;
  if (e.code === "Space") { e.preventDefault(); $("play").click(); }
  if (e.code === "ArrowLeft") { follow = false; show(view - 1); }
  if (e.code === "ArrowRight") {
    if (view < history.length - 1) { show(view + 1); follow = view === history.length - 1; $("live").hidden = follow; }
    else $("step").click();
  }
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
