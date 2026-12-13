"""Record episodes and write a self-contained HTML replay viewer.

    python -m visualization.visualize                       # all layouts, default conditions -> results/replay.html
    python -m visualization.visualize --seed 3 --steps 200

The viewer shows two conditions side by side on the same seed (same start cells and
same action noise), so differences come from communication alone.

The frame format (`step_and_capture`) and the drawing code (STYLE, DRAW_JS) are shared
with the live viewer in visualization/live.py, so both draw exactly the same picture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .gates import AlwaysGate, HeuristicGate, LearnedGate, NeverGate, gate_path
from .kitchen import LAYOUTS, Kitchen
from .tasks import pot_info
from .team import Team, _path_from


def step_and_capture(kitchen: Kitchen, team: Team, prev_blk: list[int]) -> tuple[dict, list[int]]:
    """Snapshot the state, advance one step, and return (frame, blocked flags for the next frame).

    A frame shows the state *before* the step plus the decisions made in it (tasks, who spoke,
    announced paths). `blk[i]` is 0, or the [x, y] cell agent i tried and failed to enter on the
    previous step. `ip[i]` is agent i's standing announced intention: the task it last told its
    teammate and the part of that message's path still ahead of it, or None if it never spoke or
    has since left the announced path (the same rule the teammate uses to keep trusting it).
    """
    s = team.sim.state
    players = [[p.position[0], p.position[1], p.orientation[0], p.orientation[1],
                p.held_object.name if p.held_object else ""] for p in s.players]
    objs = [[pos[0], pos[1], o.name] for pos, o in s.objects.items() if pos in kitchen.counters]
    pots = []
    for pot in kitchen.pots:
        n, status = pot_info(s, pot)
        remain = s.get_object(pot).cook_time_remaining if status == "cooking" else 0
        pots.append([n, status, remain])
    t = team.sim.t
    before = list(team.stats.messages_by_agent)
    info = team.step()
    spoke = [int(team.stats.messages_by_agent[i] > before[i]) for i in range(2)]
    paths = [list(map(list, team.mem[i].last_sent.path)) if spoke[i] else None for i in range(2)]
    intents = []
    for i in range(2):
        sent = team.mem[i].last_sent
        rest = _path_from(sent, t, tuple(players[i][:2])) if sent else None
        intents.append({"task": str(sent.task), "path": [list(c) for c in rest]} if rest else None)
    st = team.stats
    frame = {
        "t": t, "p": players, "o": objs, "pots": pots,
        "task": [str(team.mem[i].task) for i in range(2)],
        "spk": spoke, "path": paths, "ip": intents, "blk": prev_blk,
        "r": st.reward, "m": st.messages, "b": st.blocked, "d": st.duplicate_steps,
    }
    nxt = [info["intended"][i] if info["blocked_by_agent"][i] else 0 for i in range(2)]
    return frame, nxt


def narrow_cells(kitchen: Kitchen) -> list[list[int]]:
    """Floor cells walled in on both opposite sides (a one-wide passage), for display only."""
    w = kitchen.walkable
    out = []
    for (x, y) in sorted(w):
        horiz = (x - 1, y) not in w and (x + 1, y) not in w
        vert = (x, y - 1) not in w and (x, y + 1) not in w
        if horiz or vert:
            out.append([x, y])
    return out


def layout_info(kitchen: Kitchen) -> dict:
    return {"terrain": ["".join(row) for row in kitchen.terrain], "pots": [list(p) for p in kitchen.pots],
            "narrow": narrow_cells(kitchen)}


def record(kitchen: Kitchen, gate, seed: int, steps: int) -> list[dict]:
    team = Team(kitchen, (gate, gate), seed=seed, horizon=steps)
    frames, blk = [], [0, 0]
    while not team.done:
        frame, blk = step_and_capture(kitchen, team, blk)
        frames.append(frame)
    return frames


def default_conditions(layout: str, gate_dir: Path):
    out = [("never", NeverGate()), ("always", AlwaysGate()), ("heuristic", HeuristicGate())]
    for c in (1.0, 4.0):
        p = gate_path(gate_dir, layout, "counterfactual", c)
        if p.exists():
            out.append((f"learned c={c:g}", LearnedGate.load(p)))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--layout", nargs="+", default=list(LAYOUTS))
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--steps", type=int, default=400)
    ap.add_argument("--gates", type=Path, default=Path("results/gates"))
    ap.add_argument("--out", type=Path, default=Path("results/replay.html"))
    args = ap.parse_args()

    data = {"seed": args.seed, "layouts": {}}
    for layout in args.layout:
        k = Kitchen(layout)
        runs = {}
        for name, gate in default_conditions(layout, args.gates):
            runs[name] = record(k, gate, args.seed, args.steps)
            f = runs[name][-1]
            print(f"{layout:20s} {name:14s} reward={f['r']:.0f} msgs={f['m']} blocked={f['b']}")
        data["layouts"][layout] = {**layout_info(k), "runs": runs}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(render_replay(data))
    print(f"wrote {args.out}")


def render_replay(data: dict) -> str:
    return (REPLAY_TEMPLATE.replace("__STYLE__", STYLE).replace("__LEGEND__", LEGEND)
            .replace("__LEGEND_BUTTON__", LEGEND_BUTTON).replace("__VIEW_TOGGLE__", VIEW_TOGGLE)
            .replace("__KEY_STRIP__", KEY_STRIP)
            .replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/"))
            .replace("__DRAW_JS__", DRAW_JS))  # last: three.js is large and contains no placeholders


# --------------------------------------------------------------------------------------
# Shared page pieces (also used by visualization/live.py). The board is drawn with three.js r170,
# vendored in visualization/static/ and inlined so both pages work offline.
# --------------------------------------------------------------------------------------

STATIC = Path(__file__).parent / "static"


def three_as_global() -> str:
    """three.module.min.js rewritten as a classic script that sets window.THREE.

    The r170 build is one self-contained ES module ending in a single `export{a as B,...}`.
    Wrapping it in a function and turning that export into an object lets it be inlined in a
    plain <script> (an inline module cannot be imported by name).
    """
    src = (STATIC / "three.module.min.js").read_text(encoding="utf-8")
    head, sep, tail = src.rpartition("export{")
    if not sep or "import" in tail:
        raise RuntimeError("unexpected three.js build: expected one trailing export{...}")
    names = []
    for part in tail.strip().rstrip(";").rstrip("}").split(","):
        local, _, exported = part.strip().partition(" as ")
        names.append(f"{exported or local}:{local}")
    return f'(function(){{"use strict";\n{head}\nwindow.THREE={{{",".join(names)}}};}})();'


STYLE = (STATIC / "viewer.css").read_text(encoding="utf-8")
DRAW_JS = three_as_global() + "\n" + (STATIC / "board.js").read_text(encoding="utf-8")

LEGEND_BUTTON = r"""<button class="icon-btn" id="legendBtn" title="What do the markers mean?" aria-label="Show legend" aria-haspopup="dialog">?</button>"""

VIEW_TOGGLE = r"""<div class="seg" role="group" aria-label="Camera"><button data-view="iso">3D</button><button data-view="top">Top</button></div>"""

# Always-visible key under the top bar: what the coloured marks on the boards mean.
KEY_STRIP = r"""<div class="keyline">
    <span class="caption">Both sides get the same start and random noise. Only the rule for when chefs talk differs.</span>
    <div class="keys" aria-label="Key">
      <span><i class="chef" style="background:var(--a)"></i>Chef A</span>
      <span><i class="chef" style="background:var(--b)"></i>Chef B</span>
      <span>💬 Message sent</span>
      <span><i class="route"></i>Announced route</span>
      <span><i class="pin"></i>Announced destination</span>
      <span><i class="bump"></i>Blocked by teammate</span>
    </div>
  </div>"""

LEGEND = r"""
  <dialog id="legendDlg" aria-labelledby="legendTitle">
    <div class="dlg-head"><h2 id="legendTitle">What the markers mean</h2>
      <button class="icon-btn" id="legendClose" aria-label="Close legend">✕</button></div>
    <div class="legend" id="legend"></div>
  </dialog>
"""

REPLAY_TEMPLATE = r"""<!doctype html>
<html lang="en">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>CACL Episode Replay</title>
<style>__STYLE__</style>
</head>
<body>
<main>
  <header class="bar">
    <div class="row">
      <select id="layout" class="title-select" aria-label="Layout"></select>
      <span class="field">Seed <span class="val" id="seedVal"></span></span>
      <span class="spacer"></span>
      __LEGEND_BUTTON__
      __VIEW_TOGGLE__
    </div>
    <div class="row">
      <button class="btn primary" id="play">▶ Play</button>
      <button class="btn icon" id="back" title="Step back (←)" aria-label="Step back">‹</button>
      <button class="btn icon" id="fwd" title="Step forward (→)" aria-label="Step forward">›</button>
      <select id="speed" title="Playback speed"><option value="4">0.5×</option><option value="8" selected>1×</option><option value="16">2×</option><option value="40">5×</option></select>
      <input type="range" id="scrub" class="scrub" min="0" value="0" aria-label="Step">
      <span id="stepLabel" class="count"></span>
    </div>
  </header>
  __KEY_STRIP__
  <div class="panels">
    <section class="panel">
      <div class="panel-head"><div><h2>Baseline</h2><span class="note" id="noteL"></span></div>
        <div class="tools"><select id="left" aria-label="Baseline: when chefs talk"></select></div></div>
      <div id="pL"></div>
    </section>
    <section class="panel">
      <div class="panel-head"><div><h2>Candidate</h2><span class="note" id="noteR"></span></div>
        <div class="tools"><select id="right" aria-label="Candidate: when chefs talk"></select></div></div>
      <div id="pR"></div>
    </section>
  </div>
  __LEGEND__
</main>
<script>
const DATA = __DATA__;
</script>
<script>
__DRAW_JS__
let t = 0, timer = null, PL, PR;

function rebuild() {
  const L = DATA.layouts[$("layout").value];
  PL = buildPanel($("pL"), L, $("left").value);  PL.frames = L.runs[$("left").value];
  PR = buildPanel($("pR"), L, $("right").value); PR.frames = L.runs[$("right").value];
  const n = Math.max(PL.frames.length, PR.frames.length);
  $("scrub").max = n - 1;
  if (t > n - 1) t = 0;
  PL.lastT = PR.lastT = null;
  describeGate($("noteL"), $("left").value); describeGate($("noteR"), $("right").value);
  render();
}
function render() {
  const fl = PL.frames[Math.min(t, PL.frames.length - 1)];
  drawFrame(PL, fl);
  drawFrame(PR, PR.frames[Math.min(t, PR.frames.length - 1)], fl);
  $("scrub").value = t; paintRange($("scrub"));
  $("stepLabel").textContent = `${t + 1} / ${+$("scrub").max + 1}`;
}
function fillConds() {
  const runs = Object.keys(DATA.layouts[$("layout").value].runs);
  for (const [id, def] of [["left", "never"], ["right", runs.includes("learned c=1") ? "learned c=1" : "heuristic"]]) {
    const cur = $(id).value;
    $(id).innerHTML = runs.map(r => `<option value="${r}">${prettyGate(r)}</option>`).join("");
    $(id).value = runs.includes(cur) ? cur : def;
  }
}
function play(on) {
  clearInterval(timer); timer = null;
  setStepInterval(1000 / +$("speed").value);
  $("play").textContent = on ? "❚❚ Pause" : "▶ Play";
  if (on) {
    if (t >= +$("scrub").max) { t = 0; render(); }
    timer = setInterval(() => {
      if (t >= +$("scrub").max) return play(false);
      t++; render();
    }, 1000 / +$("speed").value);
  }
}

$("layout").innerHTML = Object.keys(DATA.layouts).map(l => `<option value="${l}">${prettyLayout(l)}</option>`).join("");
if (DATA.layouts.coordination_ring) $("layout").value = "coordination_ring";
$("seedVal").textContent = DATA.seed;
setStepInterval(1000 / +$("speed").value);
setupLegend(); setupViewToggle();
fillConds(); rebuild();
$("layout").onchange = () => { fillConds(); rebuild(); };
$("left").onchange = $("right").onchange = rebuild;
$("play").onclick = () => play(!timer);
$("speed").onchange = () => { if (timer) play(true); };
$("scrub").oninput = e => { t = +e.target.value; render(); };
$("back").onclick = () => { play(false); t = Math.max(0, t - 1); render(); };
$("fwd").onclick = () => { play(false); t = Math.min(+$("scrub").max, t + 1); render(); };
document.addEventListener("keydown", e => {
  if (e.target.tagName === "SELECT" || e.target.tagName === "INPUT") return;
  if (e.code === "Space") { e.preventDefault(); play(!timer); }
  if (e.code === "ArrowRight") $("fwd").click();
  if (e.code === "ArrowLeft") $("back").click();
});
</script>
</body>
</html>
"""

if __name__ == "__main__":
    main()
