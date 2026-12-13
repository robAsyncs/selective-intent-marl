"""Record episodes and write a self-contained HTML replay viewer.

    python -m cacl.visualize                       # all layouts, default conditions -> results/replay.html
    python -m cacl.visualize --seed 3 --steps 200

The viewer shows two conditions side by side on the same seed (same start cells and
same action noise), so differences come from communication alone.

The frame format (`step_and_capture`) and the drawing code (STYLE, DRAW_JS) are shared
with the live viewer in cacl/live.py, so both draw exactly the same picture.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .gates import AlwaysGate, HeuristicGate, LearnedGate, NeverGate
from .kitchen import LAYOUTS, Kitchen
from .tasks import pot_info
from .team import Team
from .train_gate import gate_path


def step_and_capture(kitchen: Kitchen, team: Team, prev_blk: list[int]) -> tuple[dict, list[int]]:
    """Snapshot the state, advance one step, and return (frame, blocked flags for the next frame).

    A frame shows the state *before* the step plus the decisions made in it (tasks, who spoke,
    announced paths). `blk[i]` is 0, or the [x, y] cell agent i tried and failed to enter on the
    previous step.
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
    st = team.stats
    frame = {
        "t": t, "p": players, "o": objs, "pots": pots,
        "task": [str(team.mem[i].task) for i in range(2)],
        "spk": spoke, "path": paths, "blk": prev_blk,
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
    return (REPLAY_TEMPLATE.replace("__STYLE__", STYLE).replace("__DRAW_JS__", DRAW_JS)
            .replace("__LEGEND__", LEGEND).replace("__LEGEND_BUTTON__", LEGEND_BUTTON)
            .replace("__DATA__", json.dumps(data, separators=(",", ":")).replace("</", "<\\/")))


# --------------------------------------------------------------------------------------
# Shared page pieces (also used by cacl/live.py)
# --------------------------------------------------------------------------------------

STYLE = r"""
  /* Always dark, on the #04080F background. */
  :root {
    color-scheme: dark;
    --bg:#04080F; --surface:#0c1320; --text:#e8ebf0; --muted:#94a0b2; --border:#1f2a3b;
    --a:#6a9cf0; --b:#f0a050; --bad:#ef6b6b; --good:#4cc47c; --accent:#a08cf2;
    --floor:#434955; --floor2:#3b414c; --wood:#8a6644; --woodEdge:#5a3f26; --crate:#7d5530;
    --steel:#3c4045; --potBody:#7d848c; --potEdge:#2c3034; --potMouth:#1d2023;
    --plate:#ecece6; --plateEdge:#8a9196; --soup:#d9752f; --onion:#e8b84a; --onionEdge:#9b6f14; --leaf:#4f9a3a;
    --skin:#f1c9a0; --jacket:#ffffff; --chefEdge:#2a2a2a; --serve:#2a6a44; --stripe:#e0a020; --steam:#c3c7cc; --gold:#e2b23c;
  }
  * { box-sizing: border-box; }
  body { margin:0; background:var(--bg); color:var(--text); font:15px/1.5 system-ui,-apple-system,sans-serif; }
  main { max-width:1100px; margin:0 auto; padding:28px 16px 60px; }
  h1 { font-size:1.6rem; margin:0 0 4px; }
  .sub { color:var(--muted); margin:0 0 18px; }
  .controls { display:flex; flex-wrap:wrap; gap:10px 14px; align-items:center; background:var(--surface);
    border:1px solid var(--border); border-radius:12px; padding:12px 14px; position:sticky; top:8px; z-index:2; }
  label { font-size:.85rem; color:var(--muted); display:flex; gap:6px; align-items:center; }
  select, button, input[type=number] { font:inherit; color:var(--text); background:var(--bg); border:1px solid var(--border);
    border-radius:8px; padding:4px 10px; }
  input[type=number] { width:70px; }
  button.primary { background:var(--accent); color:#fff; border-color:var(--accent); min-width:76px; }
  input[type=range] { flex:1 1 220px; accent-color:var(--accent); }
  #stepLabel { font-variant-numeric:tabular-nums; min-width:92px; font-size:.9rem; }
  .panels { display:grid; grid-template-columns:1fr 1fr; gap:16px; margin-top:16px; }
  @media (max-width:760px) { .panels { grid-template-columns:1fr; } }
  .panel { background:var(--surface); border:1px solid var(--border); border-radius:14px; padding:14px; }
  .panel-head { display:flex; align-items:center; gap:10px; margin:0 0 10px; flex-wrap:wrap; }
  .panel-head select { font-weight:600; }
  .panel-head .note { font-size:.8rem; color:var(--muted); font-variant-numeric:tabular-nums; }
  .panel svg { width:100%; height:auto; display:block; overflow:visible; border-radius:6px; }
  .stats { display:grid; grid-template-columns:repeat(4,1fr); gap:6px; margin-top:10px; }
  .stat { background:var(--bg); border-radius:8px; padding:6px 8px; }
  .stat b { display:block; font-size:1.1rem; font-variant-numeric:tabular-nums; }
  .stat span { font-size:.72rem; color:var(--muted); }
  .stat.reward b { color:var(--good); }
  .tasks { font-size:.82rem; margin-top:8px; font-family:ui-monospace,Menlo,monospace; }
  .tasks div { white-space:nowrap; overflow:hidden; text-overflow:ellipsis; }
  .legend { display:grid; grid-template-columns:repeat(auto-fill,minmax(170px,1fr)); gap:10px 16px; }
  .icon-btn { display:inline-flex; align-items:center; justify-content:center; width:34px; height:34px; padding:0;
    border-radius:50%; color:var(--muted); cursor:pointer; }
  .icon-btn:hover { color:var(--accent); border-color:var(--accent); }
  dialog#legendDlg { width:min(760px, calc(100vw - 32px)); max-height:calc(100vh - 64px); overflow:auto;
    background:var(--surface); color:var(--text); border:1px solid var(--border); border-radius:16px; padding:16px 18px 18px; }
  dialog#legendDlg::backdrop { background:rgba(0,0,0,.45); }
  .dlg-head { display:flex; align-items:center; justify-content:space-between; margin-bottom:12px; }
  .dlg-head h2 { font-size:1.05rem; margin:0; }
  .legend div { display:flex; align-items:center; gap:8px; font-size:.82rem; color:var(--muted); }
  .legend svg { width:36px; height:36px; flex:none; overflow:visible; }
  svg text { font-family:system-ui,sans-serif; }
  .chef { will-change: transform; }
"""

LEGEND_BUTTON = r"""<button class="icon-btn" id="legendBtn" title="What do the icons mean?" aria-label="Show legend" aria-haspopup="dialog"><svg viewBox="0 0 24 24" width="18" height="18" aria-hidden="true"><circle cx="12" cy="12" r="10" fill="none" stroke="currentColor" stroke-width="2"/><path d="M12 11v6" stroke="currentColor" stroke-width="2.2" stroke-linecap="round"/><circle cx="12" cy="7.3" r="1.4" fill="currentColor"/></svg></button>"""

LEGEND = r"""
  <dialog id="legendDlg" aria-labelledby="legendTitle">
    <div class="dlg-head"><h2 id="legendTitle">What the icons mean</h2>
      <button class="icon-btn" id="legendClose" aria-label="Close legend">✕</button></div>
    <div class="legend" id="legend"></div>
  </dialog>
"""

DRAW_JS = r"""
const C = 64;
const $ = id => document.getElementById(id);
const NS = "http://www.w3.org/2000/svg";
const css = v => `var(--${v})`;
let MOVE_MS = 110, PANEL_SEQ = 0;

// Display names: data keeps snake_case/lowercase ids; the UI shows capitalised words.
const cap = s => s ? s[0].toUpperCase() + s.slice(1) : s;
const prettyLayout = s => s.split("_").map(cap).join(" ");
const prettyGate = s => cap(s);
function prettyTask(t) {
  const [kind, target] = (t || "").split("@");
  return cap(kind.replace(/_/g, " ")) + (target ? ` → ${target}` : "");
}

// Chefs glide between cells over most of one step; very fast playback snaps instead.
function setStepInterval(ms) { MOVE_MS = ms < 60 ? 0 : Math.min(ms * 0.85, 350); }

function el(tag, attrs, parent, text) {
  const e = document.createElementNS(NS, tag);
  for (const k in attrs) e.setAttribute(k, attrs[k]);
  if (text !== undefined) e.textContent = text;
  if (parent) parent.appendChild(e);
  return e;
}
const at = (g, x, y, s = 1) => el("g", {transform: `translate(${x},${y}) scale(${s})`}, g);

// ---------- food & tool icons (drawn centred on x, y) ----------
function onionIcon(g, x, y, s = 1) {
  const o = at(g, x, y, s);
  el("path", {d: "M0,-9 C2,-6 8,-4 8,2 C8,7 4,9 0,9 C-4,9 -8,7 -8,2 C-8,-4 -2,-6 0,-9 Z",
              fill: css("onion"), stroke: css("onionEdge"), "stroke-width": 1.2}, o);
  el("path", {d: "M-3,-4 C-5,0 -5,5 -2,8 M3,-4 C5,0 5,5 2,8", stroke: css("onionEdge"), "stroke-width": .8, fill: "none", opacity: .7}, o);
  el("path", {d: "M0,-9 C-1,-12 -3,-13 -4,-15 M0,-9 C1,-12 3,-13 3,-16", stroke: css("leaf"), "stroke-width": 1.8,
              fill: "none", "stroke-linecap": "round"}, o);
  return o;
}
function plateIcon(g, x, y, s = 1, soup = false) {
  const o = at(g, x, y, s);
  el("ellipse", {cx: 0, cy: 2, rx: 12, ry: 8, fill: css("plate"), stroke: css("plateEdge"), "stroke-width": 1.2}, o);
  el("ellipse", {cx: 0, cy: 2, rx: 7.5, ry: 4.8, fill: soup ? css("soup") : "none", stroke: css("plateEdge"), "stroke-width": .8}, o);
  if (soup) el("path", {d: "M-3,-3 c-2,-3 2,-5 0,-8 M3,-3 c-2,-3 2,-5 0,-8", stroke: css("steam"), "stroke-width": 1.4,
                        fill: "none", "stroke-linecap": "round"}, o);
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
  const kind = (task || "").split("@")[0];
  if (kind === "get_onion" || kind === "put_onion") return onionIcon(g, x, y, s);
  if (kind === "get_dish") return plateIcon(g, x, y, s);
  if (kind === "get_soup" || kind === "pickup_soup") return plateIcon(g, x, y, s, true);
  if (kind === "deliver") return bellIcon(g, x, y, s);
  if (kind === "start_cook") return flameIcon(g, x, y, s);
  el("text", {x, y: y + 5, "text-anchor": "middle", "font-size": 14 * s, "font-weight": 700, fill: css("muted")}, g,
     kind === "handoff" ? "⇄" : kind === "drop" ? "↓" : "…");
}

// ---------- kitchen tiles ----------
function drawCell(g, ch, x, y, narrow, pid) {
  const X = x * C, Y = y * C, cx = X + C / 2, cy = Y + C / 2;
  const tip = {X: "table", P: "stove with pot", O: "onion crate", D: "stack of plates", S: "serving window"}[ch] || "floor";
  const cell = el("g", {}, g);
  el("title", {}, cell, narrow ? "narrow corridor" : tip);
  const floor = ch === " " || /\d/.test(ch);
  if (floor) {
    el("rect", {x: X, y: Y, width: C, height: C, fill: css((x + y) % 2 ? "floor" : "floor2")}, cell);
    if (narrow && pid) el("rect", {x: X, y: Y, width: C, height: C, fill: `url(#${pid})`, opacity: .28}, cell);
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
    el("rect", {x: cx - 23, y: cy - 6, width: 7, height: 5, rx: 2, fill: css("potEdge")}, cell);
    el("rect", {x: cx + 16, y: cy - 6, width: 7, height: 5, rx: 2, fill: css("potEdge")}, cell);
    el("path", {d: `M${cx - 17},${cy - 4} L${cx - 15},${cy + 13} Q${cx},${cy + 19} ${cx + 15},${cy + 13} L${cx + 17},${cy - 4} Z`,
                fill: css("potBody"), stroke: css("potEdge"), "stroke-width": 1.2}, cell);
    el("ellipse", {cx, cy: cy - 4, rx: 17, ry: 6, fill: css("potMouth"), stroke: css("potEdge"), "stroke-width": 1.2}, cell);
    return;
  }
  // tables (counters), possibly holding a crate or plate stack
  el("rect", {x: X, y: Y, width: C, height: C, fill: css("wood")}, cell);
  el("path", {d: `M${X + 4},${Y + 18} q16,-3 28,0 t28,0 M${X + 4},${Y + 34} q16,3 28,0 t28,0 M${X + 4},${Y + 50} q16,-3 28,0 t28,0`,
              stroke: css("woodEdge"), "stroke-width": 1, fill: "none", opacity: .35}, cell);
  el("rect", {x: X + 1.5, y: Y + 1.5, width: C - 3, height: C - 3, fill: "none", stroke: css("woodEdge"), "stroke-width": 2, opacity: .6}, cell);
  if (ch === "O") {
    el("rect", {x: X + 8, y: Y + 22, width: C - 16, height: 32, rx: 3, fill: css("crate"), stroke: "#5c3a18", "stroke-width": 1.2}, cell);
    el("path", {d: `M${X + 8},${Y + 33} H${X + C - 8} M${X + 8},${Y + 44} H${X + C - 8}`, stroke: "#5c3a18", "stroke-width": 1, opacity: .6}, cell);
    onionIcon(cell, cx - 12, Y + 20, .85); onionIcon(cell, cx + 12, Y + 20, .85); onionIcon(cell, cx, Y + 16, .95);
  } else if (ch === "D") {
    [12, 6, 0].forEach(dy => plateIcon(cell, cx, cy + dy, 1.25));
  }
}

function hazardPattern(svg, pid) {
  const defs = el("defs", {}, svg);
  const p = el("pattern", {id: pid, width: 12, height: 12, patternUnits: "userSpaceOnUse", patternTransform: "rotate(45)"}, defs);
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
  el("path", {d: "M-9,-15 C-14,-17 -12,-27 -6,-25 C-5,-31 5,-31 6,-25 C12,-27 14,-17 9,-15 Z",
              fill: css("jacket"), stroke: css("chefEdge"), "stroke-width": 1}, g);
  const face = el("g", {}, g), hands = el("g", {}, g), extra = el("g", {}, g);
  return {g, a, face, hands, extra, team};
}

function drawChefParts(ch, ox, oy, held, spoke, task, blocked) {
  ch.face.innerHTML = ""; ch.hands.innerHTML = ""; ch.extra.innerHTML = "";
  if (oy !== -1) {  // facing up (away from us): back of the head, no face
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
  if (spoke) {
    const b = el("g", {}, ch.extra);
    el("path", {d: "M-15,-56 h30 a8,8 0 0 1 8,8 v10 a8,8 0 0 1 -8,8 h-11 l-4,6 l-4,-6 h-11 a8,8 0 0 1 -8,-8 v-10 a8,8 0 0 1 8,-8 Z",
                fill: css("surface"), stroke: ch.team, "stroke-width": 2}, b);
    taskIcon(b, task, 0, -43, .8);
  }
}

function placeChef(ch, x, y, animate) {
  ch.g.style.transition = animate && MOVE_MS ? `transform ${MOVE_MS}ms linear` : "none";
  ch.g.style.transform = `translate(${x * C + C / 2}px, ${y * C + C / 2 + 2}px)`;
}

// ---------- panels ----------
// Draws the static kitchen for one layout ({terrain, pots, narrow}) and returns a panel handle.
function buildPanel(div, L, title) {
  const H = L.terrain.length, W = L.terrain[0].length, pid = `hz${++PANEL_SEQ}`;
  const narrow = new Set((L.narrow || []).map(([x, y]) => `${x},${y}`));
  div.innerHTML = "";
  const svg = el("svg", {viewBox: `0 0 ${W * C} ${H * C}`, role: "img", "aria-label": `${title}: kitchen replay`}, div);
  hazardPattern(svg, pid);
  const terrain = el("g", {}, svg);
  L.terrain.forEach((row, y) => [...row].forEach((ch, x) => drawCell(terrain, ch, x, y, narrow.has(`${x},${y}`), pid)));
  const dyn = el("g", {}, svg);
  const chefLayer = el("g", {}, svg);
  const chefs = [makeChef(chefLayer, 0), makeChef(chefLayer, 1)];
  const stats = document.createElement("div"); stats.className = "stats"; div.appendChild(stats);
  const tasks = document.createElement("div"); tasks.className = "tasks"; div.appendChild(tasks);
  return {svg, dyn, chefs, stats, tasks, L, frames: [], lastT: null};
}

// Draws one recorded frame (see step_and_capture in visualize.py) into a panel.
function drawFrame(P, f) {
  const g = P.dyn; g.innerHTML = "";
  if (!f) { P.chefs.forEach(c => c.g.style.display = "none"); P.stats.innerHTML = ""; P.tasks.innerHTML = ""; P.lastT = null; return; }
  const animate = P.lastT !== null && f.t === P.lastT + 1;
  P.lastT = f.t;
  // cells a chef tried to enter but was blocked from (red)
  f.blk.forEach(c => {
    if (!Array.isArray(c)) return;
    el("rect", {x: c[0] * C + 2, y: c[1] * C + 2, width: C - 4, height: C - 4, rx: 6,
                fill: css("bad"), "fill-opacity": .35, stroke: css("bad"), "stroke-width": 3}, g);
  });
  // items left on tables
  f.o.forEach(([x, y, n]) => itemIcon(g, n, x * C + C / 2, y * C + C / 2, 1.1));
  // pots: onions inside, then soup, flame + progress ring while cooking, tick when ready
  P.L.pots.forEach(([x, y], j) => {
    const [n, status, remain] = f.pots[j], cx = x * C + C / 2, cy = y * C + C / 2;
    if (status === "cooking" || status === "ready") {
      el("ellipse", {cx, cy: cy - 4, rx: 15, ry: 4.6, fill: css("soup")}, g);
    } else {
      [[-8, -4], [0, -6], [8, -4]].slice(0, n).forEach(([dx, dy]) => onionIcon(g, cx + dx, cy + dy, .55));
    }
    if (status === "cooking") {
      flameIcon(g, cx, cy + 22, .7);
      const r = 27, frac = Math.max(0, Math.min(1, 1 - remain / 20)), len = 2 * Math.PI * r;
      el("circle", {cx, cy, r, fill: "none", stroke: "#00000033", "stroke-width": 4}, g);
      el("circle", {cx, cy, r, fill: "none", stroke: css("soup"), "stroke-width": 4, "stroke-linecap": "round",
                    "stroke-dasharray": `${len * frac} ${len}`, transform: `rotate(-90 ${cx} ${cy})`}, g);
    }
    if (status === "ready") {
      el("path", {d: `M${cx - 5},${cy - 10} c-3,-4 3,-7 0,-12 M${cx + 5},${cy - 10} c-3,-4 3,-7 0,-12`,
                  stroke: css("steam"), "stroke-width": 2, fill: "none", "stroke-linecap": "round"}, g);
      el("circle", {cx: cx + 21, cy: cy - 21, r: 8, fill: css("good"), stroke: "#fff", "stroke-width": 1.5}, g);
      el("path", {d: `M${cx + 17},${cy - 21} l3,3 l5,-6`, stroke: "#fff", "stroke-width": 2, fill: "none", "stroke-linecap": "round"}, g);
    }
  });
  // announced paths
  f.path.forEach((p, a) => {
    if (!p || p.length < 2) return;
    el("polyline", {points: p.map(([x, y]) => `${x * C + C / 2},${y * C + C / 2 + 14}`).join(" "), fill: "none",
                    stroke: css(a ? "b" : "a"), "stroke-width": 4, "stroke-dasharray": "2 8", "stroke-linecap": "round", opacity: .85}, g);
  });
  // chefs (persistent, so they can glide)
  f.p.forEach(([x, y, ox, oy, held], a) => {
    const ch = P.chefs[a];
    ch.g.style.display = "";
    placeChef(ch, x, y, animate);
    drawChefParts(ch, ox, oy, held, f.spk[a], f.task[a], f.blk[a]);
  });
  const s = (v, l, cls = "") => `<div class="stat ${cls}"><b>${v}</b><span>${l}</span></div>`;
  P.stats.innerHTML = s(f.r, "Reward", "reward") + s(f.m, "Messages") + s(f.b, "Blocked") + s(f.d, "Duplicate steps");
  P.tasks.innerHTML = `<div style="color:${css("a")}">Chef A: ${prettyTask(f.task[0])}${f.spk[0] ? "  💬" : ""}</div>` +
                      `<div style="color:${css("b")}">Chef B: ${prettyTask(f.task[1])}${f.spk[1] ? "  💬" : ""}</div>`;
}

// ---------- legend (popup) built from the same drawings ----------
function setupLegend() {
  const dlg = $("legendDlg");
  buildLegend($("legend"));
  $("legendBtn").onclick = () => dlg.showModal();
  $("legendClose").onclick = () => dlg.close();
  dlg.addEventListener("click", e => { if (e.target === dlg) dlg.close(); });  // click outside closes
}
function buildLegend(div) {
  if (!div) return;
  const entry = (label, vb, draw) => {
    const d = document.createElement("div");
    const svg = el("svg", {viewBox: vb, "aria-hidden": "true"}, d);
    draw(svg);
    d.appendChild(document.createTextNode(label));
    div.appendChild(d);
  };
  const cell = ch => g => drawCell(g, ch, 0, 0, false, null);
  const chef = (a, ox, oy, held, spoke, task, blk) => g => {
    const c = makeChef(g, a); c.g.setAttribute("transform", "translate(32,36)");
    drawChefParts(c, ox, oy, held, spoke, task, blk);
  };
  entry("Chef A (blue apron)", "0 0 64 64", chef(0, 0, 1, "", 0, "", 0));
  entry("Chef B (orange apron)", "0 0 64 64", chef(1, 0, 1, "", 0, "", 0));
  entry("Chef carrying an onion", "0 0 64 64", chef(0, 0, 1, "onion", 0, "", 0));
  entry("Speech bubble = announced task", "0 -30 64 94", chef(1, 0, 1, "", 1, "get_dish", 0));
  entry("Bump = blocked by teammate", "0 0 64 64", chef(0, 0, 1, "", 0, "", 1));
  entry("Red cell = where the blocked move was headed", "0 0 64 64", g => {
    drawCell(g, " ", 0, 0, false, null);
    el("rect", {x: 2, y: 2, width: 60, height: 60, rx: 6, fill: css("bad"), "fill-opacity": .35, stroke: css("bad"), "stroke-width": 3}, g);
  });
  entry("Dotted line = announced path", "0 0 64 64", g => el("polyline", {points: "8,52 32,52 32,14 56,14", fill: "none",
        stroke: css("a"), "stroke-width": 4, "stroke-dasharray": "2 8", "stroke-linecap": "round"}, g));
  entry("Onion", "-16 -18 32 32", g => onionIcon(g, 0, 0, 1.2));
  entry("Plate", "-16 -16 32 32", g => plateIcon(g, 0, 0, 1.2));
  entry("Soup on a plate", "-16 -16 32 32", g => plateIcon(g, 0, 0, 1.2, true));
  entry("Table (items can be left here)", "0 0 64 64", cell("X"));
  entry("Onion crate", "0 0 64 64", cell("O"));
  entry("Stack of plates", "0 0 64 64", cell("D"));
  entry("Stove: ring fills while cooking", "0 0 64 64", g => {
    drawCell(g, "P", 0, 0, false, null);
    el("ellipse", {cx: 32, cy: 28, rx: 15, ry: 4.6, fill: css("soup")}, g);
    flameIcon(g, 32, 54, .7);
    el("circle", {cx: 32, cy: 32, r: 27, fill: "none", stroke: css("soup"), "stroke-width": 4, "stroke-dasharray": "100 200",
                  transform: "rotate(-90 32 32)", "stroke-linecap": "round"}, g);
  });
  entry("Serving window", "0 0 64 64", cell("S"));
  entry("Narrow corridor (one chef wide)", "0 0 64 64", g => {
    hazardPattern(g, "hzlegend");
    drawCell(g, " ", 0, 0, true, "hzlegend");
  });
}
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
  <h1>Episode replay</h1>
  <p class="sub">Same seed, same start cells, same action noise: the only difference between the two panels is the communication gate.</p>
  <div class="controls">
    <label>Layout <select id="layout"></select></label>
    <button class="primary" id="play">▶ Play</button>
    <button id="back" title="Step back (←)">◀</button>
    <button id="fwd" title="Step forward (→)">▶</button>
    <label>Speed <select id="speed"><option value="4">0.5×</option><option value="8" selected>1×</option><option value="16">2×</option><option value="40">5×</option></select></label>
    <input type="range" id="scrub" min="0" value="0">
    <span id="stepLabel"></span>
    __LEGEND_BUTTON__
  </div>
  <div class="panels">
    <div class="panel">
      <div class="panel-head"><label>Gate <select id="left" aria-label="Left panel gate"></select></label><span class="note" id="noteL"></span></div>
      <div id="pL"></div>
    </div>
    <div class="panel">
      <div class="panel-head"><label>Gate <select id="right" aria-label="Right panel gate"></select></label><span class="note" id="noteR"></span></div>
      <div id="pR"></div>
    </div>
  </div>
  __LEGEND__
</main>
<script>
const DATA = __DATA__;
__DRAW_JS__
let t = 0, timer = null, PL, PR;

function rebuild() {
  const L = DATA.layouts[$("layout").value];
  PL = buildPanel($("pL"), L, $("left").value);  PL.frames = L.runs[$("left").value];
  PR = buildPanel($("pR"), L, $("right").value); PR.frames = L.runs[$("right").value];
  const n = Math.max(PL.frames.length, PR.frames.length);
  $("scrub").max = n - 1;
  if (t > n - 1) t = 0;
  render();
}
function render() {
  drawFrame(PL, PL.frames[Math.min(t, PL.frames.length - 1)]);
  drawFrame(PR, PR.frames[Math.min(t, PR.frames.length - 1)]);
  $("scrub").value = t;
  $("stepLabel").textContent = `Step ${t} / ${$("scrub").max}`;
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
  if (on) timer = setInterval(() => {
    if (t >= +$("scrub").max) return play(false);
    t++; render();
  }, 1000 / +$("speed").value);
}

$("layout").innerHTML = Object.keys(DATA.layouts).map(l => `<option value="${l}">${prettyLayout(l)}</option>`).join("");
if (DATA.layouts.coordination_ring) $("layout").value = "coordination_ring";
setStepInterval(1000 / +$("speed").value);
setupLegend();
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
