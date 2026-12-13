import json
import threading
import time
import urllib.request

import pytest

from visualization.live import LIVE_C, Session, serve
from visualization.visualize import record, step_and_capture
from visualization.gates import NeverGate
from visualization.kitchen import Kitchen
from visualization.team import Team


@pytest.fixture()
def server(tmp_path):
    # No trained gates in tmp_path: only never/always/heuristic are offered.
    session = Session(tmp_path, "cramped_room", "never", None, seed=0, speed=100, autostart=False, horizon=50)
    httpd = serve(session, port=0)
    threading.Thread(target=httpd.serve_forever, daemon=True).start()
    yield session, f"http://127.0.0.1:{httpd.server_address[1]}"
    httpd.shutdown()
    httpd.server_close()


def post(base, **msg):
    req = urllib.request.Request(base + "/control", data=json.dumps(msg).encode(),
                                 headers={"Content-Type": "application/json"}, method="POST")
    with urllib.request.urlopen(req, timeout=5) as r:
        return json.loads(r.read())


def read_events(base, n, timeout=10, kind=None):
    """Read from the stream until n events (of type `kind`, if given) have arrived."""
    events = []
    with urllib.request.urlopen(base + "/stream", timeout=timeout) as r:
        while sum(1 for e in events if kind is None or e["type"] == kind) < n:
            line = r.readline().decode().strip()
            if line.startswith("data: "):
                events.append(json.loads(line[6:]))
    return events


def test_frame_capture_matches_record():
    k = Kitchen("cramped_room")
    frames = record(k, NeverGate(), seed=0, steps=20)
    team = Team(k, (NeverGate(), NeverGate()), seed=0, horizon=20)
    blk = [0, 0]
    for f in frames:
        g, blk = step_and_capture(k, team, blk)
        assert g == f
    assert [f["t"] for f in frames] == list(range(20))


def test_stream_starts_with_reset_then_frames(server):
    session, base = server
    assert LIVE_C not in session.gate_names("cramped_room")
    post(base, cmd="step", n=3)
    events = read_events(base, 3, kind="frame")
    assert events[0]["type"] == "reset" and events[0]["right"] == "heuristic"
    frames = [e for e in events if e["type"] == "frame"]
    assert [f["L"]["t"] for f in frames] == [0, 1, 2]


def test_config_restarts_episode(server):
    session, base = server
    post(base, cmd="step", n=2)
    time.sleep(0.2)
    post(base, cmd="config", layout="coordination_ring", left="always", right="heuristic", seed=4)
    events = read_events(base, 1)
    assert events[0]["type"] == "reset"
    assert (events[0]["layout"], events[0]["left"], events[0]["seed"]) == ("coordination_ring", "always", 4)


def test_bad_command_is_rejected(server):
    _, base = server
    with pytest.raises(urllib.error.HTTPError) as e:
        post(base, cmd="explode")
    assert e.value.code == 400


def test_episode_ends(server):
    session, base = server
    post(base, cmd="play")
    deadline = time.time() + 10
    while not session.done and time.time() < deadline:
        time.sleep(0.05)
    assert session.done and not session.playing


def test_steps_setting_changes_episode_length(server):
    session, base = server
    post(base, cmd="config", steps=30)
    events = read_events(base, 1)
    assert events[0]["type"] == "reset" and events[0]["horizon"] == 30
    post(base, cmd="play")
    deadline = time.time() + 10
    while not session.done and time.time() < deadline:
        time.sleep(0.05)
    assert session.done and session.teams["L"].sim.t == 30


def test_intent_path_starts_at_chef_and_needs_a_message():
    k = Kitchen("coordination_ring")
    from visualization.gates import AlwaysGate
    for f in record(k, NeverGate(), seed=0, steps=30):
        assert f["ip"] == [None, None]
    seen = 0
    for f in record(k, AlwaysGate(), seed=0, steps=30):
        for i, ip in enumerate(f["ip"]):
            if ip:
                seen += 1
                assert ip["path"][0] == f["p"][i][:2]
                assert ip["task"]
    assert seen > 0


def test_pages_embed_three_and_board():
    from visualization.live import LIVE_TEMPLATE
    from visualization.visualize import DRAW_JS, render_replay
    assert "window.THREE=" in DRAW_JS and "function buildPanel" in DRAW_JS
    assert "__" not in render_replay({"seed": 0, "layouts": {}}).split("<script>")[0]
    assert "__VIEW_TOGGLE__" in LIVE_TEMPLATE
