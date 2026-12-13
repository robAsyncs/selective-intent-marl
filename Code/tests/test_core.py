import numpy as np
import pytest

from cacl.counterfactual import label
from cacl.features import path_conflicts
from cacl.gates import AlwaysGate, HeuristicGate, NeverGate
from cacl.kitchen import Kitchen
from cacl.planner import spacetime_astar, static_path
from cacl.tasks import Task, duplicates, select_task
from cacl.team import Team


@pytest.fixture(scope="module")
def cramped():
    return Kitchen("cramped_room")


@pytest.fixture(scope="module")
def forced():
    return Kitchen("forced_coordination")


def test_static_path_shortest(cramped):
    path = static_path(cramped, (1, 1), [(3, 2)])
    assert path[0] == (1, 1) and path[-1] == (3, 2) and len(path) == 4


def test_astar_avoids_teammate_cell_and_swaps(cramped):
    # Teammate walks (2,1) -> (1,1); I start at (1,1) heading to (3,1): I must not swap with it.
    mate = [(2, 1), (1, 1), (1, 1)]
    path = spacetime_astar(cramped, (1, 1), [(3, 1)], mate)
    assert path[0] == (1, 1) and path[-1] == (3, 1)
    assert not path_conflicts(path, mate, horizon=len(path))


def test_path_conflicts_detects_swap():
    assert path_conflicts([(1, 1), (2, 1)], [(2, 1), (1, 1)]) == [1]
    assert path_conflicts([(1, 1), (1, 2)], [(2, 1), (2, 2)]) == []


def test_regions_forced_coordination(forced):
    assert len(set(forced.region_of.values())) == 2
    assert forced.shared_counters((1, 1), (3, 1)) == [(2, 1), (2, 2), (2, 3)]


def test_policy_skips_task_claimed_by_teammate(cramped):
    team = Team(cramped, (NeverGate(), NeverGate()), seed=0, random_start=False)
    state = team.sim.state
    # Empty pot needs 3 onions: two agents fetching onions is not redundant.
    alone = select_task(cramped, state, 0, None)
    assert alone.kind == "get_onion"
    assert not duplicates(cramped, state, alone, Task("get_onion", (4, 1)))
    # Pot with 2 onions needs 1 more: if the teammate announces it is fetching it, pick something else.
    from overcooked_ai_py.mdp.overcooked_mdp import SoupState

    state.add_object(SoupState.get_soup((2, 0), num_onions=2, cooking_tick=-1))
    claimed = Task("get_onion", (4, 1))
    assert select_task(cramped, state, 0, None).kind == "get_onion"
    assert duplicates(cramped, state, Task("get_onion", (0, 1)), claimed)
    assert select_task(cramped, state, 0, claimed).kind != "get_onion"


def test_clone_is_deterministic(cramped):
    team = Team(cramped, (HeuristicGate(), HeuristicGate()), seed=3)
    for _ in range(30):
        team.step()
    a, b = team.clone(), team.clone()
    for _ in range(50):
        a.step()
        b.step()
    assert a.stats.as_dict() == b.stats.as_dict()
    assert a.sim.state == b.sim.state


def test_redundant_message_has_zero_benefit(cramped):
    """Under 'always', the teammate already knows my plan, so one more message changes nothing."""
    team = Team(cramped, (AlwaysGate(), AlwaysGate()), seed=1)
    for _ in range(20):
        team.step()
    from cacl.counterfactual import rollout

    # Rollouts continue with AlwaysGate, so forcing silence for one step barely matters.
    _, s = rollout(team, 0, True, 8, (AlwaysGate(), AlwaysGate()))
    _, n = rollout(team, 0, False, 8, (AlwaysGate(), AlwaysGate()))
    assert abs(s.progress - n.progress) <= 5


def test_label_shapes(cramped):
    team = Team(cramped, (NeverGate(), NeverGate()), seed=0)
    f, b = label(team, 0)
    assert f.ndim == 1 and np.isfinite(b)


def test_communication_helps_coordination_ring():
    k = Kitchen("coordination_ring")
    never = np.mean([Team(k, (NeverGate(), NeverGate()), seed=s).run()["blocked"] for s in range(3)])
    always = np.mean([Team(k, (AlwaysGate(), AlwaysGate()), seed=s).run()["blocked"] for s in range(3)])
    assert always < never
