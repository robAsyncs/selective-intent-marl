import unittest

from pilot import HORIZON, always_send, conflict_rule, run_episode
from viewer import Viewer


class ViewerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.viewer = Viewer()

    def test_observe_tick_leaves_the_episode_unchanged(self):
        controller = self.viewer.controllers["coordination_ring"]
        ticks = []
        observed, _ = run_episode(controller, 3, conflict_rule, observe_tick=ticks.append)
        plain, _ = run_episode(controller, 3, conflict_rule)
        self.assertEqual(observed, plain)
        self.assertEqual(len(ticks), HORIZON)
        self.assertEqual(sum(tick.reward for tick in ticks), plain.team_return)
        self.assertEqual(sum(tick.message is not None for tick in ticks), plain.messages_sent)
        self.assertEqual(sum(tick.duplicate for tick in ticks), plain.duplicate_commitments)
        self.assertEqual(
            sum(cell is not None for tick in ticks for cell in tick.blocked), plain.blocked_moves
        )

    def test_frames_end_with_the_episode_totals(self):
        for layout in ("cramped_room", "coordination_ring"):
            controller = self.viewer.controllers[layout]
            metrics, _ = run_episode(controller, 2000, always_send)
            frames = self.viewer.episode(layout, "always", 2000, 0.0, 0.0)
            self.assertEqual(len(frames), HORIZON)
            self.assertEqual([frame["t"] for frame in frames], list(range(HORIZON)))
            last = frames[-1]
            self.assertEqual(
                (last["r"], last["m"], last["b"], last["d"]),
                (metrics.team_return, metrics.messages_sent, metrics.blocked_moves,
                 metrics.duplicate_commitments),
            )
            # Always-send announces the sender's intent every tick.
            self.assertTrue(all(frame["msg"] is not None for frame in frames))

    def test_silent_frames_have_no_messages(self):
        frames = self.viewer.episode("cramped_room", "silent", 0, 0.5, 0.0)
        self.assertTrue(all(frame["msg"] is None for frame in frames))
        self.assertEqual(frames[-1]["m"], 0)

    def test_layout_info_marks_pots(self):
        info = self.viewer.layout_info("coordination_ring")
        for x, y in info["pots"]:
            self.assertEqual(info["terrain"][y][x], "P")


if __name__ == "__main__":
    unittest.main()
