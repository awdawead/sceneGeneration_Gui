import json
import shutil
import unittest
from pathlib import Path

from scenario_03.domain import SEARCH_CONFIG
from scenario_03.rl_boundary.environment import ScenarioThreeEnvironment
from scenario_03.rl_boundary.train_dqn import train


ROOT = Path(__file__).resolve().parents[1]


class ScenarioThreeRLTests(unittest.TestCase):
    def test_observation_actions_and_mask(self):
        env = ScenarioThreeEnvironment(seed=1)
        state = env.reset((0, 1, 2))
        self.assertEqual(len(env.get_observation(state)), 6)
        self.assertEqual(env.num_actions, 6)
        for item in env.domain.neighbor_actions(state):
            if item["valid"]:
                self.assertEqual(len(set(item["state"])), 3)

    def test_target_labels_both_supported(self):
        env0 = ScenarioThreeEnvironment(seed=1, target_label=0)
        env1 = ScenarioThreeEnvironment(seed=1, target_label=1)
        self.assertEqual(env0.target_label, 0)
        self.assertEqual(env1.target_label, 1)

    def test_minimal_scratch_training(self):
        folder = ROOT / "tests" / ".tmp_rl_training"
        if folder.exists():
            shutil.rmtree(folder)
        try:
            report = train(config=SEARCH_CONFIG, steps=8, seed=2, out=folder, name="test")
            self.assertEqual(report["state_dim"], 6)
            self.assertEqual(report["action_dim"], 6)
            self.assertTrue(Path(report["model_path"]).exists())
        finally:
            if folder.exists():
                shutil.rmtree(folder)

