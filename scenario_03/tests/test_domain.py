import csv
import json
import unittest
from pathlib import Path

from scenario_03.domain import CONFIG, ScenarioThreeDomain
from scenario_03.data_conversion.position_catalog import load_catalog


ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data/proxy"


class ScenarioThreeDomainTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.domain = ScenarioThreeDomain()

    def test_catalog_and_counts(self):
        self.assertEqual(len(load_catalog(DATA / "position_catalog.csv")), 32)
        self.assertEqual(len(self.domain.valid_states), 29760)
        self.assertEqual(len(self.domain.state_labels), 29760)
        self.assertEqual(sum(value == 0 for value in self.domain.state_labels.values()), 25712)
        self.assertEqual(sum(value == 1 for value in self.domain.state_labels.values()), 4048)

    def test_complete_decision_space_and_overlap(self):
        with (DATA / "decision_space.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        self.assertEqual(len(rows), 32768)
        self.assertEqual(sum(row["is_valid"] == "1" for row in rows), 29760)
        self.assertEqual(sum(row["is_valid"] == "0" for row in rows), 3008)
        for row in rows:
            ids = (row["point_id_1"], row["point_id_2"], row["point_id_3"])
            if row["is_valid"] == "0":
                self.assertLess(len(set(ids)), 3)
                self.assertEqual(row["label"], "")

    def test_mapping_and_illegal_label(self):
        state = (0, 1, 2)
        coordinates = self.domain.state_to_coordinates(state)
        self.assertEqual(self.domain.state_from_coordinates(coordinates), state)
        self.assertEqual(self.domain.state_from_position_ids(self.domain.state_to_position_ids(state)), state)
        self.assertIn(self.domain.label(state), (0, 1))
        with self.assertRaises(ValueError):
            self.domain.label((0, 0, 1))

    def test_neighbors_do_not_overlap_and_boundaries_are_invalid(self):
        state = (0, 1, 2)
        actions = self.domain.neighbor_actions(state)
        self.assertEqual(len(actions), 6)
        self.assertFalse(actions[0]["valid"])
        self.assertTrue(all(item["state"] is None or len(set(item["state"])) == 3 for item in actions))
        last = (31, 30, 29)
        self.assertFalse(self.domain.neighbor_actions(last)[1]["valid"])

    def test_config_reload(self):
        config = json.loads(CONFIG.read_text(encoding="utf-8"))
        self.assertEqual(config["dimension"], 6)
        self.assertEqual(config["num_searchers"], 3)
        self.assertEqual(config["num_positions"], 32)

