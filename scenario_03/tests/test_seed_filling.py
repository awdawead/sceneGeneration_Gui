import csv
import json
import shutil
import unittest
from pathlib import Path

from scenario_03.domain import CONFIG, ScenarioThreeDomain
from scenario_03.seed_filling.run_seed_filling import run


ROOT = Path(__file__).resolve().parents[1]
BOUNDARY = ROOT / "assets/baseline_proxy/boundary_search.json"
BOUNDARY_1 = ROOT / "assets/baseline_proxy/boundary_search_target1.json"
CONFIG_FILL = ROOT / "assets/configs/seed_filling_config.json"


class ScenarioThreeSeedFillingTests(unittest.TestCase):
    def _run(self, target, boundary):
        folder = ROOT / "tests" / f".tmp_fill_{target}"
        if folder.exists():
            shutil.rmtree(folder)
        try:
            result = run(boundary_path=boundary, config_path=CONFIG_FILL, output_dir=folder, target_label=target)
            self.assertGreater(result["critical_scene_count"], 0)
            self.assertLessEqual(result["new_query_count"], 100)
            self.assertTrue(all(len(set(state)) == 3 for state in result["critical_states"]))
            domain = ScenarioThreeDomain(CONFIG)
            self.assertTrue(all(state in domain.valid_states for state in result["critical_states"]))
            with (folder / "critical_scenarios.csv").open(encoding="utf-8-sig", newline="") as stream:
                rows = list(csv.DictReader(stream))
            self.assertTrue(rows)
            self.assertTrue(all(int(row["label"]) == target for row in rows))
            self.assertTrue({"i1", "i2", "i3", "point_id_1", "lon1", "lat1", "label", "fill_order"}.issubset(rows[0]))
            report = json.loads((folder / "seed_filling_report.json").read_text(encoding="utf-8"))
            self.assertEqual(report["target_label"], target)
            return result
        finally:
            if folder.exists():
                shutil.rmtree(folder)

    def test_target_zero(self):
        self._run(0, BOUNDARY)

    def test_target_one(self):
        self._run(1, BOUNDARY_1)

