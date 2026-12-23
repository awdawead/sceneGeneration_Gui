import csv
import json
import tempfile
import unittest
from pathlib import Path

from .data_conversion.convert_simulation import convert
from .data_conversion.simulation_grid import build_real_grid, parse_filename
from .data_conversion.simulation_result_parser import parse_result
from .domain import Domain, ROOT


class SimulationConversionV2Tests(unittest.TestCase):
    def test_real_rectangular_grid_and_filename(self):
        config = json.loads((ROOT / "assets/configs/simulation_conversion_config.json").read_text(encoding="utf8"))
        lons = [round(config["grid"]["longitude_min"] + i * (config["grid"]["longitude_max"] - config["grid"]["longitude_min"]) / 108, 8) for i in range(109)]
        lats = [round(config["grid"]["latitude_min"] + i * (config["grid"]["latitude_max"] - config["grid"]["latitude_min"]) / 107, 8) for i in range(108)]
        nodes, local_x, local_y = build_real_grid(lons, lats, config)
        self.assertEqual((len(nodes), len(local_x), len(local_y)), (11772, 109, 108))
        self.assertTrue(all(node["feasible"] for node in nodes[:109]))
        self.assertEqual(parse_filename("任意中文前缀_102.84800300_24.61401400.csv"), (102.848003, 24.614014))

    def test_result_parser_targets_and_encoding(self):
        criteria = {"time_column": "仿真时间", "target_name_column": "目标名称", "time_limit_seconds": 2100, "required_targets": ["目标_1", "目标_2"]}
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as temp:
            path = Path(temp) / "result.csv"
            path.write_text("仿真时间,目标名称\n600,目标_1\n1500,目标_2\n", encoding="utf-8-sig")
            self.assertEqual(parse_result(path, criteria)["binary_result"], 1)
            path.write_text("仿真时间,目标名称\n600,目标_1\n2200,目标_2\n", encoding="gb18030")
            self.assertEqual(parse_result(path, criteria)["binary_result"], 0)
            path.write_text("仿真时间,目标名称\n600,目标_1\n", encoding="utf-8")
            self.assertEqual(parse_result(path, criteria)["binary_result"], 0)
            path.write_text("仿真时间,目标名称\n600,目标_1\n1500,目标_2\n", encoding="gb18030")
            self.assertEqual(parse_result(path, criteria)["binary_result"], 1)

    def test_small_conversion_uses_csv_content_and_no_outer_ring(self):
        config = json.loads((ROOT / "assets/configs/simulation_conversion_config.json").read_text(encoding="utf8"))
        config["grid"].update(expected_nx=2, expected_ny=2, longitude_min=102.0, longitude_max=102.1, latitude_min=24.0, latitude_max=24.1)
        config["internal_infeasible_regions"]["circles"] = [{"name": "circle_1", "local_x_m": 99999, "local_y_m": 99999, "radius_m": 1}]
        config["simulation_csv_dir"] = "unused"
        with tempfile.TemporaryDirectory(dir=ROOT.parent) as temp:
            root = Path(temp); simulation = root / "simulation"; simulation.mkdir()
            files = {
                "任务_102.00000000_24.00000000.csv": "仿真时间,目标名称\n600,水下静目标_1\n1500,水下静目标_2\n",
                "任务_102.10000000_24.00000000.csv": "仿真时间,目标名称\n600,水下静目标_1\n2200,水下静目标_2\n",
                "任务_102.00000000_24.10000000.csv": "仿真时间,目标名称\n600,水下静目标_1\n",
                "任务_102.10000000_24.10000000.csv": "仿真时间,目标名称\n600,水下静目标_1\n1500,水下静目标_2\n",
            }
            for name, content in files.items():
                (simulation / name).write_text(content, encoding="utf-8-sig")
            config["simulation_csv_dir"] = str(simulation)
            cfg = root / "config.json"; cfg.write_text(json.dumps(config, ensure_ascii=False), encoding="utf8")
            output, report = convert(cfg, root / "output")
            self.assertTrue(report["conversion_passed"])
            self.assertEqual((report["total_nodes"], report["nx"], report["ny"]), (4, 2, 2))
            self.assertEqual((report["label_0_count"], report["label_1_count"]), (2, 2))
            self.assertEqual(json.loads((output / "decision_space_config.json").read_text(encoding="utf8"))["grid_shape"], [2, 2])
            self.assertTrue((output / "classification_details.csv").exists())
            self.assertEqual(Domain(data=output / "decision_space.csv").shape, (2, 2))

    def test_historical_proxy_still_loads(self):
        domain = Domain()
        self.assertEqual((domain.shape, len(domain.valid)), ((109, 109), 8935))


if __name__ == "__main__":
    unittest.main()
