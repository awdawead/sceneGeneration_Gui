"""Offscreen GUI integration tests using the actual model and temporary exports."""

import csv
import json
import os
import random
import tempfile
import time
import unittest
from unittest.mock import patch
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
from PyQt6.QtGui import QImage
from PyQt6.QtWidgets import QApplication
from app.ui.main_window import MainWindow
from .domain import CallCounts, ROOT, CONFIG, FILL, read, save
from .conversion.convert_dataset import convert
from .ui.scenario_02_page import ScenarioTwoPage
from .ui.grid_plot import BLOCKED


class GuiTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.output = Path(tmp.name) / "output"
        redirect = patch("scenario_02.ui.scenario_02_page.OUTPUT_DIR", self.output)
        redirect.start()
        self.addCleanup(redirect.stop)

    @classmethod
    def setUpClass(cls):
        cls.app = QApplication.instance() or QApplication([])

    def wait(self, page, condition=None):
        deadline = time.monotonic() + 45
        while not (condition() if condition else not page.busy):
            self.app.processEvents()
            time.sleep(0.004)
            if time.monotonic() > deadline:
                page.stop()
                self.fail("worker timeout")
        self.app.processEvents()
        self.assertNotEqual(page.reason, "error", page.logs.toPlainText())

    def test_unique_counts(self):
        for rl, fill, expected in [
            (range(10), range(10, 30), 30),
            (range(10), range(5, 25), 25),
            (range(10), range(100), 100),
            ([1, 1], [1], 1),
        ]:
            counts = CallCounts()
            for stage, visits in [(True, rl), (False, fill)]:
                for i in visits:
                    counts.add({"index": [i, 0]}, stage)
            summary = counts.summary(100)
            self.assertEqual(summary["total_unique_calls"], expected)
            self.assertEqual(summary["fill_new_calls"], expected-len(set(rl)))

    def test_full_coverage(self):
        p = ScenarioTwoPage()
        p.target.setCurrentIndex(1)
        for key in ("max_iterations", "max_no_improvement"):
            p.settings[key].setValue(20000)
        p.start("full")
        self.wait(p)
        result = read(next(self.output.iterdir()) / "result.json")
        self.assertEqual((result["rl_calls"], result["fill_calls"]), (14, 8935))
        self.assertEqual(result["fill_new_calls"], 8921)
        self.assertEqual(result["total_unique_calls"], 8935)
        self.assertEqual(len(p.found), 8126)
        self.assertEqual(p.metrics["数字试验运行次数"].text(), "8935")
        self.assertEqual(p.stats["数字试验效率提升"], "0.00%")

    def test_proxy(self):
        window = MainWindow()
        self.addCleanup(window.close)
        window.show()
        window.scene_buttons[2].click()
        p = window.scenario_two_page
        self.assertEqual(p.tabs.count(), 7)
        self.assertEqual(p.limit, 7194)
        self.assertEqual(len(p.d.valid), 8935)
        configs = [f.read_bytes() for f in (CONFIG, FILL)]
        for value in (0, 1):
            point = next(q for q in p.d.valid if p.d._labels[q] == value)
            p.pick(point)
            p.query_button.click()
            self.assertEqual(p.trials[-1]["binary_result"], value)
        p.pick((0, 0))
        p.query_button.click()
        self.assertEqual(p.trial_result.text(), "当前节点不可行")
        for invalid in ("-300", "-269.5"):
            p.inputs[0].setText(invalid)
            p.query_button.click()
        self.assertEqual(len(p.trials), 2)
        self.assertEqual(p.process.rowCount(), 0)
        p.seed_button.click()
        self.wait(p)
        self.assertEqual((len(p.rl), p.limit), (14, 200))
        self.assertFalse(self.output.exists())
        original = p.boundary
        p.settings["max_queries"].setValue(10)
        p.settings["max_iterations"].setValue(1)
        self.assertEqual(p.limit, 200)
        for label in (0, 1):
            p.target.setCurrentIndex(label)
            p.fill_button.click()
            self.wait(p)
            self.assertIs(original, p.boundary)
            self.assertEqual(p.fills[0]["binary_result"], label)
            self.assertEqual(p.plot.origin, p.plot.pair[label])
            self.assertEqual((p.limit, len(p.fills)), (201, 1))
        p.settings["fill_cap"].setValue(5)
        p.settings["max_iterations"].setValue(1000)
        p.start("fill")
        self.wait(p)
        self.assertEqual((len(p.fills), p.limit), (5, 205))
        p.settings["fill_cap"].setValue(0)
        p.settings["max_queries"].setValue(200)
        for label in (0, 1):
            p.target.setCurrentIndex(label)
            p.full_button.click()
            for i in range(7):
                p.tabs.setCurrentIndex(i)
                self.app.processEvents()
            self.wait(p)
            ref = read(ROOT / f"reports/target_{label}.json")
            saved = sorted(self.output.iterdir())
            self.assertEqual(len(saved), 4 + label)
            unique = {tuple(e["index"]) for e in p.rl + p.fills}
            calls = len(unique)
            self.assertEqual(p.stats["数字试验运行次数"], calls)
            self.assertEqual(read(saved[-1] / "result.json")["actual_queries"], calls)
            self.assertFalse(QImage(str(saved[-1] / "search.png")).isNull())
            for actual, expected in [
                (p.rl, ref["boundary"]["search_path"]),
                (p.fills, ref["filling"]["history"]),
            ]:
                self.assertEqual(
                    [(list(e["index"]), e["binary_result"], e["source"]) for e in actual],
                    [(e["index"], e["binary_result"], e["source"]) for e in expected],
                )
            m = ref["metrics"]
            self.assertEqual(len(p.found), m["discovered"])
            self.assertEqual(p.stats["数字试验效率提升"], f"{(8935-calls)/8935:.2%}")
            self.assertEqual(p.stats["目标覆盖率"], f"{m['coverage']:.2%}")
            self.assertEqual(p.stats["已发现目标场景比例"], f"{m['estimated_ratio']:.2%}")
            self.assertEqual(p.reason, ref["filling"]["termination"])
            self.assertTrue(all(p.d._labels[q] == label for q in p.found))
            with tempfile.TemporaryDirectory() as td:
                dest = p.export_to(td)
                self.assertFalse(QImage(str(dest / "search.png")).isNull())
                self.assertEqual(read(dest / "result.json")["actual_queries"], calls)
                for name, count in [
                    ("critical_scenes", len(p.found)),
                    ("process", len(p.rl)+len(p.fills)),
                    ("seeds", 3),
                ]:
                    with (dest / (name + ".csv")).open(encoding="utf-8-sig") as f:
                        rows = list(csv.reader(f))
                        self.assertEqual(len(rows), count + 1)
                        if name == "process":
                            self.assertEqual(int(rows[-1][-1]), calls)
        for sid in [3, 4, 5, 1, 2]:
            window.scene_buttons[sid].click()
            self.app.processEvents()
            self.assertEqual(window.controller.current_id, sid)
        self.assertEqual(len(p.found), 6474)
        self.assertEqual(configs, [f.read_bytes() for f in (CONFIG, FILL)])

    def test_control(self):
        p = ScenarioTwoPage()
        p.start("full")
        self.wait(p, lambda: len(p.rl) > 1)
        for stage in ("rl", "fill"):
            if stage == "fill":
                self.wait(p, lambda: len(p.fills) > 2)
            p.pause_button.click()
            until = time.monotonic() + 0.25
            n = p.process.rowCount()
            while time.monotonic() < until:
                self.app.processEvents()
                time.sleep(0.005)
            self.assertEqual(n, p.process.rowCount())
            self.assertTrue(p.busy)
            p.resume_button.click()
            self.wait(p, lambda: p.process.rowCount() > n)
        p.stop_button.click()
        self.wait(p)
        self.assertEqual(p.reason, "stopped")
        self.assertFalse(self.output.exists())
        self.assertTrue(p.fills)
        self.assertEqual(p.process.rowCount(), len(p.rl) + len(p.fills))
        p.reset_button.click()
        self.assertFalse(p.found or p.rl or p.fills or p.boundary or p.plot.path)
        self.assertEqual(p.progress.value(), 0)
        p.settings["max_iterations"].setValue(1)
        for seed in [
            1,
            7,
            next(s for s in range(2000) if random.Random(s).choice(p.d.valid) in p.d.near),
        ]:
            p.settings["seed"].setValue(seed)
            p.start("full")
            self.wait(p)
            self.assertIn(p.plot.pair[0], p.d.graph[p.plot.pair[1]])
            self.assertTrue(all(e["index"] in p.d.mask for e in p.rl + p.fills))
            self.assertEqual(p.rl[0]["index"], random.Random(seed).choice(p.d.valid))
        self.assertIn(p.rl[0]["index"], p.d.near)

    def test_domains(self):
        for x, y, hole, truth in [
            (
                range(-300, 301, 10),
                range(-250, 251, 5),
                lambda i, j: 15 < i < 25 and j < 65,
                lambda i, j: i > 30,
            ),
            (range(13), range(-6, 9, 2), lambda i, j: False, lambda i, j: (i + j) % 2),
            (
                range(21),
                range(17),
                lambda i, j: i == 10 or (i - 4) ** 2 + (j - 5) ** 2 < 9,
                lambda i, j: j < 6,
            ),
            (range(18), range(11), lambda i, j: i + j < 5, lambda i, j: i == 7),
            (range(5), range(4), lambda i, j: i == 2, lambda i, j: i > 2),
        ]:
            with tempfile.TemporaryDirectory() as td:
                folder = Path(td)
                raw = folder / "raw.csv"
                with raw.open("w", newline="") as f:
                    w = csv.writer(f)
                    w.writerow(["x_m", "y_m", "feasible", "success"])
                    for i, a in enumerate(x):
                        for j, b in enumerate(y):
                            w.writerow([a, b, not hole(i, j), not hole(i, j) and bool(truth(i, j))])
                convert(raw, folder)
                cfg = read(CONFIG)
                cfg.update(
                    decision_space_path=str(folder / "decision_space.csv"),
                    decision_space_config_path=str(folder / "decision_space_config.json"),
                )
                save(folder / "search.json", cfg)
                p = ScenarioTwoPage(folder / "search.json")
                p.resize(1300, 1000)
                p.show()
                self.app.processEvents()
                self.assertEqual(p.d.axes, [list(x), list(y)])
                for i in range(len(x)):
                    for j in range(len(y)):
                        for plot in (p.truth, p.plot):
                            self.assertEqual(
                                plot.layer.pixelColor(i, len(y) - 1 - j).name() == BLOCKED,
                                hole(i, j),
                            )
                p.pick(p.d.valid[0])
                p.query()
                self.assertEqual(p.trials[-1]["binary_result"], int(truth(*p.d.valid[0])))
                p.settings["fill_cap"].setValue(25)
                p.start("full")
                self.wait(p)
                if len(x) == 5:
                    self.assertEqual(p.reason, "no_boundary")
                    self.assertFalse(p.boundary or p.fills)
                else:
                    self.assertTrue(p.boundary)
                    self.assertEqual(len(p.fills), 25)
                    self.assertEqual(p.stats["有效节点数"], len(p.d.valid))
                    self.assertTrue(all(not hole(*q) and not truth(*q) for q in p.found))
                p.close()
