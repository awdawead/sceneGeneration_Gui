"""Run with python -m unittest scenario_02.test_scenario_02."""

import csv
import tempfile
import unittest
from pathlib import Path
import torch
from .conversion.convert_dataset import convert
from .domain import ROOT, CONFIG, FILL, Domain, Oracle, grid, read
from .rl_boundary.environment import Environment
from .rl_boundary.search_boundary import load_weights, network, search
from .seed_filling.search import fill
from .runner import metrics


class GridTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)
        cls.model = load_weights(ROOT / read(CONFIG)["model_path"], network())

    def build(self, x, y, blocked, truth):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        folder = Path(tmp.name)
        raw = folder / "input.csv"
        with raw.open("w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["x_m", "y_m", "feasible", "success"])
            for i, a in enumerate(x):
                for j, b in enumerate(y):
                    valid = not blocked(i, j)
                    w.writerow([a, b, valid, valid and bool(truth(i, j))])
        convert(raw, folder)
        return Domain(data=folder / "decision_space.csv")

    def test_adaptation(self):
        scenarios = [
            (
                "A",
                range(-300, 301, 10),
                range(-250, 251, 5),
                lambda i, j: 15 < i < 25 and j < 65,
                lambda i, j: i > 30,
            ),
            ("B", range(13), range(-6, 9, 2), lambda i, j: False, lambda i, j: (i + j) % 2),
            (
                "C",
                range(21),
                range(17),
                lambda i, j: i == 10 or (i - 4) ** 2 + (j - 5) ** 2 < 9,
                lambda i, j: j < 6,
            ),
            ("D", range(18), range(11), lambda i, j: i + j < 5, lambda i, j: i == 7),
        ]
        for name, x, y, hole, truth in scenarios:
            with self.subTest(name=name):
                d = self.build(x, y, hole, truth)
                n = sum(not hole(i, j) for i in range(len(x)) for j in range(len(y)))
                self.assertEqual(len(d.valid), n)
                for seed in range(15):
                    env = Environment(d, seed)
                    state = env.reset()
                    self.assertEqual(state.shape, (63,))
                    for p in d.valid:
                        for k, q in env.targets(p).items():
                            self.assertIn(q, d.mask)
                            self.assertEqual(d.component[p], d.component[q])
                            if k < 4:
                                self.assertIn(q, d.graph[p])
                    b = search(env, self.model)
                    self.assertTrue(b["success"])
                    self.assertEqual(b["invalid_queries"], 0)
                    self.assertIn(b["boundary_one"]["index"], d.graph[b["boundary_zero"]["index"]])
                    for label in (0, 1):
                        f = fill(d, b, dict(read(FILL), target_label=label, max_queries=30))
                        self.assertEqual(f["actual_queries"], 30)
                        self.assertEqual(metrics(d, b, f)["valid"], n)
                        self.assertTrue(
                            all(
                                not hole(*p["index"]) and int(truth(*p["index"])) == label
                                for p in f["targets"]
                            )
                        )
                print(name, d.shape, n, len(set(d.component.values())), d.info["label_0_nodes"])

    def test_disconnected_no_boundary(self):
        d = self.build(range(5), range(4), lambda i, j: i == 2, lambda i, j: i > 2)
        b = search(Environment(d, 42), self.model)
        self.assertFalse(b["success"])
        self.assertEqual(b["actual_queries"], 16)
        with self.assertRaises(ValueError):
            d.path((0, 0), (4, 0))
        o = Oracle(d)
        with self.assertRaises(ValueError):
            o.query((2, 1), "invalid")
        self.assertFalse(o.cache)
        for _ in range(2):
            o.query((0, 0), "repeat")
        self.assertEqual((len(o.events), o.hits), (1, 1))

    def test_proxy(self):
        d = Domain()
        self.assertEqual(
            (d.shape, len(d.valid), d.info["label_0_nodes"], d.info["label_1_nodes"]),
            ((109, 109), 8935, 809, 8126),
        )
        b = search(Environment(d, 42), self.model)
        for label in (0, 1):
            f = fill(d, b, dict(read(FILL), target_label=label, max_iterations=1))
            self.assertEqual(f["actual_queries"], 1)
            self.assertEqual(f["targets"][0]["binary_result"], label)
        self.assertLessEqual(search(Environment(d, 42, budget=2), self.model)["actual_queries"], 2)
        self.assertEqual(search(Environment(d, 42, steps=0), self.model)["actual_queries"], 1)

    def test_bad_input(self):
        with tempfile.TemporaryDirectory() as td:
            f = Path(td) / "grid.csv"
            header = "scenario_id,x,y,feasible,binary_result\n"
            rows = ["2,0,0,1,1", "2,0,1,1,0", "2,1,0,1,0", "2,1,1,0,"]
            for bad in [
                rows[:-1],
                rows + rows[:1],
                rows[:2],
                rows + ["2,3,0,1,1", "2,3,1,1,1"],
                *[
                    rows[:-1] + [s]
                    for s in (
                        "2,1,1,0,0",
                        "2,1,1,0,1",
                        "2,1,1,1,nan",
                        "2,1,1,1,",
                        "2,1,1,2,0",
                        "2,nan,1,1,0",
                    )
                ],
            ]:
                f.write_text(header + "\n".join(bad))
                with self.assertRaises(ValueError):
                    grid(f)
