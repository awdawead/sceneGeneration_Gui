"""GUI adaptation of the supplied run_speed_release_seed_filling.py.

Retains sorted critical centers, four-neighbor order, three local candidates,
one random-unseen candidate and numpy RandomState selection. File I/O and
plotting are handled by the application's export service. The original source
is preserved in data/seed_filling/reference/ for comparison.
"""

import hashlib
import time
from collections.abc import Callable
from threading import Event

import numpy as np

from app.core.models import ExperimentConfig, SearchPoint, SeedPoint
from app.core.enums import ObjectiveDirection
from app.core.decision_grid import DecisionGrid
from app.integrations.case2_agent import AgentRunStopped
from app.scenarios.scenario_one import dataset_grid, load_truth


class SeedFillingRunner:
    """Run the supplied binary filling strategy on the project's decision grid."""

    def __init__(self) -> None:
        self.last_metadata: dict = {}
        self.initial_seed: SeedPoint | None = None

    def run(
        self, config: ExperimentConfig, seeds: list[SeedPoint],
        pause: Event, stop: Event, on_progress: Callable[[int, SearchPoint], None],
        expected_truth_sha256: str | None = None,
        decision_grid: DecisionGrid | None = None,
        allow_random_initial: bool = False,
    ) -> list[SearchPoint]:
        if config.filling_max_iterations < 1 or config.filling_max_no_improvement < 1:
            raise ValueError("迭代上限和连续无新增上限必须为正整数")
        dataset = load_truth()
        grid = decision_grid or dataset_grid(dataset)
        grid.require_evaluation_points(dataset.values)
        digest = hashlib.sha256(dataset.path.read_bytes()).hexdigest()
        if expected_truth_sha256 and digest != expected_truth_sha256:
            raise ValueError("评价数据已发生变化，请重新确认初始种子")
        target_label = 1 if config.direction == ObjectiveDirection.MAXIMIZE else 0
        self.initial_seed = None
        rng = np.random.RandomState(config.random_seed)
        rows, cols = grid.shape
        seed = next((point for point in seeds if point.confirmed and point.score == target_label
                     and point.source == "reinforcement_learning"), None)
        random_initial = seed is None and allow_random_initial
        if random_initial:
            row, col = divmod(int(rng.randint(rows * cols)), cols)
            # Sample coordinates without querying or pre-filtering their labels.
            seed = SeedPoint(grid.axis_a[row], grid.axis_b[col], 0, confirmed=False,
                             grid_row=row, grid_col=col, source="random_grid")
        if seed is None:
            raise ValueError(f"请先通过强化学习确认标签{target_label}的初始种子")
        if not (0 <= seed.grid_row < rows and 0 <= seed.grid_col < cols):
            raise ValueError("初始种子不在当前决策网格中")
        if (seed.a, seed.b) != (grid.axis_a[seed.grid_row], grid.axis_b[seed.grid_col]):
            raise ValueError("初始种子坐标与网格索引不一致")

        evaluated, critical, targets, history = set(), set(), set(), []
        started = time.perf_counter()
        total = rows * cols
        rounds = 0
        no_improvement = 0
        termination = None

        def control():
            while pause.is_set():
                if stop.is_set():
                    raise AgentRunStopped()
                stop.wait(0.03)
            if stop.is_set():
                raise AgentRunStopped()

        def neighbors(value):
            row, col = divmod(value, cols)
            for dr, dc in ((0, 1), (0, -1), (1, 0), (-1, 0)):
                nr, nc = row + dr, col + dc
                if 0 <= nr < rows and 0 <= nc < cols:
                    yield nr * cols + nc

        def random_unseen():
            candidates = [value for value in range(total) if value not in evaluated]
            return None if not candidates else candidates[int(rng.randint(len(candidates)))]

        def evaluate(value, round_number, source):
            control()
            row, col = divmod(value, cols)
            a, b = grid.axis_a[row], grid.axis_b[col]
            label = dataset.query(a, b)
            evaluated.add(value)
            if label == 1:
                critical.add(value)
            if label == target_label:
                targets.add(value)
            point = SearchPoint(
                len(history) + 1, a, b, float(label), float(label if target_label == 1 else 1-label), label == 1,
                source="种子填充", elapsed_ms=int((time.perf_counter() - started) * 1000),
                grid_row=row, grid_col=col, decision=round_number,
                kind=source, stage="seed_filling",
            )
            history.append(point)
            on_progress(round_number, point)

        try:
            control()
            evaluate(seed.grid_row * cols + seed.grid_col, 0, "random_initial" if random_initial else "initial_seed")
            if not random_initial and history[-1].target_value != target_label:
                raise ValueError("初始种子复验失败，请重新执行种子确认")
            if random_initial:
                seed.score = history[-1].target_value
                seed.confirmed = True
                seed.iteration = history[-1].iteration
            self.initial_seed = seed
            rounds = 1
            no_improvement = 0 if history[-1].target_value == target_label else 1
            while rounds < config.filling_max_iterations and len(evaluated) < total:
                control()
                candidates = []
                for center in sorted(targets):
                    for candidate in neighbors(center):
                        if candidate not in evaluated and candidate not in candidates:
                            candidates.append(candidate)
                        if len(candidates) == 3:
                            break
                    if len(candidates) == 3:
                        break
                local_count = len(candidates)
                random_candidate = random_unseen()
                if random_candidate is not None and random_candidate not in candidates:
                    candidates.append(random_candidate)
                if not candidates:
                    termination = "all_cells_evaluated"
                    break
                rounds += 1
                previous_target_count = len(targets)
                for offset, candidate in enumerate(candidates[:4]):
                    # Unlike the CLI's offset<3 label, record the true origin
                    # when a round has fewer than three local candidates.
                    evaluate(candidate, rounds, "local_expansion" if offset < local_count else "global_random")
                no_improvement = no_improvement + 1 if len(targets) == previous_target_count else 0
                if no_improvement >= config.filling_max_no_improvement:
                    termination = "max_no_improvement"
                    break
            if termination is None:
                termination = "all_cells_evaluated" if len(evaluated) == total else "max_iterations"
        except AgentRunStopped:
            termination = "stopped"

        if stop.is_set():
            termination = "stopped"

        self.last_metadata = {
            "algorithm": "Seed Filling", "scenario_id": 1,
            "source": "run_speed_release_seed_filling.py",
            "csv_sha256": digest, "random_seed": config.random_seed,
            "decision_grid": grid.parameters,
            "initial_seed": [seed.grid_row, seed.grid_col],
            "initial_seed_source": "random_grid" if random_initial else "reinforcement_learning",
            "initial_seed_value": self.initial_seed.score if self.initial_seed else None,
            "objective_direction": config.direction.value, "target_label": target_label,
            "target_scene_count": len(targets),
            "termination_reason": termination, "iterations": rounds,
            "max_iterations": config.filling_max_iterations,
            "max_no_improvement": config.filling_max_no_improvement,
            "evaluated_scene_count": len(evaluated), "critical_scene_count": len(critical),
            "total_scene_count": total, "coverage": len(evaluated) / total,
            "critical_scene_probability": len(critical) / total,
            "critical_rule": "binary_result == 1 (supplied filling algorithm)",
            "probability_note": "found label-1 scenes / total grid; unknown scenes are not classified",
        }
        return history
