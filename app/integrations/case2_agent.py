"""Scenario 1: frozen Masked DQN inference over a CSV black box."""

import hashlib
import importlib.util
import json
import sys
import time
from dataclasses import asdict
from pathlib import Path
from threading import Event
from typing import Callable

import numpy as np

from app.core.models import ExperimentConfig, SearchPoint, SeedPoint
from app.core.enums import ObjectiveDirection
from app.core.decision_grid import DecisionGrid
from app.scenarios.scenario_one import PROJECT_ROOT, load_truth


class AgentRunStopped(Exception):
    """Cooperative interruption between queries or policy decisions."""


class Case2AgentRunner:
    """Confirm one queried 0/1 neighbor pair, using the original trained agent."""

    def __init__(self) -> None:
        self.case_root = PROJECT_ROOT / "data" / "test_case_2"
        self.model_path = self.case_root / "models" / "final_model.zip"
        self.last_metadata: dict = {}

    @staticmethod
    def dependencies_available() -> tuple[bool, str]:
        missing = [
            module for module in ("torch", "gymnasium", "stable_baselines3")
            if importlib.util.find_spec(module) is None
        ]
        return not missing, "缺少依赖：" + ", ".join(missing) if missing else ""

    def run(
        self, scenario_id: int, config: ExperimentConfig,
        pause_event: Event, stop_event: Event,
        on_seed: Callable[[int, SeedPoint], None],
        on_search: Callable[[int, SearchPoint], None],
        decision_grid: DecisionGrid | None = None,
    ) -> tuple[list[SeedPoint], list[SearchPoint]]:
        if scenario_id != 1:
            raise ValueError("当前模型仅允许用于场景1")
        available, reason = self.dependencies_available()
        if not available:
            raise ModuleNotFoundError(reason)
        if not self.model_path.is_file():
            raise FileNotFoundError(f"模型不存在：{self.model_path}")
        if config.max_evaluations < 2:
            raise ValueError("查询预算至少为2")
        if config.search_iterations < 1:
            raise ValueError("最大决策次数至少为1")

        dataset = load_truth()
        grid = decision_grid or DecisionGrid.from_parameters()
        grid.require_evaluation_points(dataset.values)
        self.last_metadata = {}
        if str(self.case_root) not in sys.path:
            sys.path.insert(0, str(self.case_root))
        from uuv_boundary_localization.agents import uuv_masked_dqn as agent
        from uuv_boundary_localization.envs.uuv_map_loader import UUVMap
        from uuv_boundary_localization.envs.uuv_rl_env import UUVRLConfig, UUVRLEnv

        # Prevent an already-imported external package from silently replacing local code.
        if not Path(agent.__file__).resolve().is_relative_to(self.case_root.resolve()):
            raise RuntimeError("已加载另一位置的uuv_boundary_localization，请重启程序使用项目内代码")
        settings = dict(json.loads(
            (self.case_root / "configs" / "config.json").read_text(encoding="utf-8")
        )["environment"])
        settings.update(oracle_budget=config.max_evaluations, max_decisions=config.search_iterations)
        axis_a = np.asarray(grid.axis_a)
        axis_b = np.asarray(grid.axis_b)
        # This matrix supplies only shape/axis metadata. Labels are read solely by csv_oracle.
        map_info = UUVMap(
            np.zeros(grid.shape, dtype=np.uint8), axis_b, axis_a,
            None, 0, 0, hashlib.sha256(dataset.path.read_bytes()).hexdigest(),
        )
        started = time.perf_counter()
        events: list[SearchPoint] = []
        first_queries: dict[tuple[int, int], SearchPoint] = {}

        def wait_control() -> None:
            while pause_event.is_set():
                if stop_event.is_set():
                    raise AgentRunStopped()
                stop_event.wait(0.03)
            if stop_event.is_set():
                raise AgentRunStopped()

        def csv_oracle(position) -> int:
            row, col = position
            return dataset.query(float(axis_a[row]), float(axis_b[col]))

        def record(position, label, decision, action, kind, cache_hit) -> None:
            row, col = position
            point = SearchPoint(
                iteration=len(events) + 1, a=float(axis_a[row]), b=float(axis_b[col]),
                target_value=float(label), score=float(label if config.direction == ObjectiveDirection.MAXIMIZE else 1-label), is_critical=False,
                source="强化学习", elapsed_ms=int((time.perf_counter() - started) * 1000),
                grid_row=int(row), grid_col=int(col), decision=decision,
                action=action, kind=kind, cache_hit=cache_hit,
            )
            events.append(point)
            first_queries.setdefault((row, col), point)
            on_search(len(events), point)

        class RecordedEnv(UUVRLEnv):
            def reset(self, **kwargs):
                observation, info = super().reset(**kwargs)
                self.recorded_action = None
                record(info["position"], int(observation[2]), 0, None, "start", False)
                return observation, info

            def step(self, action):
                self.recorded_action = int(action)
                self.first_query = True
                return super().step(action)

            def _query(self, position):
                wait_control()
                before = self._queries.get_oracle_call_count()
                label = super()._query(position)
                record(
                    position, int(label), self._decisions, self.recorded_action,
                    "active" if self.first_query else "refinement",
                    before == self._queries.get_oracle_call_count(),
                )
                self.first_query = False
                return label

        raw_env = RecordedEnv(map_info, UUVRLConfig(**settings))
        raw_env._queries._oracle = csv_oracle
        env = agent.MaskedObservation(raw_env)
        seeds: list[SeedPoint] = []
        info = {}
        reason = "not_started"
        try:
            wait_control()
            model = agent.UUVMaskedDQN.load(str(self.model_path), device="cpu")
            if (model.observation_space != env.observation_space
                    or model.action_space != env.action_space
                    or env.observation_space.shape != (63,) or env.action_space.n != 9):
                raise ValueError("冻结模型与63维观测、9动作环境不兼容")
            wait_control()
            observation, info = env.reset(seed=config.random_seed)
            while True:
                wait_control()
                mask = np.asarray(info["action_mask"], dtype=bool)
                if not np.isfinite(observation).all() or not np.array_equal(observation[-9:], mask):
                    raise RuntimeError("观测或动作Mask不一致")
                action, _ = model.predict(observation, deterministic=True)
                action = int(action)
                if not 0 <= action < 9 or not mask[action]:
                    raise RuntimeError(f"冻结智能体选择了非法动作：{action}")
                observation, _, terminated, truncated, info = env.step(action)
                if info["invalid_action"]:
                    raise RuntimeError("环境拒绝了智能体动作")
                if terminated or truncated:
                    reason = info["termination_reason"]
                    break
        except AgentRunStopped:
            reason = "stopped"
        finally:
            env.close()

        if reason == "boundary_found":
            zero, one = (tuple(position) for position in info["boundary"])
            if sum(abs(a - b) for a, b in zip(zero, one)) != 1:
                raise RuntimeError("种子点不是四邻域相邻点")
            for position, label in ((zero, 0), (one, 1)):
                queried = first_queries.get(position)
                if queried is None or int(queried.target_value) != label:
                    raise RuntimeError("种子点缺少实际0/1查询记录")
                queried.confirmed_seed = True
                seed = SeedPoint(
                    queried.a, queried.b, float(label), iteration=queried.iteration,
                    grid_row=position[0], grid_col=position[1],
                )
                seeds.append(seed)
                on_seed(len(seeds), seed)

        oracle_calls = raw_env._queries.get_oracle_call_count()
        if oracle_calls != len(first_queries) or oracle_calls > config.max_evaluations:
            raise RuntimeError("CSV查询记录与Oracle预算计数不一致")
        self.last_metadata = {
            "scenario_id": 1, "algorithm": "UUVMaskedDQN", "mode": "frozen_inference",
            "model_path": str(self.model_path),
            "model_sha256": hashlib.sha256(self.model_path.read_bytes()).hexdigest(),
            "algorithm_source": str(Path(agent.__file__).resolve()),
            "csv_path": str(dataset.path), "csv_sha256": map_info.sha256,
            "truth_labels": "two_connected_regions", "grid_shape": list(grid.shape),
            "decision_grid": grid.parameters,
            "objective_direction": config.direction.value,
            "axis_mapping": {"a": "release_time_list (row)", "b": "speed_list (col)"},
            "random_seed": config.random_seed,
            "termination_reason": reason, "success": reason == "boundary_found",
            "oracle_calls": oracle_calls, "query_requests": len(events),
            "decision_count": raw_env._decisions if events else 0,
            "oracle_budget": config.max_evaluations,
            "max_decisions": config.search_iterations, "environment": settings,
            "confirmed_seeds": [asdict(seed) for seed in seeds],
            "seed_rule": "first actually queried four-neighbor zero/one pair",
            "optimization_executed": False,
        }
        return seeds, events
