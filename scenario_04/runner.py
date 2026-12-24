"""Scenario 4 service API. No dependency on Qt or scenario 1's a/b models."""
from datetime import datetime
import csv
import hashlib
import json
from pathlib import Path
from time import perf_counter
from uuid import uuid4

from .paths import ASSET_ROOT, FILLING_CONFIG, OUTPUT_ROOT, SEARCH_CONFIG, search_inputs
from app.services.scenario_labels import scenario_name
from .domain import DecisionDomainEnvironment
from .rl_boundary.search_boundary import find_boundary
from .seed_filling.inputs import dqn_seeds, read, select_boundary_side
from .seed_filling.run_seed_filling import write_results
from .seed_filling.search import search


class ScenarioFourRunner:
    scenario_id = 4

    def __init__(self, search_config=None, filling_config=None):
        self.search_config = Path(search_config) if search_config else SEARCH_CONFIG
        self.filling_config = Path(filling_config) if filling_config else FILLING_CONFIG

    def _inputs(self):
        return {
            "search_config": self.search_config,
            "filling_config": self.filling_config,
            **search_inputs(self.search_config),
        }

    def describe(self):
        paths = self._inputs()
        space = read(paths["space_config"])
        return dict(scenario_id=4, name=scenario_name(4), task_id=space["task_id"],
                    dimension=space["dimension"], shape=space["shape"],
                    variables=space["variables"], target_label=space["target_label"],
                    frontend_connected=True)

    def evaluate_point(self, state, *, domain=None):
        """Read one grid point's result using the active evaluation dataset."""
        paths = self._inputs()
        env = DecisionDomainEnvironment(paths["decision_space"], paths["space_config"], domain=domain)
        state = tuple(state)
        if not env.is_valid_state(state):
            raise ValueError("该节点在当前取值域中没有可用的评价结果")
        return dict(state=state, physical_parameters=env.get_physical_values(state),
                    label=env.get_label(state))

    def run(self, mode="full", *, seed_file=None, random_seed=None, max_steps=None,
            filling_overrides=None, export=True, output_root=None, domain=None,
            boundary_record=None, checkpoint=None, progress=None):
        """Run seed/full/fill; fill requires a previously exported boundary record.

        DQN steps count policy moves. A completed search without a boundary
        can start filling from a randomly sampled feasible node.
        """
        if mode not in ("seed", "full", "fill"):
            raise ValueError("mode must be seed, full or fill")
        if mode == "fill" and seed_file is None and boundary_record is None:
            raise ValueError("fill requires seed_file")
        if mode != "fill" and seed_file is not None:
            raise ValueError("seed_file is only used in fill mode")
        if boundary_record is not None and (mode != "fill" or seed_file is not None):
            raise ValueError("boundary_record is only used in fill mode without seed_file")
        paths = self._inputs()
        if seed_file is not None:
            paths["seed_file"] = Path(seed_file)
        provenance = {key: dict(path=str(path.resolve()),
                               sha256=hashlib.sha256(path.read_bytes()).hexdigest())
                      for key, path in paths.items()}
        started = datetime.now().astimezone()
        clock = perf_counter()
        env = DecisionDomainEnvironment(paths["decision_space"], paths["space_config"], domain=domain,
                                       seed=random_seed if random_seed is not None else read(self.search_config)["search"]["seed"])
        reads, seen = [], {}
        current_step = 0
        get_label = env.get_label

        def tracking_progress(kind, value):
            nonlocal current_step
            if kind == "seed_step":
                current_step = value["step"]
            if progress:
                progress(kind, value)

        def recorded_label(state):
            state = tuple(state)
            cached = state in seen
            value = seen[state] if cached else get_label(state)
            point = dict(query=len(reads)+1, state=tuple(state), label=value, cache_hit=tuple(state) in seen,
                         step=current_step, actual_query=not cached,
                         physical_parameters=env.get_physical_values(state))
            seen[state] = value
            reads.append(point)
            if progress:
                progress("seed_query", point)
            return value

        if mode != "fill":
            env.get_label = recorded_label
        boundary = ((boundary_record if boundary_record is not None else read(seed_file)) if mode == "fill" else find_boundary(
            config=self.search_config, model=paths["model"],
            seed=random_seed, max_steps=max_steps, environment=env, checkpoint=checkpoint, progress=tracking_progress))
        if mode != "fill":
            boundary["label_reads"] = reads
            boundary["unique_label_count"] = len(seen)
            boundary["data_sha256"] = provenance["decision_space"]["sha256"]
        full_axes = [list(range(n)) for n in env.shape]
        if boundary.get("selected_axis_indices", full_axes) != env.selected_axes:
            raise ValueError("取值域已变化，请重新生成初值")
        if boundary.get("data_sha256", provenance["decision_space"]["sha256"]) != provenance["decision_space"]["sha256"]:
            raise ValueError("评价数据已变化，请重新生成初值")
        config = read(self.filling_config)
        overrides = dict(filling_overrides or {})
        if mode == "fill" and boundary.get("success"):
            overrides.setdefault("target_label", boundary["label"])
        target = overrides.get("target_label", config["target_label"])
        boundary = select_boundary_side(boundary, target)
        if progress:
            progress("seed_complete", boundary)
        filling, history, effective = None, [], None
        if mode in ("full", "fill") and boundary.get("termination_reason") != "stopped":
            env = DecisionDomainEnvironment(paths["decision_space"], paths["space_config"], domain=domain)
            seeds = dqn_seeds(env, read(paths["space_config"])["task_id"], boundary)
            effective = config
            if set(overrides) - set(effective):
                raise ValueError("Unknown filling configuration fields")
            effective.update(overrides)
            if random_seed is not None:
                effective["random_seed"] = random_seed
            if progress:
                progress("fill_start", {})
            filling, history = search(env, seeds, effective, origin="dqn", checkpoint=checkpoint,
                                      allow_random_initial=boundary["success"] is False,
                                      on_query=(lambda p: progress("fill_query", p)) if progress else None)
        metadata = dict(scenario_id=4, mode=mode, inputs=provenance,
                        started_at=started.isoformat(), elapsed_s=perf_counter()-clock,
                        effective_filling_config=effective,
                        dqn_steps_meaning="policy movements, not label queries",
                        no_boundary_behavior="random_grid_seed",
                        domain=domain, selected_axis_indices=env.selected_axes,
                        selected_shape=list(map(len, env.selected_axes)),
                        target_label=target, label_meaning=f"source success flag; target label {target}")
        result = dict(scenario_id=4, boundary=boundary, filling=filling,
                      filling_history=history, metadata=metadata, output_directory=None)
        if export:
            parent = Path(output_root) if output_root else OUTPUT_ROOT
            folder = parent / f"run_{started:%Y%m%d_%H%M%S}_{uuid4().hex[:8]}"
            # Avoid writing runtime output into model/data/config resources.
            if folder.resolve().is_relative_to(ASSET_ROOT.resolve()):
                raise ValueError("输出目录须在场景4资产目录之外")
            folder.mkdir(parents=True, exist_ok=False)
            for name, obj in (("boundary_seed.json", boundary), ("run_metadata.json", metadata)):
                (folder / name).write_text(json.dumps(obj, ensure_ascii=False, indent=2,
                                                     allow_nan=False) + "\n", encoding="utf8")
            # Preserve the filling-only CSV and also export the union of both search stages.
            columns = [v["source_column"] for v in env.variables]
            indices = [f"i{i+1}" for i in range(env.dimension)]
            with (folder / "critical_scenes.csv").open("x", encoding="utf-8-sig", newline="") as file:
                writer = csv.DictWriter(file, fieldnames=[*indices, *columns, "label"])
                writer.writeheader()
                written = set()
                for events in (boundary.get("label_reads", []), history):
                    for event in events:
                        state = tuple(event["state"])
                        if event["label"] == target and state not in written:
                            written.add(state)
                            writer.writerow({**dict(zip(indices, state)), **env.get_physical_values(state),
                                             "label": target})
            if filling is not None:
                write_results(folder / "filling", env, filling, history, metadata)
            result["output_directory"] = str(folder.resolve())
        return result
