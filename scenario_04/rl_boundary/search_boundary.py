"""Single greedy search. No training or reference boundary data required."""
import argparse
import hashlib
import json
from pathlib import Path

import torch
from ..paths import BASELINE_DIR, OUTPUT_ROOT, SEARCH_CONFIG, TRAINING_MODELS_DIR, search_inputs

if __package__:
    from .environment import ROOT, BoundaryEnvironment
    from .dqn_agent import choose, network
else:
    from environment import ROOT, BoundaryEnvironment
    from dqn_agent import choose, network

BASE = BASELINE_DIR


def boundary_pair(env, state, result):
    opposite = sorted(n for n in env.get_neighbors(state)
                      if env.get_label(n) != env.target_label)
    if not opposite:
        raise RuntimeError("Boundary definition and neighbor interface disagree: no opposite neighbor")
    neighbor = opposite[0]
    delta = [abs(a - b) for a, b in zip(state, neighbor)]
    adjacent = (len(neighbor) == len(state) == env.dimension
                and sum(d != 0 for d in delta) == 1 and neighbor in env.get_neighbors(state))
    if not adjacent:
        raise RuntimeError("Opposite neighbor is not one orthogonal step away")
    axis = next(i for i, d in enumerate(delta) if d)
    return {
        "target_side": {k: result[k] for k in ("label", "state_index", "physical_parameters")},
        "opposite_side": {"label": env.get_label(neighbor), "state_index": list(neighbor),
                          "physical_parameters": env.get_physical_values(neighbor)},
        "is_adjacent": adjacent,
        "different_dimension": axis,
        "different_variable": env.variables[axis]["source_column"],
        "opposite_neighbor_count": len(opposite),
    }


def resolve_target_boundary(env, state):
    state = tuple(state)
    current_label = env.get_label(state)

    for neighbor in env.get_neighbors(state):
        neighbor = tuple(neighbor)
        neighbor_label = env.get_label(neighbor)

        if current_label == env.target_label and neighbor_label != env.target_label:
            return state

        if current_label != env.target_label and neighbor_label == env.target_label:
            return neighbor

    return None


def find_boundary(*, config=None, model=None, max_steps=None, seed=None, start_state=None,
                  environment=None, checkpoint=None, progress=None):
    """Run the delivered greedy policy without writing files or changing global imports."""
    from types import SimpleNamespace

    def invalid(message):
        raise ValueError(message)

    args = SimpleNamespace(config=Path(config) if config else SEARCH_CONFIG,
                           model=Path(model) if model else None,
                           max_steps=max_steps, seed=seed, start_state=start_state)
    cfg = json.loads(args.config.read_text("utf-8-sig"))
    search = cfg.get("search", {})
    if "target_label" in search or "target_label" in cfg:
        invalid("Set target_label only in the decision space configuration")
    paths = search_inputs(args.config)
    data, metadata = paths["decision_space"], paths["space_config"]
    args.model = args.model or paths["model"]
    if args.seed is None:
        args.seed = search.get("seed", 42)
    if type(args.seed) is not int:
        invalid("seed must be an integer")
    if args.max_steps is None:
        args.max_steps = search.get("max_steps")
    if args.start_state is None:
        mode = search.get("start_mode", "random")
        if mode == "fixed":
            args.start_state = search.get("start_state")
            if not isinstance(args.start_state, list) or not args.start_state or any(
                    type(i) is not int for i in args.start_state):
                invalid("fixed mode requires an integer list in search.start_state")
        elif mode != "random":
            invalid("start_mode must be random or fixed")
    summary = json.loads((BASE / "baseline_summary.json").read_text("utf8"))
    digest = hashlib.sha256(args.model.read_bytes()).hexdigest()
    if digest == summary["sha256"][summary["model_file"]]:
        version = summary["model_version"]
    elif args.model.resolve() == (BASE / summary["model_file"]).resolve():
        raise ValueError("Baseline model SHA256 mismatch")
    else:
        version = "sha256:" + digest

    saved = torch.load(args.model, map_location="cpu", weights_only=True)
    space = json.loads(metadata.read_text("utf8"))
    env = environment or BoundaryEnvironment(data, metadata, seed=args.seed)
    old = saved["decision_space_config"]
    if (old["task_id"] != space["task_id"] or old["target_label"] != env.target_label
            or saved["state_dim"] != env.dimension or saved["action_dim"] != env.num_actions
            or [v["source_column"] for v in old["variables"]] != [v["source_column"] for v in env.variables]):
        raise ValueError("Incompatible task, dimensions, target or variable order")
    limit = args.max_steps if args.max_steps is not None else saved["config"]["max_steps_per_episode"]
    if type(limit) is not int or limit < 0:
        invalid("max_steps must be a nonnegative integer")
    start = tuple(args.start_state) if args.start_state else env.reset()
    if not env.is_valid_state(start):
        invalid("Invalid start index")
    model = network(env.dimension, env.num_actions, saved["config"]["hidden_layers"])
    model.load_state_dict(saved["online"])
    model.eval()
    state, steps = start, 0
    trajectory = [start]
    stopped = False
    target_state = None
    if progress:
        progress("seed_step", dict(step=0, state=start, physical_parameters=env.get_physical_values(start)))
    while steps < limit:
        if checkpoint and not checkpoint():
            stopped = True
            break
        target_state = resolve_target_boundary(env, state)
        if target_state is not None:
            break
        action = choose(env, state, model, 0, "cpu")
        if action is None:
            break
        state = env.next_state(state, action)
        trajectory.append(state)
        steps += 1
        if progress:
            progress("seed_step", dict(step=steps, state=state, action=action,
                                       physical_parameters=env.get_physical_values(state)))
    if checkpoint and not checkpoint():
        stopped = True
    if not stopped and target_state is None:
        target_state = resolve_target_boundary(env, state)
    success = not stopped and target_state is not None
    result = dict(task_id=space["task_id"], model_version=version, success=success,
                  steps=steps, label=env.get_label(target_state) if success else None,
                  is_boundary=success, boundary_side=f"{env.target_label}-side" if success else None,
                  state_index=list(target_state) if success else None,
                  physical_parameters=env.get_physical_values(target_state) if success else None,
                  start_state_index=list(start), decision_space_shape=list(env.shape), source="dqn")
    result["boundary_pair"] = boundary_pair(env, target_state, result) if success else None
    result["trajectory"] = trajectory
    result["data_sha256"] = hashlib.sha256(data.read_bytes()).hexdigest()
    result["selected_axis_indices"] = getattr(env, "selected_axes", [list(range(n)) for n in env.shape])
    result["termination_reason"] = "stopped" if stopped else "boundary_found" if success else "no_boundary"
    result["search_summary"] = dict(
        steps_used=steps, max_steps=limit, budget_usage_ratio=steps / limit if limit else None,
        visited_state_count=len(trajectory), unique_visited_state_count=len(set(trajectory)))
    return result


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=SEARCH_CONFIG)
    parser.add_argument("--model", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--max-steps", type=int)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--start-state", type=int, nargs="+")
    args = parser.parse_args(argv)
    output = (args.output or OUTPUT_ROOT / "boundary_seed.json").resolve()
    protected = (ROOT / "configs", ROOT / "data", TRAINING_MODELS_DIR, BASELINE_DIR)
    if output.suffix.lower() != ".json" or any(p.resolve() in output.parents for p in protected):
        parser.error("Use a JSON output outside the input and snapshot directories")
    inputs = search_inputs(args.config)
    if output in {p.resolve() for p in (args.config, args.model, *inputs.values()) if p is not None}:
        parser.error("Output must not overwrite an input")
    result = find_boundary(config=args.config, model=args.model, max_steps=args.max_steps,
                           seed=args.seed, start_state=args.start_state)
    output.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False)
    output.write_text(payload + "\n", encoding="utf8")
    print(payload)


if __name__ == "__main__":
    main()
