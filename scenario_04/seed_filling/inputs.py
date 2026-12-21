import json
import hashlib
from pathlib import Path

from ..rl_boundary.environment import ROOT, BoundaryEnvironment
from ..paths import OUTPUT_ROOT, SEARCH_CONFIG, search_inputs


def read(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def select_boundary_side(record, label):
    """Keep the model trajectory intact and select the requested endpoint for filling."""
    if type(label) is not int or label not in (0, 1):
        raise ValueError("target_label must be 0 or 1")
    pair = record["boundary_pair"]
    if record["success"] and pair and record["label"] != label:
        current, other = pair["target_side"], pair["opposite_side"]
        if other["label"] != label or any(record[k] != current[k] for k in
                                          ("state_index", "label", "physical_parameters")):
            raise ValueError("Inconsistent boundary pair")
        pair = dict(pair, target_side=other, opposite_side=current)
        return dict(record, boundary_pair=pair, boundary_side=f"{label}-side",
                    state_index=other["state_index"], label=label,
                    physical_parameters=other["physical_parameters"])
    return record


def dqn_seeds(env, task, record):
    if (record["source"] != "dqn" or record["task_id"] != task
            or record["decision_space_shape"] != list(env.shape) or env.target_label != 1):
        raise ValueError("DQN task, shape or target mismatch")
    pair = record["boundary_pair"]
    if record["success"] is False:
        if pair is not None or record["is_boundary"] or record["state_index"] is not None or record["label"] is not None:
            raise ValueError("Contradictory failed DQN result")
        return []
    if record["success"] is not True or record["is_boundary"] is not True or not pair:
        raise ValueError("Malformed DQN success")
    target, other = pair["target_side"], pair["opposite_side"]
    label = record["label"]
    if type(label) is not int or label not in (0, 1):
        raise ValueError("Invalid boundary label")
    for point, expected in ((target, label), (other, 1-label)):
        state = point["state_index"]
        if (not isinstance(state, list) or not env.is_valid_state(state)
                or type(point["label"]) is not int or point["label"] != expected
                or point["physical_parameters"] != env.get_physical_values(state)):
            raise ValueError("Invalid DQN endpoint")
    if any(record[k] != target[k] for k in ("state_index", "label", "physical_parameters")):
        raise ValueError("Inconsistent target")
    seed = tuple(target["state_index"])
    if pair["is_adjacent"] is not True or tuple(other["state_index"]) not in env.get_neighbors(seed):
        raise ValueError("Endpoints not adjacent")
    # Only the target is consumed. Its real label is verified as query one.
    return [seed]


def load_inputs(config, seed_file=None):
    paths = {"config": Path(config), "search": SEARCH_CONFIG}
    upstream = search_inputs()
    paths.update(data=upstream["decision_space"],
                 space=upstream["space_config"],
                 seed=Path(seed_file) if seed_file else OUTPUT_ROOT / "boundary_seed.json")
    env = BoundaryEnvironment(paths["data"], paths["space"])
    record = read(paths["seed"])
    full_axes = [list(range(n)) for n in env.shape]
    if record.get("selected_axis_indices", full_axes) != full_axes:
        raise ValueError("此初值对应的是界面中选定的子网格，请在同一取值域下执行种子填充")
    if "data_sha256" in record and record["data_sha256"] != hashlib.sha256(paths["data"].read_bytes()).hexdigest():
        raise ValueError("评价数据已变化，请重新生成初值")
    cfg = read(paths["config"])
    record = select_boundary_side(record, cfg["target_label"])
    seeds = dqn_seeds(env, read(paths["space"])["task_id"], record)
    return env, seeds, cfg, paths, record
