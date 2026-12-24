"""Budgeted target-side region expansion for scenario 03."""

import csv
import json
from collections import deque
from pathlib import Path

from ..domain import CONFIG, ScenarioThreeDomain


def load_boundary_seed(path, target_label):
    path = Path(path)
    boundary = json.loads(path.read_text(encoding="utf-8"))
    if boundary.get("target_label") != target_label:
        raise ValueError("边界搜索结果的 target_label 与填充配置不一致")
    pair = boundary.get("boundary_pair") or {}
    target = pair.get("target_side")
    if not target or target.get("label") != target_label:
        raise ValueError("边界搜索结果缺少匹配 target_label 的 target-side seed")
    state = tuple(target["state_index"])
    return state, boundary


def _known_results(boundary):
    known = {}
    for item in boundary.get("trajectory", []):
        state = tuple(item["state_index"])
        known[state] = int(item["label"])
    pair = boundary.get("boundary_pair") or {}
    for side in (pair.get("target_side"), pair.get("opposite_side")):
        if side:
            known[tuple(side["state_index"])] = int(side["label"])
    return known


def fill(domain, seed, *, target_label, max_queries=100, max_iterations=1000, boundary=None, seed_id="seed_1"):
    if target_label not in (0, 1):
        raise ValueError("target_label 必须为0或1")
    seed = tuple(seed)
    if not domain.is_valid_state(seed) or seed not in domain._valid_set:
        raise ValueError("输入 seed 不是合法状态")
    known = _known_results(boundary or {})
    seed_reused = seed in known
    known[seed] = domain.label(seed) if not seed_reused else known[seed]
    if known[seed] != target_label:
        raise ValueError("输入 seed 的 label 不等于 target_label")

    queried = set()
    new_queries = 0 if seed_reused else 1
    reused_queries = 1 if seed_reused else 0
    visited = set()
    skipped = 0
    invalid = 0
    queue = deque([seed])
    queued = {seed}
    critical = []
    critical_set = set()
    discovered_order = 0
    history = []
    queried.add(seed)

    def accept_critical(state, source):
        nonlocal discovered_order
        if state in critical_set:
            return
        critical_set.add(state)
        discovered_order += 1
        critical.append((state, seed_id, len(critical), discovered_order, source))

    accept_critical(seed, "boundary_target_seed")
    while queue and len(critical) <= max_queries and len(history) <= max_iterations:
        center = queue.popleft()
        visited.add(center)
        neighbors = domain.neighbors(center)
        invalid += 6 - len(neighbors)
        for state in neighbors:
            if state in queried or state in visited:
                skipped += 1
                continue
            reused = state in known
            if reused:
                label = known[state]
                reused_queries += 1
            else:
                if new_queries >= max_queries:
                    return _result(target_label, seed_id, critical, visited, queried, invalid, skipped, new_queries, reused_queries, True, history)
                label = domain.label(state)
                known[state] = label
                new_queries += 1
            queried.add(state)
            history.append({"state": list(state), "label": label, "source": "reuse" if reused else "query"})
            if label == target_label:
                accept_critical(state, "seed_filling")
                if state not in queued:
                    queue.append(state)
                    queued.add(state)
            visited.add(state)
    budget_reached = new_queries >= max_queries
    return _result(target_label, seed_id, critical, visited, queried, invalid, skipped, new_queries, reused_queries, budget_reached, history)


def _result(target_label, seed_id, critical, visited, queried, invalid, skipped, new_queries, reused_queries, budget_reached, history):
    return {
        "target_label": target_label,
        "seed_count": 1,
        "seed_id": seed_id,
        "critical_states": [item[0] for item in critical],
        "critical_records": critical,
        "critical_scene_count": len(critical),
        "visited_count": len(visited),
        "unique_queried_states": len(queried),
        "new_query_count": new_queries,
        "reused_query_count": reused_queries,
        "invalid_count": invalid,
        "skipped_count": skipped,
        "budget_reached": budget_reached,
        "history": history,
    }


def write_outputs(result, domain, output_dir, *, boundary_path):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    csv_path = output_dir / "critical_scenarios.csv"
    headers = [
        "i1", "i2", "i3", "point_id_1", "lon1", "lat1", "point_id_2", "lon2", "lat2",
        "point_id_3", "lon3", "lat3", "label", "seed_id", "source_seed", "fill_order", "discovered_order",
    ]
    with csv_path.open("w", encoding="utf-8-sig", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=headers)
        writer.writeheader()
        for state, seed_id, fill_order, discovered_order, source in result["critical_records"]:
            coordinates = domain.state_to_coordinates(state)
            ids = domain.state_to_position_ids(state)
            writer.writerow({
                "i1": state[0], "i2": state[1], "i3": state[2],
                "point_id_1": ids[0], "lon1": coordinates[0], "lat1": coordinates[1],
                "point_id_2": ids[1], "lon2": coordinates[2], "lat2": coordinates[3],
                "point_id_3": ids[2], "lon3": coordinates[4], "lat3": coordinates[5],
                "label": domain.label(state), "seed_id": seed_id, "source_seed": source,
                "fill_order": fill_order, "discovered_order": discovered_order,
            })
    report = dict(result)
    report.pop("critical_records", None)
    report["critical_states"] = [list(state) for state in report["critical_states"]]
    report["boundary_search_result_path"] = str(Path(boundary_path).resolve())
    report["critical_scenarios_path"] = str(csv_path.resolve())
    report_path = output_dir / "seed_filling_report.json"
    report["report_path"] = str(report_path.resolve())
    report_path.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return csv_path, report_path

