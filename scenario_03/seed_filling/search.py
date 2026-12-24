"""Budgeted target-side region expansion for scenario 03."""

import csv
import json
from collections import Counter, defaultdict, deque
from heapq import heappop, heappush
from itertools import permutations
from pathlib import Path
from random import Random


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


# Local moves cannot change the order of three distinct position indices.
# Probe a limited number of permutations before relying on global sampling.
PERMUTATION_TRIALS = 16
GLOBAL_MISSES_PER_ORDER = 32


def _order(state):
    return tuple(sorted(range(3), key=state.__getitem__))


class _Frontier:
    """Rank unevaluated neighbors using only outcomes already paid for."""

    def __init__(self, domain, known, target):
        self.domain = domain
        self.known = known
        self.target = target
        self.adjacent = {}
        self.scores = Counter()
        self.local = set()
        self.heap = []
        self.orders_hit = set()
        self.probes = deque()
        self.trials = Counter()
        self.invalid = self.skipped = 0

    def _neighbors(self, state):
        if state not in self.adjacent:
            self.adjacent[state] = self.domain.neighbors(state)
        return self.adjacent[state]

    def _score(self, state, delta):
        if state in self.known:
            return
        self.scores[state] += delta
        if state in self.local:
            heappush(self.heap, (-self.scores[state], len(self.known), state))

    def observe(self, state):
        hit = self.known[state] == self.target
        if hit:
            self.orders_hit.add(_order(state))
            if len(self.orders_hit) < 6:
                for other in permutations(state):
                    if other in self.domain._valid_set and other not in self.known:
                        order = _order(other)
                        if order not in self.orders_hit and self.trials[order] < PERMUTATION_TRIALS:
                            self.probes.append((order, other))

        # Inverse-square weights for points one and two legal moves away.
        # Only direct neighbors of a hit enter the local search queue.
        sign = 1 if hit else -1
        adjacent = self._neighbors(state)
        if hit:
            self.invalid += 6 - len(adjacent)
        second = set()
        for other in adjacent:
            if hit:
                if other in self.known or other in self.local:
                    self.skipped += 1
                else:
                    self.local.add(other)
            self._score(other, 4 * sign)
            second.update(self._neighbors(other))
        for other in second:
            self._score(other, sign)

    def next_candidate(self):
        while self.probes:
            order, state = self.probes.popleft()
            if order not in self.orders_hit and state not in self.known and self.trials[order] < PERMUTATION_TRIALS:
                self.trials[order] += 1
                return state, "permutation"
        while self.heap:
            priority, _, state = heappop(self.heap)
            if state not in self.known and priority == -self.scores[state]:
                return state, "local"
        return None, None


def _global_probes(domain, known, random_seed):
    """Sample without replacement, rotating through feasible position orders."""
    pools = defaultdict(list)
    for state in domain.valid_states:
        if state not in known:
            pools[_order(state)].append(state)
    rng = Random(random_seed)
    for pool in pools.values():
        rng.shuffle(pool)
    while pools:
        for order, pool in list(pools.items()):
            while pool and pool[-1] in known:
                pool.pop()
            if pool:
                yield order, pool.pop()
            else:
                del pools[order]


def fill(domain, seed, *, target_label, max_queries=100, max_iterations=1000, boundary=None,
         seed_id="seed_1", random_seed=0, should_stop=None):
    if target_label not in (0, 1):
        raise ValueError("target_label 必须为0或1")
    if max_queries < 1 or max_iterations < 1:
        raise ValueError("填充调用上限和迭代上限必须为正数")
    seed = tuple(seed)
    if seed not in domain._valid_set:
        raise ValueError("输入 seed 不是合法状态")
    known = {s: label for s, label in _known_results(boundary or {}).items() if s in domain._valid_set}
    reused_queries = len(known)
    if seed not in known:
        known[seed] = domain.label(seed)
    if known[seed] != target_label:
        raise ValueError("输入 seed 的 label 不等于 target_label")

    frontier = _Frontier(domain, known, target_label)
    critical = [(seed, seed_id, 0, 1, "boundary_target_seed")]
    history = []
    for state, label in known.items():
        frontier.observe(state)
        if state != seed and label == target_label:
            critical.append((state, seed_id, len(critical), len(critical) + 1, "boundary_reuse"))

    probes = _global_probes(domain, known, random_seed)
    misses = Counter()
    total = len(domain.valid_states)
    exhaustive = max_queries >= total - reused_queries and max_iterations >= total - len(known)
    while True:
        if len(known) == total:
            reason = "exhausted"
            break
        if len(known) - reused_queries >= max_queries:
            reason = "query_limit"
            break
        if len(history) >= max_iterations:
            reason = "iteration_limit"
            break
        if should_stop is not None and should_stop():
            reason = "stopped"
            break

        state, strategy = frontier.next_candidate()
        if state is None:
            # Local exhaustion is not global convergence. A hit restarts
            # local expansion and resets the no-improvement window.
            order, state = next(probes, (None, None))
            # Each nonempty order gets one probe per pass. Revisiting an
            # order at the cap means all remaining orders finished that pass.
            if state is None or (not exhaustive and misses[order] >= GLOBAL_MISSES_PER_ORDER):
                reason = "no_improvement"
                break
            strategy = "global"

        label = domain.label(state)
        known[state] = label
        history.append({"state": list(state), "label": label, "source": "query", "strategy": strategy})
        frontier.observe(state)
        if label == target_label:
            critical.append((state, seed_id, len(critical), len(critical) + 1, strategy))
            misses.clear()
        elif strategy == "global":
            misses[_order(state)] += 1

    new_queries = len(known) - reused_queries
    return {
        "target_label": target_label,
        "seed_count": 1,
        "seed_id": seed_id,
        "critical_states": [item[0] for item in critical],
        "critical_records": critical,
        "critical_scene_count": len(critical),
        "visited_count": len(known),
        "unique_queried_states": len(known),
        "new_query_count": new_queries,
        "reused_query_count": reused_queries,
        "invalid_count": frontier.invalid,
        "skipped_count": frontier.skipped,
        "budget_reached": new_queries >= max_queries,
        "termination_reason": reason,
        "iteration_count": len(history),
        "orders_hit": len(frontier.orders_hit),
        "strategy_counts": dict(Counter(item["strategy"] for item in history)),
        "random_seed": random_seed,
        "permutation_trials_per_order": PERMUTATION_TRIALS,
        "global_misses_per_order": GLOBAL_MISSES_PER_ORDER,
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
                "label": result["target_label"], "seed_id": seed_id, "source_seed": source,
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

