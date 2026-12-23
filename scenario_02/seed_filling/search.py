"""Keep filling visits independent while reusing known RL results."""

import random
from collections import deque
from ..domain import Oracle


def fill(d, boundary, cfg, *, checkpoint=None, progress=None):
    target = cfg["target_label"]
    rounds = cfg["max_iterations"]
    patience = cfg["max_no_improvement"]
    local = cfg["local_candidates_per_iteration"]
    global_n = cfg["global_samples_per_iteration"]
    cap = cfg["max_queries"]
    if type(target) != int or target not in (0, 1):
        raise ValueError("目标必须为 0 或 1")
    if any(type(v) != int or v < 1 for v in (rounds, patience, local, global_n)):
        raise ValueError("轮数、停滞上限、局部和全局数量须为正整数")
    if cap is not None and (type(cap) != int or cap < 1):
        raise ValueError("预算须能复验初值")
    if not boundary["success"] or boundary["data_sha256"] != d.sha:
        raise ValueError("缺少当前数据的有效边界")
    pair = [tuple(boundary[k]["index"]) for k in ("boundary_zero", "boundary_one")]
    if pair[1] not in d.graph.get(pair[0], ()):
        raise ValueError("边界必须四邻域相邻")
    n = len(d.valid)
    limit = min(n, cap or n)
    # Preloading oracle.cache would alter candidate selection and stopping.
    known = {tuple(e["index"]): e["binary_result"] for e in boundary.get("search_path", [])}
    oracle = Oracle(d)
    pool = list(d.valid)
    random.Random(cfg["random_seed"]).shuffle(pool)
    found, queued = set(), set()
    frontier = deque()

    def evaluate(p, source):
        if checkpoint:
            checkpoint()
        label = oracle.query(p, source, known=known)
        if progress:
            progress("fill", oracle.events[-1], iteration)
        if label == target:
            found.add(p)
            for q in d.graph[p]:
                if q not in queued and q not in oracle.cache:
                    frontier.append(q)
                    queued.add(q)

    iteration, misses = 1, 0
    evaluate(pair[target], "initial")
    if not found:
        raise ValueError("目标侧初值复验失败")
    while True:
        if len(oracle.cache) >= limit:
            stop = "all_feasible" if limit == n else "max_queries"
            break
        if iteration >= rounds or misses >= patience:
            stop = "max_iterations" if iteration >= rounds else "max_no_improvement"
            break
        iteration += 1
        before = len(found)
        for source, amount in [("local", local), ("global", global_n)]:
            for _ in range(amount):
                if len(oracle.cache) >= limit:
                    break
                candidates = frontier if source == "local" else pool
                while candidates:
                    p = candidates.popleft() if source == "local" else candidates.pop()
                    if p not in oracle.cache:
                        evaluate(p, source)
                        break
        misses = misses + 1 if len(found) == before else 0
    return dict(
        target_label=target,
        actual_queries=len(oracle.cache),
        fill_new_calls=len(oracle.cache.keys() - known.keys()),
        iterations=iteration,
        termination=stop,
        invalid_queries=oracle.invalid,
        history=oracle.events,
        targets=[d.node(p, target) for p in sorted(found)],
    )
