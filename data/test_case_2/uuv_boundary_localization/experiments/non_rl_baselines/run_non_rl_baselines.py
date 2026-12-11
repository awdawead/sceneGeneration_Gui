"""Run three query-only UUV search baselines on a shared set of starts."""

import argparse
import csv
from datetime import datetime
from itertools import chain, product
import json
from pathlib import Path
import random
from statistics import mean, median
from typing import Iterator
from uuid import uuid4

import numpy as np

from ...envs.uuv_map_loader import DEFAULT_MAP, load_uuv_map
from ...envs.uuv_query_env import Position, UUVQueryEnv


OUTPUT_ROOT = DEFAULT_MAP.parents[2] / "outputs" / "non_rl_baselines"
METHOD_IDS = {"random_walk": 1, "global_random_local": 2, "coarse_to_fine": 3}
COARSE_STRIDE = (128, 16)


def neighbors(position: Position, shape: Position) -> list[Position]:
    row, col = position
    return [
        (r, c) for r, c in ((row - 1, col), (row + 1, col), (row, col - 1), (row, col + 1))
        if 0 <= r < shape[0] and 0 <= c < shape[1]
    ]


def random_walk(start, shape, known, rng) -> Iterator[Position]:
    current = start
    while options := neighbors(current, shape):
        current = rng.choice(options)
        yield current


def random_unknown(shape, known, rng) -> Iterator[Position]:
    rows, cols = shape
    size = rows * cols
    while len(known) < size:
        for _ in range(32):
            point = divmod(rng.randrange(size), cols)
            if point not in known:
                break
        else:
            # Bounded, uniform fallback when almost every cell is known.
            rank = rng.randrange(size - len(known))
            for candidate in product(range(rows), range(cols)):
                if candidate not in known:
                    if rank == 0:
                        point = candidate
                        break
                    rank -= 1
        yield point


def global_random_local(start, shape, known, rng) -> Iterator[Position]:
    # Check the unknown four-neighbors of the starting point and each new
    # global anchor in shuffled order before drawing the next global anchor.
    anchor = start
    global_points = random_unknown(shape, known, rng)
    while True:
        local = neighbors(anchor, shape)
        rng.shuffle(local)
        for point in local:
            if point not in known:
                yield point
        anchor = next(global_points, None)
        if anchor is None:
            return
        yield anchor


def midpoint(a: Position, b: Position) -> Position:
    """Halfway along a shortest path that moves along rows before columns."""
    dr, dc = b[0] - a[0], b[1] - a[1]
    half = (abs(dr) + abs(dc)) // 2
    row_steps = min(half, abs(dr))
    return (a[0] + (row_steps if dr >= 0 else -row_steps),
            a[1] + (half - row_steps if dc >= 0 else row_steps - half))


def coarse_to_fine(start, shape, known, rng) -> Iterator[Position]:
    axes = [
        sorted({0, size - 1, *range(origin % stride, size, stride)})
        for size, origin, stride in zip(shape, start, COARSE_STRIDE)
    ]
    lattice = list(product(*axes))
    rng.shuffle(lattice)
    for point in chain(lattice, random_unknown(shape, known, rng)):
        if point in known:
            continue
        yield point
        if known[point] != known[start]:
            left, right = start, point
            while abs(left[0] - right[0]) + abs(left[1] - right[1]) > 1:
                middle = midpoint(left, right)
                if middle not in known:
                    yield middle
                if known[middle] == known[left]:
                    left = middle
                else:
                    right = middle
            return


METHODS = {
    "random_walk": random_walk,
    "global_random_local": global_random_local,
    "coarse_to_fine": coarse_to_fine,
}


def run_episode(env, map_id, method, start, episode_seed, oracle_budget, action_limit):
    if oracle_budget < 1 or action_limit < 1:
        raise ValueError("Oracle budget and action limit must be positive")
    known = {start: env.reset(*start)}
    points = METHODS[method](start, env.shape, known, random.Random(episode_seed))
    actions = 0
    while True:
        boundary = env.get_discovered_boundary()
        if boundary is not None:
            reason = "boundary_found"
        elif env.get_oracle_call_count() >= oracle_budget:
            reason = "oracle_budget"
        elif actions >= action_limit:
            reason = "action_request_limit"
        else:
            point = next(points, None)
            if point is not None:
                known[point] = env.query(*point)
                actions += 1
                continue
            reason = "no_candidates"
        break
    return {
        "map_id": map_id, "method": method, "start_row": start[0], "start_col": start[1],
        "episode_seed": episode_seed, "oracle_budget": oracle_budget,
        "action_request_limit": action_limit, "success": boundary is not None,
        "actual_oracle_calls": env.get_oracle_call_count(),
        "unique_queries": env.get_unique_query_count(),
        "query_requests": env.get_query_count(), "cache_hits": env.get_cache_hit_count(),
        "action_requests": actions, "boundary_zero": boundary[0] if boundary else None,
        "boundary_one": boundary[1] if boundary else None, "termination_reason": reason,
    }


def shared_starts(shape, count, seed):
    return [divmod(i, shape[1]) for i in random.Random(seed).sample(range(shape[0] * shape[1]), count)]


def episode_seed(seed, start_index, method):
    # Stable method IDs make this independent of execution order and budget.
    return int(np.random.SeedSequence([seed, start_index, METHOD_IDS[method]])
               .generate_state(1, dtype=np.uint64)[0])


def summarize(rows):
    successful = [row["actual_oracle_calls"] for row in rows if row["success"]]
    calls = [row["actual_oracle_calls"] for row in rows]
    return {
        "map_id": rows[0]["map_id"], "method": rows[0]["method"],
        "oracle_budget": rows[0]["oracle_budget"], "episodes": len(rows),
        "successes": len(successful), "success_rate": len(successful) / len(rows),
        "failure_rate": (len(rows) - len(successful)) / len(rows),
        "mean_oracle_calls_all": mean(calls),
        "mean_oracle_calls_success": mean(successful) if successful else None,
        "median_oracle_calls_success": median(successful) if successful else None,
        "p90_oracle_calls_all": float(np.percentile(calls, 90)),
        "p90_oracle_calls_success": float(np.percentile(successful, 90)) if successful else None,
        "mean_cache_hits": mean(row["cache_hits"] for row in rows),
    }


def write_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def write_report(path, summaries, smoke):
    lines = [
        "# UUV Stage 1 non-RL baselines", "",
        "Smoke verification (one shared start)." if smoke else "Shared random starts and Oracle budgets.",
        "The initial query counts toward the Oracle budget and query requests.",
        "Action requests count only post-reset queries, including cache hits.",
        "Success is the first boundary pair confirmed by UUVQueryEnv.",
        "Distances and paths between disconnected queries are outside this query-cost benchmark.",
        "P90 uses linear interpolation. A blank successful-only statistic means zero successes.", "",
        "| Method | Budget | Successes / episodes | Mean calls (all) | Mean calls (success) |",
        "|---|---:|---:|---:|---:|",
    ]
    for row in summaries:
        success_mean = row["mean_oracle_calls_success"]
        value = "—" if success_mean is None else f"{success_mean:.2f}"
        lines.append(f"| {row['method']} | {row['oracle_budget']} | "
                     f"{row['successes']} / {row['episodes']} | {row['mean_oracle_calls_all']:.2f} | {value} |")
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--smoke", action="store_true", help="One shared start at budget 200")
    args = parser.parse_args()
    seed, action_limit = 42, 10_000
    budgets = (200,) if args.smoke else (200, 500, 1000)
    grid = load_uuv_map()
    env = UUVQueryEnv(grid)
    starts = shared_starts(env.shape, 1 if args.smoke else 100, seed)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    output = OUTPUT_ROOT / f"run_{timestamp}_{uuid4().hex[:8]}"
    output.mkdir(parents=True, exist_ok=False)
    config = {
        "map_id": DEFAULT_MAP.stem, "map_path": str(DEFAULT_MAP), "map_sha256": grid.sha256,
        "shape": env.shape, "seed": seed, "start_count": len(starts),
        "oracle_budgets": budgets, "action_request_limit": action_limit,
        "coarse_row_col_stride": COARSE_STRIDE, "method_ids": METHOD_IDS,
        "smoke": args.smoke,
    }
    (output / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    write_csv(output / "start_positions.csv", [
        {"start_index": index, "start_row": row, "start_col": col}
        for index, (row, col) in enumerate(starts)
    ])
    results, summaries = [], []
    for method, budget in product(METHODS, budgets):
        group = []
        for index, start in enumerate(starts):
            row = run_episode(env, DEFAULT_MAP.stem, method, start,
                              episode_seed(seed, index, method), budget, action_limit)
            group.append({"start_index": index, **row})
        results.extend(group)
        summaries.append(summarize(group))
    write_csv(output / "episode_results.csv", results)
    write_csv(output / "summary.csv", summaries)
    write_report(output / "REPORT.md", summaries, args.smoke)
    print(output)


if __name__ == "__main__":
    main()
