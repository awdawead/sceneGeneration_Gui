"""Binary search with the frozen CSV runner's batch and sampling order."""
from bisect import bisect_left, insort

import numpy as np


def validate(cfg):
    for key in ("max_iterations", "max_no_improvement", "target_label",
                "local_candidates_per_iteration", "global_samples_per_iteration"):
        if type(cfg[key]) is not int or cfg[key] <= 0:
            raise ValueError(key)
    if cfg["target_label"] != 1 or cfg["global_samples_per_iteration"] != 1:
        raise ValueError("Only target 1 and one global draw are supported")
    if cfg["local_candidates_per_iteration"] > 3:
        raise ValueError("At most three local candidates")
    if type(cfg["random_seed"]) is not int or not 0 <= cfg["random_seed"] < 2**32:
        raise ValueError("Invalid random_seed")
    cap = cfg["max_queries"]
    if cap is not None and (type(cap) is not int or cap < 0):
        raise ValueError("Invalid max_queries")


def ordered_neighbors(env, center):
    def order(state):
        axis = next(i for i, v in enumerate(state) if v != center[i])
        return -axis, -state[axis]
    return sorted(env.get_neighbors(center), key=order)


def search(env, seeds, cfg, *, origin="direct", observe=None, checkpoint=None, on_query=None):
    validate(cfg)
    supplied = [tuple(s) for s in seeds]
    if any(not env.is_valid_state(s) for s in supplied):
        raise ValueError("Invalid initial seed")
    initial = list(dict.fromkeys(supplied))
    cap = cfg["max_queries"]
    if cap is not None and len(initial) > cap:
        raise ValueError("Budget smaller than unique seed count")
    rng = np.random.RandomState(cfg["random_seed"])
    valid = env.valid_states
    # Deletion preserves the exact index-to-state mapping of the old filtered list.
    unseen = list(valid)
    active = []
    neighborhoods = {}
    cache, critical, history = {}, set(), []
    rounds = misses = 0
    stats = dict(local_candidates=0, global_draws=0, global_collisions=0,
                 local_queries=0, global_queries=0, invalid_candidates=0,
                 batch_duplicates=0, cached_neighbor_skips=0, neighborhood_builds=0,
                 center_scans=0, retired_centers=0,
                 cache_hits=len(supplied)-len(initial), truncated_candidates=0)

    def evaluate(state, source):
        if state in cache or (cap is not None and len(cache) >= cap):
            raise RuntimeError("Duplicate or over-budget query")
        label = env.get_label(state)
        if source == "initial_seed" and label != 1:
            raise ValueError(f"Initial seed is not label 1: {state}")
        cache[state] = label
        unseen.pop(bisect_left(unseen, state))
        if label == 1:
            critical.add(state)
            insort(active, state)
        if source != "initial_seed":
            stats[source + "_queries"] += 1
        history.append(dict(query=len(cache), round=rounds, source=source, state=state,
                            label=label, actual_query=True, cache_hit=False,
                            seed_validation=source == "initial_seed",
                            new_critical=label == 1 and source != "initial_seed"))
        if on_query:
            on_query(dict(history[-1], physical_parameters=env.get_physical_values(state)))

    if initial:
        rounds = 1
        for state in initial:
            evaluate(state, "initial_seed")
    while True:
        if checkpoint and not checkpoint():
            reason = "stopped"
            break
        if not initial:
            reason = "dqn_no_boundary" if origin == "dqn" else "no_initial_seed"
            break
        if misses >= cfg["max_no_improvement"]:
            reason = "max_no_improvement"
            break
        if len(cache) == len(valid):
            reason = "all_cells_evaluated"
            break
        if len(cache) == cap:
            reason = "max_queries"
            break
        if rounds >= cfg["max_iterations"]:
            reason = "max_iterations"
            break

        local = []
        last_center = None
        exhausted = 0
        for center in active:
            stats["center_scans"] += 1
            if center not in neighborhoods:
                neighborhoods[center] = ordered_neighbors(env, center)
                stats["neighborhood_builds"] += 1
            neighbors = neighborhoods[center]
            last_center = center
            if observe:
                scanned_here = []
            stats["invalid_candidates"] += 2 * env.dimension - len(neighbors)
            for state in neighbors:
                if observe:
                    scanned_here.append(state)
                if state in cache:
                    stats["cached_neighbor_skips"] += 1
                elif state in local:
                    stats["batch_duplicates"] += 1
                else:
                    local.append(state)
                if len(local) == cfg["local_candidates_per_iteration"]:
                    break
            if len(local) == cfg["local_candidates_per_iteration"]:
                break
            # Every neighbor is cached or in this batch. A truncated batch
            # consumes the remaining budget, so it cannot have a next round.
            exhausted += 1
        if observe:
            # Preserve the original 2D diagnostic trace only for observers.
            # Retired centers can contribute no candidates.
            scanned = []
            for prior in sorted(critical):
                if prior == last_center and len(local) == cfg["local_candidates_per_iteration"]:
                    scanned.extend(scanned_here)
                    break
                scanned.extend(neighborhoods[prior])
        if exhausted:
            if not observe:
                for retired in active[:exhausted]:
                    del neighborhoods[retired]
            del active[:exhausted]
            stats["retired_centers"] += exhausted
        stats["local_candidates"] += len(local)
        batch = [(s, "local") for s in local]
        # Draw from all unseen states, including pending local candidates.
        draw = unseen[int(rng.randint(len(unseen)))]
        stats["global_draws"] += 1
        if draw in local:
            stats["global_collisions"] += 1
        else:
            batch.append((draw, "global"))
        if cap is not None:
            remaining = cap - len(cache)
            stats["truncated_candidates"] += max(0, len(batch)-remaining)
            batch = batch[:remaining]
        rounds += 1
        before = len(critical)
        for state, source in batch:
            evaluate(state, source)
        misses = misses + 1 if len(critical) == before else 0
        if observe:
            observe(scanned, local, draw, critical.copy(), misses)

    return dict(status="completed" if initial else "skipped", termination_reason=reason,
                seed_source=origin, initial_seeds=initial, supplied_seed_count=len(supplied),
                initial_seed_count=len(initial), seed_validation_queries=len(initial),
                iterations=rounds, no_improvement_rounds=misses, shape=env.shape,
                valid_state_count=len(valid), max_queries=cap, query_count=len(cache),
                unique_query_count=len(cache), queries_after_validation=len(cache)-len(initial),
                label_1_count=len(critical), label_0_count=len(cache)-len(critical),
                critical_scene_count=len(critical), new_critical_count=len(critical)-len(initial),
                **stats), history
