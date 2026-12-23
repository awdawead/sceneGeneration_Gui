import argparse
import random
import statistics
import torch
from ..domain import CONFIG, Domain, save
from .environment import Environment
from .search_boundary import network, load_weights, search


def evaluate(d, model, seeds, episodes):
    if not seeds or episodes < 1:
        raise ValueError("需要评估种子和正数轮次")
    rows = []
    for seed in seeds:
        rng = random.Random(seed)
        env = Environment(d, seed)
        for i in range(episodes):
            near = bool(i % 2 and d.near)
            p = rng.choice(d.near if near else d.valid)
            r = search(env, model, p)
            forbidden = sum(e["index"] not in d.mask for e in r["search_path"])
            rows.append(
                dict(
                    seed=seed,
                    start=p,
                    near=near,
                    success=r["success"],
                    calls=r["actual_queries"],
                    invalid=r["invalid_queries"],
                    infeasible=forbidden,
                )
            )

    def summary(batch):
        calls = [r["calls"] for r in batch]
        if not calls:
            return None
        return dict(
            count=len(batch),
            success_rate=sum(r["success"] for r in batch) / len(batch),
            mean=statistics.mean(calls),
            median=statistics.median(calls),
            maximum=max(calls),
            invalid=sum(r["invalid"] for r in batch),
            infeasible=sum(r["infeasible"] for r in batch),
        )

    return dict(
        overall=summary(rows),
        near=summary([r for r in rows if r["near"]]),
        random=summary([r for r in rows if not r["near"]]),
        by_seed={s: summary([r for r in rows if r["seed"] == s]) for s in seeds},
        protocol=d.cfg["search"],
        data_sha256=d.sha,
        episodes=rows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--data")
    parser.add_argument("--seeds", type=int, nargs="+", default=[101, 202, 303, 404, 505])
    parser.add_argument("--episodes", type=int, default=100)
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    torch.set_num_threads(1)
    report = evaluate(
        Domain(args.config, args.data),
        load_weights(args.model, network()),
        args.seeds,
        args.episodes,
    )
    report["model"] = args.model
    save(args.out, report)
    print(report["overall"], report["near"])
