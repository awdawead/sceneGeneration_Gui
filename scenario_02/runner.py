import argparse
from .domain import CONFIG, FILL, ROOT, CallCounts, Domain, read, save
from .rl_boundary.environment import Environment
from .rl_boundary.search_boundary import load_weights, network, search
from .seed_filling.search import fill


def metrics(d, boundary, filling):
    target = filling["target_label"]
    n = len(d.valid)
    total = d.info[f"label_{target}_nodes"]
    points = {
        tuple(e["index"])
        for e in boundary["search_path"] + filling["history"]
        if e["binary_result"] == target
    }
    counts = CallCounts()
    for event in boundary["search_path"]:
        counts.add(event, True)
    for event in filling["history"]:
        counts.add(event, False)
    return dict(
        valid=n,
        rl_calls=boundary["actual_queries"], fill_calls=filling["actual_queries"],
        **counts.summary(n),
        target_count=total,
        discovered=len(points),
        true_ratio=total / n,
        estimated_ratio=len(points) / n,
        relative_error=abs(total - len(points)) / total if total else None,
        coverage=len(points) / total if total else None,
    )


def run(config=CONFIG, filling=FILL, boundary=None, target=None, *, domain=None,
        search_settings=None, seed_only=False, checkpoint=None, progress=None):
    d = domain if domain is not None else Domain(config)
    cfg = dict(filling) if isinstance(filling, dict) else read(filling)
    if target is not None:
        cfg["target_label"] = target
    if boundary is None:
        settings = search_settings if search_settings is not None else d.cfg["search"]
        model = load_weights(ROOT / d.cfg["model_path"], network())
        if progress:
            progress("loaded", None, 0)
        env = Environment(d, settings["seed"], settings["max_steps"], settings["max_queries"],
                          checkpoint=checkpoint, progress=progress)
        boundary = search(env, model)
        if progress:
            progress("boundary", boundary, 0)
    result = dict(boundary=boundary, settings=cfg)
    if boundary["success"] and not seed_only:
        if progress:
            progress("filling", None, 0)
        f = fill(d, boundary, cfg, checkpoint=checkpoint, progress=progress)
        result.update(filling=f, metrics=metrics(d, boundary, f))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", default=CONFIG)
    parser.add_argument("--filling", default=FILL)
    parser.add_argument("--target", type=int, choices=[0, 1])
    parser.add_argument("--boundary", help="复用之前 runner 输出的边界")
    parser.add_argument("--out", required=True)
    args = parser.parse_args()
    previous = read(args.boundary)["boundary"] if args.boundary else None
    result = run(args.config, args.filling, previous, args.target)
    save(args.out, result)
    print(result.get("metrics", "未找到有效边界，未执行填充"))
