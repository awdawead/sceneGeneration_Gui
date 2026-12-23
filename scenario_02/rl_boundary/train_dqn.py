"""Masked DQN. Output directory must be new. Resume at episode boundaries."""

import argparse
import random
from collections import deque
from pathlib import Path
import torch
from ..domain import CONFIG, Domain, save
from .environment import Environment
from .search_boundary import network, choose, load_weights
from .evaluate_dqn import evaluate


def train(args):
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    random.seed(args.seed)
    d = Domain(args.config, args.data)
    env = Environment(d, args.seed)
    if not env.steps or env.budget < 2 or len(d.valid) < 2 or args.steps < 1:
        raise ValueError("训练需要可执行动作和至少两次调用")
    model, target = network(), network()
    target.load_state_dict(model.state_dict())
    opt = torch.optim.Adam(model.parameters(), lr=0.0001)
    replay = deque(maxlen=50000)
    steps = episodes = 0
    if args.resume:
        state = torch.load(args.resume, map_location="cpu", weights_only=True)
        if state["sha"] != d.sha or state["search"] != d.cfg["search"]:
            raise ValueError("续训数据或搜索配置不同，请使用 --pretrained")
        load_weights(args.resume, model, target)
        opt.load_state_dict(state["optimizer"])
        steps, episodes = state["steps"], state["episodes"]
        random.setstate(state["rng"])
        env.rng.setstate(state["env_rng"])
        replay.extend(state["replay"])
    elif args.pretrained:
        load_weights(args.pretrained, model, target)
    out = Path(args.out)
    end = steps + args.steps
    if end < 1000:
        raise ValueError("训练总步数须至少达到 1000 步预热阈值")
    out.mkdir(parents=True, exist_ok=False)
    check = steps
    history = []
    best = None
    while True:
        if steps >= check or steps >= end:
            score = evaluate(d, model, [71, 73], 25)["overall"]
            history.append(dict(steps=steps, episodes=episodes, **score))
            key = (score["success_rate"], -score["mean"], -score["maximum"])
            if best is None or key > best:
                best = key
                selected = dict(
                    online={k: v.clone() for k, v in model.state_dict().items()},
                    target={k: v.clone() for k, v in target.state_dict().items()},
                    steps=steps,
                    episodes=episodes,
                    sha=d.sha,
                )
            check += max(1, args.steps // 5)
            if steps >= end:
                break
        obs = env.reset()
        episodes += 1
        while not env.done:
            eps = max(0.05, 1 - 0.95 * steps / max(1, end * 0.3))
            a = random.choice(list(env.actions)) if random.random() < eps else choose(model, obs)
            nxt, r, done = env.step(a)
            replay.append((torch.from_numpy(obs), a, r, torch.from_numpy(nxt), done))
            obs = nxt
            steps += 1
            if len(replay) < 1000:
                continue
            x, actions, rewards, y, terminal = zip(*random.sample(replay, 32))
            y = torch.stack(y)
            with torch.no_grad():
                future = target(y).masked_fill(y[:, -9:] == 0, -torch.inf).amax(1)
                labels = torch.tensor(rewards) + 0.99 * future.masked_fill(
                    torch.tensor(terminal), 0
                )
            pred = model(torch.stack(x))[range(len(x)), list(actions)]
            loss = torch.nn.functional.smooth_l1_loss(pred, labels)
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 10)
            opt.step()
            if steps % 1000 == 0:
                target.load_state_dict(model.state_dict())
    torch.save(selected, out / args.name)
    torch.save(
        dict(
            online=model.state_dict(),
            target=target.state_dict(),
            optimizer=opt.state_dict(),
            replay=list(replay),
            rng=random.getstate(),
            env_rng=env.rng.getstate(),
            steps=steps,
            episodes=episodes,
            sha=d.sha,
            search=d.cfg["search"],
        ),
        out / "resume.pt",
    )
    save(
        out / "training.json",
        dict(
            seed=args.seed,
            pretrained=args.pretrained,
            resume=args.resume,
            sha=d.sha,
            validation=history,
            best_step=selected["steps"],
        ),
    )
    print(history[-1], selected["steps"], flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    p.add_argument("--config", default=CONFIG)
    p.add_argument("--data")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--out", required=True)
    p.add_argument(
        "--name",
        choices=[
            "dqn_retrained.pt",
            "dqn_finetuned.pt",
            "scene02_transfer_best.pt",
            "scene02_scratch_best.pt",
        ],
        default="dqn_retrained.pt",
    )
    g = p.add_mutually_exclusive_group()
    g.add_argument("--pretrained")
    g.add_argument("--resume")
    train(p.parse_args())
