"""Train a minimal masked DQN for scenario 03."""

import argparse
import json
import random
from pathlib import Path

import torch

from .environment import ScenarioThreeEnvironment
from .dqn_agent import Agent, choose
from ..domain import CONFIG, SEARCH_CONFIG


DEFAULT_OUT = Path(__file__).resolve().parents[1] / "assets/baseline_proxy"


def _settings(config_path):
    config_path = Path(config_path)
    config = json.loads(config_path.read_text(encoding="utf-8-sig"))
    if "decision_space_path" not in config:
        space_config = config_path
        search = json.loads(SEARCH_CONFIG.read_text(encoding="utf-8-sig"))
    else:
        search = config
        space_config = config_path.parent.parent.parent / search["decision_space_config_path"]
    return search, space_config


def train(*, data=None, config=SEARCH_CONFIG, steps=1000, seed=42, out=DEFAULT_OUT, name="dqn", pretrained=None, resume=None):
    if pretrained and resume:
        raise ValueError("--pretrained 与 --resume 不能同时使用")
    random.seed(seed)
    torch.manual_seed(seed)
    search, space_config = _settings(config)
    env = ScenarioThreeEnvironment(data_path=data, config_path=space_config, search_config_path=config, seed=seed)
    hidden = (64, 64)
    agent = Agent(env, hidden=hidden, batch_size=32)
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    checkpoint_path = Path(resume) if resume else out / f"{name}_checkpoint.pt"
    start_step = 0
    episode = 0
    if pretrained or resume:
        load_path = Path(pretrained or resume)
        saved = torch.load(load_path, map_location="cpu", weights_only=True)
        state = saved.get("online", saved.get("model_state"))
        if state is None:
            raise ValueError("模型文件缺少 online/model_state")
        agent.online.load_state_dict(state)
        agent.target.load_state_dict(saved.get("target", state))
        if resume:
            if saved.get("state_dim", 6) != 6 or saved.get("action_dim", 6) != 6:
                raise ValueError("resume 模型维度不兼容")
            if "optimizer" in saved:
                agent.optimizer.load_state_dict(saved["optimizer"])
            start_step = int(saved.get("step", 0))
            episode = int(saved.get("episode", 0))
    total_steps = start_step
    epsilon_start, epsilon_end = 0.25, 0.02
    episode_results = []
    while total_steps < steps:
        episode += 1
        state = env.reset()
        seen = {state}
        reward_total = 0.0
        success = env.is_target_boundary(state)
        episode_steps = 0
        while not success and episode_steps < 80 and total_steps < steps:
            epsilon = epsilon_end + (epsilon_start - epsilon_end) * max(0.0, 1 - total_steps / max(1, steps))
            action = choose(env, state, agent.online, epsilon, rng=random)
            if action is None:
                break
            next_state, reward, done, info = env.step(action)
            success = done
            agent.buffer.append((env.get_observation(state), action, reward, env.get_observation(next_state), done, env.get_action_mask(next_state)))
            loss = agent.update()
            state = next_state
            seen.add(state)
            reward_total += reward
            episode_steps += 1
            total_steps += 1
            if total_steps % 100 == 0:
                agent.target.load_state_dict(agent.online.state_dict())
        episode_results.append({"episode": episode, "steps": episode_steps, "success": bool(success), "reward": reward_total, "unique_states": len(seen), "loss": loss if 'loss' in locals() else None})
    payload = {
        "state_dim": 6, "action_dim": 6, "target_label": env.target_label,
        "steps": total_steps, "episodes": episode, "seed": seed,
        "mode": "resume" if resume else "pretrained" if pretrained else "scratch",
        "model_state": agent.online.state_dict(), "online": agent.online.state_dict(),
        "target": agent.target.state_dict(), "optimizer": agent.optimizer.state_dict(),
        "hidden_layers": list(hidden), "decision_space_config": env.space_config,
    }
    model_path = out / f"{name}_best.pt"
    torch.save(payload, model_path)
    torch.save(dict(payload, step=total_steps, episode=episode), checkpoint_path)
    report = {key: value for key, value in payload.items() if key not in {"model_state", "online", "target", "optimizer", "decision_space_config"}}
    report["model_path"] = str(model_path)
    report["success_count"] = sum(item["success"] for item in episode_results)
    (out / f"{name}_training_report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    return report


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=Path)
    parser.add_argument("--config", type=Path, default=SEARCH_CONFIG)
    parser.add_argument("--steps", type=int, default=1000)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT)
    parser.add_argument("--name", default="dqn")
    parser.add_argument("--pretrained", type=Path)
    parser.add_argument("--resume", type=Path)
    args = parser.parse_args()
    print(json.dumps(train(**vars(args)), ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()

