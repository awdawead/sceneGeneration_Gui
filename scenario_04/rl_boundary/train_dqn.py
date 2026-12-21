import argparse
import csv
import json
import random
import time
from pathlib import Path

import torch
from ..paths import TRAINING_CONFIG, TRAINING_LOG, TRAINING_MODELS_DIR, search_inputs

if __package__:
    from .environment import BoundaryEnvironment, ROOT
    from .dqn_agent import Agent, choose
    from .evaluate_dqn import evaluate
else:
    from environment import BoundaryEnvironment, ROOT
    from dqn_agent import Agent, choose
    from evaluate_dqn import evaluate


def resolve_target_boundary(env, state):
    state = tuple(state)
    current_label = env.get_label(state)
    for neighbor in env.get_neighbors(state):
        neighbor = tuple(neighbor)
        neighbor_label = env.get_label(neighbor)
        if current_label == env.target_label and neighbor_label != env.target_label:
            return state
        if current_label != env.target_label and neighbor_label == env.target_label:
            return neighbor
    return None


def main():
    parser = argparse.ArgumentParser()
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--resume", action="store_true")
    mode.add_argument("--pretrained", type=Path)
    args = parser.parse_args()
    start = time.perf_counter()
    torch.set_num_threads(1)
    cfg = json.loads(TRAINING_CONFIG.read_text("utf-8-sig"))
    paths = search_inputs()
    space = json.loads(paths["space_config"].read_text("utf-8-sig"))
    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])
    env = BoundaryEnvironment(paths["decision_space"], paths["space_config"], seed=cfg["seed"])
    agent = Agent(env, cfg)
    models = TRAINING_MODELS_DIR
    models.mkdir(parents=True, exist_ok=True)
    log = TRAINING_LOG
    log.parent.mkdir(parents=True, exist_ok=True)
    checkpoint = models / "dqn_checkpoint.pt"
    first, step, best = 1, 0, (-1, 0)
    if args.resume or args.pretrained:
        saved = torch.load(checkpoint if args.resume else args.pretrained, map_location="cpu", weights_only=True)
        old = saved["decision_space_config"]
        if old["target_label"] != env.target_label or [v["source_column"] for v in old["variables"]] != [v["source_column"] for v in env.variables]:
            raise ValueError("Incompatible variables or target")
        agent.online.load_state_dict(saved["online"])
        agent.target.load_state_dict(saved["online"])
        if args.resume:
            if old != space or dict(saved["config"], training_episodes=cfg["training_episodes"]) != cfg:
                raise ValueError("Changed configuration, use --pretrained instead")
            agent.target.load_state_dict(saved["target"])
            agent.optimizer.load_state_dict(saved["optimizer"])
            agent.buffer.extend(saved["buffer"])
            random.setstate(saved["rng"])
            env._rng.setstate(saved["env_rng"])
            torch.set_rng_state(saved["torch_rng"])
            first, step, best = saved["episode"]+1, saved["step"], saved["best"]
            lines = log.read_text().splitlines()
            if len(lines) < first:
                raise ValueError("Missing checkpoint log")
            log.write_text("\n".join(lines[:first])+"\n")
    limit = cfg["max_steps_per_episode"]
    rewards = cfg["reward"]
    with log.open("a" if args.resume else "w", newline="") as stream:
        writer = csv.writer(stream)
        if not args.resume:
            writer.writerow("episode reward steps success epsilon unique_states_visited start_label end_label truncated loss max_abs_q".split())
        for episode in range(first, cfg["training_episodes"]+1):
            state = env.reset()
            seen = {state}
            initial = env.get_label(state)
            target_state = resolve_target_boundary(env, state)
            success = target_state is not None
            total = steps = 0
            losses, qs = [], []
            epsilon = cfg["epsilon_end"] + (cfg["epsilon_start"]-cfg["epsilon_end"])*max(0, 1-step/cfg["epsilon_decay"])
            while not success and steps < limit:
                action = choose(env, state, agent.online, epsilon, agent.device)
                if action is None:
                    break
                steps += 1
                step += 1
                valid = env.get_action_mask(state)[action]
                nxt = env.next_state(state, action) if valid else state
                target_state = resolve_target_boundary(env, nxt)
                success = target_state is not None
                kind = "invalid" if not valid else "success" if success else "repeat" if nxt in seen else "move"
                reward = rewards[kind]
                if steps == limit and not success:
                    reward += rewards["timeout"]
                agent.buffer.append((env.get_normalized_state(state), action, reward,
                                     env.get_normalized_state(nxt), success or steps == limit, env.get_action_mask(nxt)))
                total += reward
                state = nxt
                seen.add(state)
                if step >= cfg["learning_starts"] and len(agent.buffer) >= cfg["batch_size"] and step % cfg["train_frequency"] == 0:
                    loss, q = agent.update()
                    losses.append(loss)
                    qs.append(q)
                if step % cfg["target_update_frequency"] == 0:
                    agent.target.load_state_dict(agent.online.state_dict())
            writer.writerow([episode,total,steps,int(success),epsilon,len(seen),initial,env.get_label(state),
                             int(not success and steps == limit),sum(losses)/len(losses) if losses else "",max(qs,default="")])
            if episode % cfg["evaluation_interval"] and episode != cfg["training_episodes"]:
                continue
            stream.flush()
            val = evaluate(agent.online, cfg["validation_episodes"], limit, cfg["validation_seed"], agent.device)
            score = (val["boundary_find_rate"], -(val["mean_steps_success"] or 0))
            info = dict(online=agent.online.state_dict(), config=cfg, decision_space_config=space,
                        state_dim=env.dimension, action_dim=env.num_actions, normalization="index/max(size-1,1)",
                        episode=episode, step=step, epsilon=epsilon, validation=val)
            if score > best:
                best = score
                torch.save(info, models / "dqn_best.pt")
            torch.save(info, models / "dqn_latest.pt")
            torch.save(dict(info, target=agent.target.state_dict(), optimizer=agent.optimizer.state_dict(),
                            buffer=list(agent.buffer), best=best, rng=random.getstate(),
                            env_rng=env._rng.getstate(), torch_rng=torch.get_rng_state()), checkpoint.with_suffix(".tmp"))
            checkpoint.with_suffix(".tmp").replace(checkpoint)
            print(episode, step, score, time.perf_counter()-start, flush=True)


if __name__ == "__main__":
    main()
