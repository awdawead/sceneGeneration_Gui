import io
import zipfile
from pathlib import Path
import torch
from torch import nn
from .environment import Environment


def network():
    return nn.Sequential(
        nn.Linear(63, 64), nn.ReLU(), nn.Linear(64, 64), nn.ReLU(), nn.Linear(64, 9)
    )


def load_weights(path, model, target=None):
    if Path(path).suffix.lower() == ".zip":
        with zipfile.ZipFile(path) as z:
            state = torch.load(
                io.BytesIO(z.read("policy.pth")), map_location="cpu", weights_only=True
            )

        def extract(prefix):
            return {k[len(prefix) :]: v for k, v in state.items() if k.startswith(prefix)}

        online, frozen = extract("q_net.q_net."), extract("q_net_target.q_net.")
    else:
        state = torch.load(path, map_location="cpu", weights_only=True)
        online = state["online"]
        frozen = state.get("target", online)
    model.load_state_dict(online, strict=True)
    if target is not None:
        target.load_state_dict(frozen, strict=True)
    return model


@torch.no_grad()
def choose(model, state):
    obs = torch.from_numpy(state)
    return int(model(obs).masked_fill(obs[-9:] == 0, -torch.inf).argmax())


def search(env, model, start=None):
    obs = env.reset(start)
    while not env.done:
        obs, _, _ = env.step(choose(model, obs))
    oracle = env.oracle
    endpoints = [None, None]
    if env.pair:
        a, b = env.pair
        if b not in env.d.graph[a] or (oracle.cache[a], oracle.cache[b]) != (0, 1):
            raise RuntimeError("非法边界对")
        endpoints = [env.d.node(p, i) for i, p in enumerate(env.pair)]
    return dict(
        boundary_zero=endpoints[0],
        boundary_one=endpoints[1],
        success=bool(env.pair),
        steps=env.t,
        actual_queries=len(oracle.cache),
        search_path=oracle.events,
        invalid_queries=oracle.invalid,
        cache_hits=oracle.hits,
        data_sha256=env.d.sha,
    )
