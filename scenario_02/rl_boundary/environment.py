"""63 features: 10 state, 6 axis, 6 bracket, 8x4 history, 9 mask."""

import random
import numpy as np
from ..domain import DIRECTIONS, Oracle


class Environment:
    def __init__(self, domain, seed, steps=None, budget=None, *, checkpoint=None, progress=None):
        self.checkpoint, self.progress = checkpoint, progress
        self.d = domain
        cfg = domain.cfg["search"]
        self.steps = cfg["max_steps"] if steps is None else steps
        self.budget = cfg["max_queries"] if budget is None else budget
        if (
            cfg["start_mode"] != "random"
            or type(self.steps) != int
            or self.steps < 0
            or type(self.budget) != int
            or self.budget < 1
        ):
            raise ValueError("无效搜索配置")
        self.rng = random.Random(seed)
        self.moves = {}
        self.norm = {p: tuple(v / (n - 1) for v, n in zip(p, domain.shape)) for p in domain.valid}
        model_axes = getattr(domain, "model_axes", domain.axes)
        self.axis = [
            v / (1 + abs(v))
            for a in model_axes
            for v in (a[0], a[-1], a[1] - a[0])
        ]

    def targets(self, p):
        if p not in self.moves:
            moves = {}
            for k, (a, b) in enumerate(DIRECTIONS):
                stride = max(1, int(0.1 * (self.d.shape[int(b != 0)] - 1) + 0.5))
                for j in range(1, stride + 1):
                    q = p[0] + a * j, p[1] + b * j
                    if q not in self.d.mask:
                        break
                    if j == 1:
                        moves[k] = q
                    elif j == stride:
                        moves[k + 4] = q
            self.moves[p] = moves
        return self.moves[p]

    def reset(self, start=None):
        self.oracle = Oracle(self.d)
        self.p = self.rng.choice(self.d.valid) if start is None else tuple(start)
        self.t = 0
        self.pair = None
        self.first = {}
        self.ones = 0
        self.record(self.p, "start")
        return self.observe()

    def record(self, p, source):
        if self.checkpoint:
            self.checkpoint()
        label = self.oracle.query(p, source)
        if self.progress:
            self.progress("rl", self.oracle.events[-1], self.t)
        self.ones += label
        self.first.setdefault((self.d.component[p], label), p)
        return label

    def observe(self):
        known = self.oracle.cache
        n = len(known)
        z, o = n - self.ones, self.ones
        b = self.budget
        self.done = bool(self.pair or n >= b or self.t >= self.steps or n == len(self.d.valid))
        self.actions = (
            {} if self.done else {k: q for k, q in self.targets(self.p).items() if q not in known}
        )
        if not self.done:
            self.actions[8] = None
        hist = [
            v
            for e in self.oracle.events[-8:][::-1]
            for v in (*self.norm[e["index"]], e["binary_result"], 1)
        ]
        return np.asarray(
            [
                *self.norm[self.p],
                known[self.p],
                n / b,
                1 - n / b,
                z / b,
                o / b,
                z / n,
                o / n,
                1 - self.t / max(1, self.steps),
                *self.axis,
                *([0] * 6),
                *hist,
                *([0] * (32 - len(hist))),
                *(i in self.actions for i in range(9)),
            ],
            np.float32,
        )

    def step(self, action):
        if action not in self.actions:
            raise ValueError("动作已屏蔽")
        before = len(self.oracle.cache)
        self.t += 1
        p = self.actions[action]
        if p is None:
            while True:
                p = self.rng.choice(self.d.valid)
                if p not in self.oracle.cache:
                    break
        label = self.record(p, "global" if action == 8 else "move")
        self.oracle.events[-1]["action"] = action
        opposite = self.first.get((self.d.component[p], 1 - label))
        self.p = p
        if opposite is not None:
            route = self.d.path(p, opposite)
            lo, hi = 0, len(route) - 1
            while hi - lo > 1:
                mid = (lo + hi) // 2
                q = route[mid]
                if q in self.oracle.cache:
                    value = self.oracle.query(q, "cache")
                elif len(self.oracle.cache) < self.budget:
                    value = self.record(q, "refine")
                    self.p = q
                else:
                    break
                if value == label:
                    lo = mid
                else:
                    hi = mid
            if hi - lo == 1:
                self.pair = (route[lo], route[hi]) if label == 0 else (route[hi], route[lo])
        reward = float(bool(self.pair)) - 0.01 * (len(self.oracle.cache) - before)
        return self.observe(), reward, self.done
