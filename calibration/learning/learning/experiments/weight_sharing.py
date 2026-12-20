"""Does sharing across depth save learned weights at fixed exposure?"""

import copy
import random

import torch
from torch.func import functional_call, grad_and_value

from .. import corpus, task
from ..shared.decoder import Decoder
from ..trace import trace

ARMS = ("independent", "cloned", "shared", "alternating")
CHECKPOINTS = (0, 16, 32, 64, 128, 256, 512)
TARGET = 4.0


class Repeat(torch.nn.Sequential):
    """Register each parameter once so functional_call restores every binding."""

    def forward(self, x):
        for _ in range(6 // len(self)):
            x = super().forward(x)
        return x


def build(width, length, arm, seed):
    if arm not in ARMS:
        raise ValueError("unknown weight sharing rule")
    torch.manual_seed(seed)
    m = Decoder(width, 6, length)
    if arm == "cloned":
        for i in range(1, 6):
            m.blocks[i] = copy.deepcopy(m.blocks[0])
    elif arm in ("shared", "alternating"):
        m.blocks = Repeat(*m.blocks[: 1 if arm == "shared" else 2])
    return m


def program(model):
    """One functional AdamW update. Every changing tensor is an explicit input."""

    def loss(params, x):
        with torch.autocast(
            x.device.type, dtype=torch.bfloat16, enabled=x.is_cuda, cache_enabled=False
        ):
            return functional_call(model, params, (x,))

    gradient = grad_and_value(loss)

    def step(state, x, correction):
        params, m, v = state
        grads, obj = gradient(params, x)
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads.values()]))
        scale = (1 / (norm + 1e-6)).clamp(max=1)
        g = {k: t * scale for k, t in grads.items()}
        m = {k: 0.9 * m[k] + 0.1 * t for k, t in g.items()}
        v = {k: 0.95 * v[k] + 0.05 * t.square() for k, t in g.items()}
        updated = {
            k: p * (1 - 1e-5)
            - correction[0] * m[k] / ((v[k] * correction[1]).sqrt() + 1e-8)
            for k, p in params.items()
        }
        return (updated, m, v), obj

    params = {k: p.detach() for k, p in model.named_parameters()}
    return (
        loss,
        step,
        (
            params,
            *({k: torch.zeros_like(p) for k, p in params.items()} for _ in range(2)),
        ),
    )


def run(train, valid, seed, root, metadata):
    gpu = train.is_cuda
    width, batch, length = (256, 32, 256) if gpu else (64, 4, 64)
    cuts = CHECKPOINTS if gpu else CHECKPOINTS[:-1]
    starts, validation = task.samples(train, valid, seed, cuts[-1], batch, length)
    corrections = torch.tensor(
        [[0.001 / (1 - 0.9**i), 1 / (1 - 0.95**i)] for i in range(1, cuts[-1] + 1)],
        device=train.device,
    )
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    result = dict(
        metadata,
        seed=seed,
        width=width,
        batch=batch,
        context=length,
        steps=cuts,
        target=TARGET,
        curves={},
    )
    for arm in order:
        row = dict(arm=arm, loss_bpb=[], trace=None)
        try:
            model = build(width, length, arm, seed).to(train.device)
            loss, step, state = program(model)
            row["parameters"] = sum(p.numel() for p in state[0].values())
            if root:
                try:
                    graph = trace(
                        step,
                        state,
                        task.windows(train, starts[0], length),
                        corrections[0],
                    )
                    row["trace"] = corpus.store(root, "traces", graph)
                except (RuntimeError, AssertionError, NotImplementedError) as error:
                    row["trace_error"] = type(error).__name__
            for i in range(cuts[-1] + 1):
                if i in cuts:
                    row["loss_bpb"].append(task.evaluate(loss, state[0], validation))
                if i < cuts[-1]:
                    state, _ = step(
                        state, task.windows(train, starts[i], length), corrections[i]
                    )
            row["first_hit"] = next(
                (i for i, b in zip(cuts, row["loss_bpb"]) if b <= TARGET), None
            )
            row["ok"] = True
        except Exception as error:
            row.update(ok=False, error=type(error).__name__)
        if root:
            corpus.append(
                root, {**{k: v for k, v in result.items() if k != "curves"}, **row}
            )
        result["curves"][arm] = row
    result["ok"] = all(r["ok"] for r in result["curves"].values())
    return result
