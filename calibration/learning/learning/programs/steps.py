"""Turn a scalar-loss module into a functional training step."""

from dataclasses import dataclass

import torch


@dataclass(frozen=True)
class SGD:
    lr: float = 0.001
    momentum: float = 0.9
    decay: float = 0.01

    def initial(self, params):
        return {k: torch.zeros_like(p) for k, p in params.items()}

    def __call__(self, params, grads, state):
        updated, velocity = {}, {}
        for k, p in params.items():
            g = grads[k] + self.decay * p
            velocity[k] = self.momentum * state[k] + g
            updated[k] = p - self.lr * (g + self.momentum * velocity[k])
        return updated, velocity


@dataclass(frozen=True)
class AdamW:
    lr: float = 0.001
    betas: tuple = (0.9, 0.95)
    decay: float = 0.01
    eps: float = 1e-8

    def initial(self, params):
        return (
            next(iter(params.values())).new_zeros(()),
            {k: (torch.zeros_like(p), torch.zeros_like(p)) for k, p in params.items()},
        )

    def __call__(self, params, grads, state):
        step, moments = state
        step = step + 1
        a, b = self.betas
        first, second = 1 - a**step, (1 - b**step).sqrt()
        updated, new = {}, {}
        for k, p in params.items():
            m, v = moments[k]
            g = grads[k]
            m = m.lerp(g, 1 - a)
            v = b * v + (1 - b) * g.square()
            new[k] = m, v
            updated[k] = (1 - self.lr * self.decay) * p - (self.lr / first) * m / (
                v.sqrt() / second + self.eps
            )
        return updated, (step, new)


@dataclass(frozen=True)
class Muon:
    """Muon on matrices, AdamW on remaining tensors."""

    lr: float = 0.001
    iterations: int = 5

    def initial(self, params):
        matrices, other = split(params)
        return SGD().initial(matrices), AdamW().initial(other) if other else None

    def __call__(self, params, grads, state):
        velocity, auxiliary = state
        matrices, other = split(params)
        updated, new = {}, {}
        if other:
            updated, auxiliary = AdamW(self.lr)(other, grads, auxiliary)
        for k, p in matrices.items():
            new[k] = velocity[k].lerp(grads[k], 0.05)
            x = grads[k].lerp(new[k], 0.95).bfloat16()
            rows, cols = x.shape
            if rows > cols:
                x = x.T
            x = x / x.norm().clamp(min=1e-7)
            for _ in range(self.iterations):
                gram = x @ x.T
                poly = torch.addmm(gram, gram, gram, beta=-4.775, alpha=2.0315)
                x = torch.addmm(x, poly, x, beta=3.4445)
            rate = self.lr * max(1, rows / cols) ** 0.5
            updated[k] = (p * (1 - self.lr * 0.1)).add(
                x.T if rows > cols else x, alpha=-rate
            )
        return updated, (new, auxiliary)


def split(params):
    return tuple(
        {k: p for k, p in params.items() if (p.ndim == 2) == flag}
        for flag in (True, False)
    )


def loss_and_gradients(model, batch, params, trained):
    loss = torch.func.functional_call(model, params, (batch,), strict=True)
    return loss, torch.autograd.grad(loss, tuple(params[k] for k in trained))


def training_step(model, batch, optimizer):
    """Return (step, inputs) for eager execution, structural analysis or compilation.

    step(batch, parameters, state) returns (loss, updated parameters, next state).
    Frozen weights remain explicit. Tied parameters occur once.
    """
    params = dict(model.named_parameters())
    trainable = {k: p for k, p in params.items() if p.requires_grad}

    def step(batch, params, state):
        loss, grads = loss_and_gradients(model, batch, params, trainable)
        values = {k: params[k] for k in trainable}
        norm = torch.linalg.vector_norm(torch.stack([g.norm() for g in grads]))
        scale = (1.0 / (norm + 1e-6)).clamp(max=1.0)
        clipped = {k: g * scale for k, g in zip(values, grads, strict=True)}
        updated, state = optimizer(values, clipped, state)
        return loss, params | updated, state

    return step, (batch, params, optimizer.initial(trainable))
