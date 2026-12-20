"""Finite linear regression tasks. Only the learner sees the training batch."""

from itertools import product

import numpy as np


def step(model, batch, optimizers):
    (opt,) = optimizers
    opt.zero_grad(set_to_none=True)
    x, y = batch
    ((model(x) - y) ** 2).mean().backward()
    opt.step()


def learner(d, lr):
    import torch

    model = torch.nn.Sequential(torch.nn.Linear(d, 1, bias=False))
    with torch.no_grad():
        model[0].weight.zero_()
    opt = torch.optim.SGD(model.parameters(), lr=lr, foreach=False)
    return model, opt


LABELS = {2: (-3.0, -1.0, 1.0, 3.0), 4: (-1.0, 1.0)}


def orthogonal(d):
    import torch

    x = torch.tensor([[1.0]])
    while len(x) < d:
        x = torch.kron(x, torch.tensor([[1.0, 1.0], [1.0, -1.0]]))
    return x


def triangular(d):
    import torch

    return torch.eye(d) + torch.diag(torch.ones(d - 1), -1)


DESIGNS = {"orthogonal": orthogonal, "triangular": triangular}


def inputs(d, design):
    import torch

    x = DESIGNS[design](d)
    for labels in product(LABELS[d], repeat=d):
        yield x, torch.tensor(labels).reshape(d, 1)


def outcomes(cases):
    ratios = [e["ratio"] for e in cases]
    return {"worst_ratio": max(ratios), "mean_ratio": np.mean(ratios)}


def ratio(batch, output):
    x, y = batch
    w = np.array(output, dtype=np.uint32).view(np.float32).astype(float)
    teacher = np.linalg.solve(x.numpy().astype(float), y.numpy().flatten())
    return float(np.sum((w - teacher) ** 2) / np.sum(teacher**2))


def bits(tensor):
    import torch

    return (
        tensor.detach()
        .contiguous()
        .reshape(-1)
        .view(torch.int32)
        .numpy()
        .astype(np.uint32)
        .tolist()
    )


def example(d, lr, n, batch):
    # Fresh state for every instance, even for optimizers that accumulate state.
    m, opt = learner(d, lr)
    data = [bits(m[0].weight)] + list(map(bits, batch)) * n
    for _ in range(n):
        step(m, batch, [opt])
    return data, bits(m[0].weight)
