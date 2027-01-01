"""Training algorithms from the paused PyTorch search, written once as JAX update rules.

Each is an Optax transformation, or a change to what is trained, so it composes with any model and objective here.
The published rules are cited beside each one. Values that the PyTorch versions read into Python, such as step counts,
are carried as state, so one step is one fixed graph.
"""

import jax
import jax.numpy as jnp
import optax

from ..train import adamw, language_loss, learner


def tree(f, *xs, **kw):
    return jax.tree.map(f, *xs, **kw)


def matrices(rule, other):
    """`rule` on two-dimensional leaves and `other` on the rest, as Optax's partition does."""
    return optax.partition(
        {"matrix": rule, "other": other},
        lambda p: tree(lambda x: "matrix" if x.ndim >= 2 else "other", p),
    )


def newton_schulz(g, steps=5):
    """The orthogonalized update of a matrix, https://kellerjordan.github.io/posts/muon/. Leading axes are a stack."""
    a, b, c = 3.4445, -4.7750, 2.0315
    tall = g.shape[-2] > g.shape[-1]
    x = jnp.swapaxes(g, -1, -2) if tall else g
    x = x / (jnp.sqrt(jnp.sum(x * x, (-2, -1), keepdims=True)) + 1e-7)
    for _ in range(steps):
        s = x @ jnp.swapaxes(x, -1, -2)
        x = a * x + (b * s + c * s @ s) @ x
    return jnp.swapaxes(x, -1, -2) if tall else x


def muon(rate, momentum=0.95, decay=0.0):
    """Nesterov momentum, orthogonalized, decoupled decay. Scaled by sqrt(max(1, rows / columns))."""

    def init(p):
        return tree(jnp.zeros_like, p)

    def update(g, buf, p):
        buf = tree(lambda b, x: momentum * b + x, buf, g)

        def delta(x, b, w):
            u = newton_schulz(x + momentum * b)
            return -rate * (max(1.0, w.shape[-2] / w.shape[-1]) ** 0.5 * u + decay * w)

        return tree(delta, g, buf, p), buf

    return optax.GradientTransformation(init, update)


def lion(rate, b1=0.9, b2=0.99, decay=0.0):
    """https://arxiv.org/abs/2302.06675, algorithm 2."""

    def init(p):
        return tree(jnp.zeros_like, p)

    def update(g, m, p):
        delta = tree(lambda x, v, w: -rate * (jnp.sign(b1 * v + (1 - b1) * x) + decay * w), g, m, p)
        return delta, tree(lambda v, x: b2 * v + (1 - b2) * x, m, g)

    return optax.GradientTransformation(init, update)


def adafactor(rate=1e-2, decay_rate=-0.8, eps=(1e-30, 1e-3), clip=1.0):
    """https://arxiv.org/abs/1804.04235, torch.optim.Adafactor's arguments. Factored second moments for matrices.

    The step count is state, and its powers are taken in the graph.
    """

    def init(p):
        def moments(x):
            if x.ndim >= 2:
                return jnp.zeros(x.shape[:-1]), jnp.zeros((*x.shape[:-2], x.shape[-1]))
            return jnp.zeros_like(x), jnp.zeros(())

        return jnp.zeros(()), tree(moments, p)

    def update(g, state, p):
        t, moments = state
        t = t + 1
        mix = jnp.exp(decay_rate * jnp.log(t))
        step = jnp.minimum(rate, 1 / jnp.sqrt(t))
        top = jax.tree.structure(g)
        out, kept = [], []
        for x, w, (first, second) in zip(top.flatten_up_to(g), top.flatten_up_to(p), top.flatten_up_to(moments)):
            sq = x * x + eps[0]
            if x.ndim >= 2:
                first = (1 - mix) * first + mix * sq.mean(-1)
                second = (1 - mix) * second + mix * sq.mean(-2)
                v = first[..., :, None] * second[..., None, :] / first.mean(-1)[..., None, None]
            else:
                first = v = (1 - mix) * first + mix * sq
            u = x / jnp.sqrt(v)
            u = u / jnp.maximum(1.0, jnp.sqrt(jnp.mean(u * u)) / clip)
            out.append(-jnp.maximum(eps[1], jnp.sqrt(jnp.mean(w * w))) * step * u)
            kept.append((first, second))
        return top.unflatten(out), (t, top.unflatten(kept))

    return optax.GradientTransformation(init, update)


def inverse_fourth_root(a, iterations=20):
    """A^(-1/4) of a symmetric positive definite matrix, by a coupled Newton iteration, https://arxiv.org/abs/2002.09018.

    Taking it by eigendecomposition, as the PyTorch version did, is not a fixed graph of arithmetic.
    """
    n = a.shape[-1]
    eye = jnp.eye(n)
    scale = jnp.sqrt(jnp.sum(a * a, (-2, -1), keepdims=True))
    x, m = eye / jnp.sqrt(jnp.sqrt(scale)), a / scale
    for _ in range(iterations):
        t = (5 * eye - m) / 4
        x = x @ t
        m = t @ t @ t @ t @ m
    return x


def shampoo(rate, eps=1e-4, decay=0.0):
    """https://arxiv.org/abs/1802.09568: a matrix's gradient between the inverse fourth roots of its two factors."""

    def init(p):
        def eye(x, n):
            return jnp.broadcast_to(eps * jnp.eye(n), (*x.shape[:-2], n, n))

        return tree(lambda x: (eye(x, x.shape[-2]), eye(x, x.shape[-1])), p)  # pairs, by leaf

    def update(g, factors, p):
        top = jax.tree.structure(g)
        out, kept = [], []
        for x, (left, right), w in zip(top.flatten_up_to(g), top.flatten_up_to(factors), top.flatten_up_to(p)):
            t = jnp.swapaxes(x, -1, -2)
            left, right = left + x @ t, right + t @ x
            out.append(-rate * (inverse_fourth_root(left) @ x @ inverse_fourth_root(right) + decay * w))
            kept.append((left, right))
        return top.unflatten(out), top.unflatten(kept)

    return optax.GradientTransformation(init, update)


def averaged(tx, keep=0.99):
    """An exponential average of the weights beside `tx`'s update. The average is state, read when training ends."""

    def init(p):
        return tx.init(p), p

    def update(g, state, p):
        inner, average = state
        delta, inner = tx.update(g, inner, p)
        new = optax.apply_updates(p, delta)
        return delta, (inner, tree(lambda a, w: keep * a + (1 - keep) * w, average, new))

    return optax.GradientTransformation(init, update)


OPTIMIZERS = {
    "muon": lambda rate: matrices(muon(rate, decay=0.05), adamw(rate)),
    "lion": lambda rate: lion(rate, decay=0.05),
    "adafactor": lambda rate: adafactor(rate),
    "shampoo": lambda rate: matrices(shampoo(rate, decay=0.05), adamw(rate)),
    "sgd": lambda rate: optax.sgd(rate, momentum=0.9, nesterov=True),
    "muon-ema": lambda rate: averaged(matrices(muon(rate, decay=0.05), adamw(rate))),
}


def clipped(rule, rate):
    return optax.chain(optax.clip_by_global_norm(1.0), OPTIMIZERS[rule](rate))


def lora(model, rank=16, alpha=32.0, stages=None):
    """https://arxiv.org/abs/2106.09685 on every matrix of the stacked layers. Returns the objective on adapters."""
    loss = language_loss(model)

    def adapters(p):
        def pair(w):
            return (jax.ShapeDtypeStruct((*w.shape[:-1], rank), jnp.float32),
                    jax.ShapeDtypeStruct((*w.shape[:-2], rank, w.shape[-1]), jnp.float32))

        return tuple(tree(lambda w: pair(w) if w.ndim == 3 else None, s) for s in p["stages"])

    def merged(p, a):
        def add(w, ab):
            return w if ab is None else w + (alpha / rank) * ab[0] @ ab[1]

        stages = tuple(
            tree(add, s, x, is_leaf=lambda v: v is None or isinstance(v, tuple))
            for s, x in zip(p["stages"], a, strict=True)
        )
        return {**p, "stages": stages}

    def objective(a, frozen, batch):
        base, tables = frozen
        return loss(merged(base, a), tables, batch)

    return adapters, objective


def subset(model, trained):
    """Train only the leaves whose path contains one of `trained`, such as "stages" or "norm". The rest are inputs."""
    loss = language_loss(model)
    flat = lambda p: jax.tree_util.tree_flatten_with_path(p)

    def keep(path):
        name = jax.tree_util.keystr(path)
        return any(t in name for t in trained)

    leaves, top = flat(model.parameters())
    mask = [keep(k) for k, _ in leaves]

    def part(p):
        leaves = jax.tree.leaves(p)
        return [x for x, m in zip(leaves, mask) if m], [x for x, m in zip(leaves, mask) if not m]

    def objective(chosen, frozen, batch):
        rest, tables = frozen
        a, b = iter(chosen), iter(rest)
        p = jax.tree.unflatten(top, [next(a) if m else next(b) for m in mask])
        return loss(p, tables, batch)

    return part, objective


def grown(model, depth):
    """Deepen a model's last stage to `depth` layers. Layer j starts as the old layer floor(j * L / depth)."""
    from dataclasses import replace

    (n, ff), *rest = model.stages[::-1]
    if depth <= n:
        raise ValueError("growing needs more layers")
    bigger = replace(model, stages=(*model.stages[:-1], (depth, ff)))
    index = jnp.array([j * n // depth for j in range(depth)])

    def grow(p):
        last = tree(lambda w: w[index], p["stages"][-1])
        return {**p, "stages": (*p["stages"][:-1], last)}

    return bigger, grow


def ternary(x, keep=0.15, rounds=40):
    """Sparse ternary codes: the largest `keep` share of entries by magnitude keep their sign, times their mean size.

    The cut is found by bisection over magnitudes, a fixed graph where the PyTorch version took the k-th largest value.
    The two agree unless magnitudes near the cut are closer than the largest over 2^rounds.
    """
    a = jnp.abs(x)
    k = max(1, -(-int(keep * a.size) // 1))

    def halve(bounds, _):
        low, high = bounds
        mid = (low + high) / 2
        enough = jnp.sum((a >= mid).astype(jnp.float32)) >= k
        return (jnp.where(enough, mid, low), jnp.where(enough, high, mid)), None

    (cut, _), _ = jax.lax.scan(halve, (jnp.float32(0), jnp.max(a)), None, rounds)
    kept = (a >= cut) & (a > 0)
    scale = jnp.sum(jnp.where(kept, a, 0.0)) / jnp.maximum(1.0, jnp.sum(kept.astype(jnp.float32)))
    return jnp.where(kept, jnp.sign(x) * scale, 0.0)


def quantized(model, keep=0.15):
    """Quantization-aware training of each stacked matrix as base plus a sparse ternary delta, with a straight-through
    gradient to the latent delta."""
    loss = language_loss(model)

    def objective(latent, frozen, batch):
        base, tables = frozen

        def coded(w, v):
            if v is None:
                return w
            q = jax.vmap(lambda u: ternary(u, keep))(v)
            return w + v + jax.lax.stop_gradient(q - v)

        stages = tuple(
            tree(coded, s, v, is_leaf=lambda u: u is None)
            for s, v in zip(base["stages"], latent, strict=True)
        )
        return loss({**base, "stages": stages}, tables, batch)

    def latents(p):
        return tuple(tree(lambda w: jax.ShapeDtypeStruct(w.shape, w.dtype) if w.ndim == 3 else None, s) for s in p["stages"])

    return latents, objective


def recipe(model, name, batch, context, steps=1, rate=1e-3, rule="adamw"):
    """A training function and its abstract inputs, as `train.pretrain` gives them, for one algorithm."""
    p = model.parameters()
    tables = jax.eval_shape(lambda: model.positions(context))
    data = jax.ShapeDtypeStruct((steps, batch, context + 1), jnp.int32)
    tx = adamw(rate) if rule == "adamw" else clipped(rule, rate)
    if name == "full":
        trained, frozen, objective = p, tables, language_loss(model)
    elif name == "lora":
        adapters, objective = lora(model)
        trained, frozen = adapters(p), (p, tables)
    elif name == "qat":
        latents, objective = quantized(model)
        trained, frozen = latents(p), (p, tables)
    elif name == "last-layers":
        part, objective = subset(model, ("stages", "['norm']"))
        chosen, rest = part(p)
        trained, frozen = chosen, (rest, tables)
    elif name == "grow":
        bigger, grow = grown(model, 2 * model.stages[-1][0])
        trained, frozen, objective = jax.eval_shape(grow, p), tables, language_loss(bigger)
    else:
        raise ValueError(f"unknown algorithm {name}")
    state = jax.eval_shape(tx.init, trained)
    return learner(objective, tx), ((trained, state), frozen, data)
