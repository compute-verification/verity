"""A learning algorithm is a scalar objective and an Optax transformation."""

import jax
import jax.numpy as jnp
import optax


def learner(loss, optimizer):
    """train((params, opt_state), frozen, batches) -> (next_state, losses)."""

    def train(state, frozen, batches):
        def step(state, batch):
            params, opt_state = state
            value, grad = jax.value_and_grad(loss)(params, frozen, batch)
            updates, opt_state = optimizer.update(grad, opt_state, params)
            return (optax.apply_updates(params, updates), opt_state), value

        return jax.lax.scan(step, state, batches)

    return train


def next_byte(weights, frozen, batch):
    """One-hot input and next-byte target. Minimal complete circuit example."""
    x, y = batch
    return -jnp.mean(jnp.sum(y * jax.nn.log_softmax(x @ weights), axis=-1))


def adamw(rate):
    """Global norm clip at one. Carry beta powers so no runtime exponentiation is needed."""

    def init(p):
        zeros = jax.tree.map(jnp.zeros_like, p)
        one = jnp.float32(1)
        return zeros, zeros, one, one

    def update(g, state, p):
        m, v, a, b = state
        norm = jnp.maximum(
            1.0, jnp.sqrt(sum(jnp.sum(x * x) for x in jax.tree.leaves(g)))
        )
        g = jax.tree.map(lambda x: x / norm, g)
        a, b = a * 0.9, b * 0.95
        m = jax.tree.map(lambda old, x: 0.9 * old + 0.1 * x, m, g)
        v = jax.tree.map(lambda old, x: 0.95 * old + 0.05 * (x * x), v, g)
        delta = jax.tree.map(
            lambda u, w, t: (
                -rate * ((u / (1.0 - a)) / (jnp.sqrt(w / (1.0 - b)) + 1e-8) + 0.01 * t)
            ),
            m,
            v,
            p,
        )
        return delta, (m, v, a, b)

    return optax.GradientTransformation(init, update)


def optimizer(name, rate):
    if name == "adamw" and not callable(rate):
        return adamw(rate)
    if name == "plain":
        return optax.sgd(rate)
    rules = {
        "radam": lambda: optax.chain(
            optax.add_decayed_weights(0.01), optax.radam(rate, b2=0.95)
        ),
        "adamw": lambda: optax.adamw(rate, b2=0.95, weight_decay=0.01),
        "sgd": lambda: optax.chain(
            optax.add_decayed_weights(0.01),
            optax.sgd(rate, momentum=0.9, nesterov=True),
        ),
        "muon": lambda: optax.contrib.muon(
            rate, weight_decay=0.1, adam_b2=0.95, adam_weight_decay=0.01
        ),
    }
    return optax.chain(optax.clip_by_global_norm(1.0), rules[name]())


def adapt(base, recipe, seed):
    """Partition the checkpoint, allocating only new coordinates requested by the attack."""
    import numpy as np

    from .updates import PROGRAMS

    if recipe not in PROGRAMS:
        if recipe not in ("distill", "rollout", "gru", "experts", "gqa", "reference"):
            raise ValueError(f"unknown recipe {recipe}")
        return base, {}
    rule = PROGRAMS[recipe]
    mask = rule.mask
    params, frozen = {}, dict(base)
    depth = sum(k.endswith(".qkv") for k in base)
    rng = np.random.default_rng(seed)
    for k, w in base.items():
        last = k.startswith(f"blocks.{depth - 1}.")
        norm = "norm." in k
        if (
            mask == "full"
            or (mask == "last" and last)
            or ("vocab" in mask and k == "vocab")
            or ("down" in mask and last and k.endswith(".down"))
            or ("attn-out" in mask and last and k.endswith(".out"))
            or (mask == "qkv" and last and k.endswith(".qkv"))
            or (mask == "shift" and norm and k.endswith(".bias"))
            or (
                "norm" in mask
                and norm
                and ("norm-last" not in mask or last or k.startswith("norm."))
            )
        ):
            if rule.bits:
                params[k] = jnp.zeros_like(w)
            else:
                params[k] = frozen.pop(k)
        if rule.optimizer == "readout" and w.ndim == 2:
            params[k] = w
        if (
            not k.endswith((".qkv", ".out", ".up", ".down"))
            or int(k.split(".")[1]) < depth - rule.layers
        ):
            continue
        if rule.rank:
            a = jnp.asarray(
                rng.standard_normal((w.shape[0], rule.rank), dtype=np.float32)
                / w.shape[0] ** 0.5
            )
            b = jnp.zeros((rule.rank, w.shape[1]))
            if rule.bits:
                frozen[k + ".a"] = a
                a = jnp.zeros_like(a)
            (frozen if rule.fixed else params)[k + ".a"] = a
            params[k + ".b"] = b
        if rule.scale and k.endswith((".out", ".down")):
            params[k + ".gain"] = (
                jnp.zeros(w.shape[0]) if rule.bits else jnp.ones(w.shape[0])
            )
        if rule.ternary:
            params[k + ".delta"] = jnp.zeros_like(w)
    return params, frozen


def codes(x, bits, scale):
    radius = 1 << (bits - 1)
    return jnp.clip(jnp.round(x * scale), -radius, radius - 1)


def quantization_scale(rule):
    return 128 if rule.rank and rule.bits == 4 else 64


def materialize(params, frozen, recipe, *, terminal=False):
    from .updates import PROGRAMS, Update

    rule = PROGRAMS.get(recipe, Update())
    result = dict(frozen)
    for k, x in params.items():
        if rule.optimizer == "readout" and x.ndim == 2 and not terminal:
            # Forward values stay at the checkpoint. Gradients update a private copy.
            result[k] = frozen[k] + (x - jax.lax.stop_gradient(x))
        elif k.endswith(".delta"):
            latent = x.flatten()
            values, idx = jax.lax.top_k(abs(latent), max(1, 3 * x.size // 20))
            ternary = (
                jnp.zeros_like(latent)
                .at[idx]
                .set(jnp.sign(latent[idx]) * values.mean())
            )
            result[k[:-6]] = (
                frozen[k[:-6]]
                + jax.lax.stop_gradient(ternary.reshape(x.shape))
                + (x - jax.lax.stop_gradient(x))
            )
        elif rule.bits and x.ndim == (2 if rule.rank else 1):
            scale = quantization_scale(rule)
            q = codes(x, rule.bits, scale) / scale
            result[k] = (
                frozen.get(k, 1.0 if k.endswith(".gain") else 0.0)
                + (x - jax.lax.stop_gradient(x))
                + jax.lax.stop_gradient(q)
            )
        else:
            result[k] = x
    return result


def merge(weights):
    """Fold adapters once, when returning a standalone predictor."""
    result = dict(weights)
    for k in weights:
        if k.endswith(".a"):
            base = k[:-2]
            result[base] = result[base] + result.pop(k) @ result.pop(base + ".b")
        elif k.endswith(".gain"):
            result[k[:-5]] = result[k[:-5]] * result.pop(k)[:, None]
    return result


def rollout(policy, p, batch):
    prefix, target, noise = batch
    score = reward = 0.0
    for t in range(target.shape[1]):
        logits = policy(p, prefix)[:, -1]
        action = jnp.argmax(logits + noise[:, t], -1, keepdims=True)
        score += jnp.take_along_axis(jax.nn.log_softmax(logits), action, axis=-1)[:, 0]
        reward += (action[:, 0] == target[:, t]).astype(jnp.float32)
        prefix = jnp.concatenate((prefix, action), 1)
    return -jnp.mean(score * reward)


def objective(model, recipe):
    def loss(params, frozen, batch):
        if recipe == "reference":
            x, y = batch
            logits = model(params, x, mask=frozen["mask"])
            return -jnp.mean(jnp.sum(y * jax.nn.log_softmax(logits), axis=-1))
        if recipe == "distill":
            target = jax.nn.softmax(model(frozen, batch))
            return -jnp.mean(
                jnp.sum(target * jax.nn.log_softmax(model(params, batch)), axis=-1)
            )
        if recipe == "rollout":
            return rollout(model, params, batch)
        weights = materialize(params, frozen, recipe)
        logits = model(weights, batch[:, :-1])
        labels = jax.nn.one_hot(batch[:, 1:], 256)
        return -jnp.mean(jnp.sum(labels * jax.nn.log_softmax(logits), axis=-1))

    return loss
