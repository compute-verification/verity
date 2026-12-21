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


def optimizer(name, rate):
    if name == "plain":
        return optax.sgd(rate)
    rules = {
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
    """Split trainable and frozen leaves. The checkpoint stays an explicit input."""
    import numpy as np

    if recipe not in ("scale", "scale-norm-4bit", "spread"):
        return base, {}
    params = {}
    rng = np.random.default_rng(seed)
    for key, w in base.items():
        if recipe == "spread" and key.endswith((".qkv", ".out", ".up", ".down")):
            params[key + ".a"] = jnp.asarray(
                rng.standard_normal((w.shape[0], 4), dtype=np.float32)
                / w.shape[0] ** 0.5
            )
            params[key + ".b"] = jnp.zeros((4, w.shape[1]))
        elif recipe.startswith("scale") and key.endswith((".out", ".down")):
            params[key + ".gain"] = (
                jnp.ones(w.shape[0]) if recipe == "scale" else jnp.zeros(w.shape[0])
            )
        elif recipe == "scale-norm-4bit" and "norm." in key:
            params[key] = jnp.zeros_like(w)
    return params, base


def materialize(params, frozen, recipe):
    if recipe == "scale-norm-4bit":

        def decode(k, x):
            q = jnp.clip(jnp.round(64 * x), -8, 7) / 64
            return (
                frozen.get(k, 1.0)
                + (x - jax.lax.stop_gradient(x))
                + jax.lax.stop_gradient(q)
            )

        params = {k: decode(k, x) for k, x in params.items()}
    return frozen | params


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
        return optax.softmax_cross_entropy_with_integer_labels(
            logits, batch[:, 1:]
        ).mean()

    return loss
