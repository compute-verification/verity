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


def log_probs(logits, labels):
    targets = jax.nn.one_hot(labels, logits.shape[-1])
    return jnp.sum(targets * jax.nn.log_softmax(logits), -1)


def language_loss(model):
    def loss(params, tables, batch):
        return -log_probs(model(params, tables, batch[:, :-1]), batch[:, 1:]).mean()

    return loss


def pretrain(model, batch, context, steps=1, rate=0.0001):
    """Executable function and abstract inputs, including optimizer state."""
    p = model.parameters()
    tx = adamw(rate)
    state = jax.eval_shape(tx.init, p)
    tables = jax.eval_shape(lambda: model.positions(context))
    data = jax.ShapeDtypeStruct((steps, batch, context + 1), jnp.int32)
    return learner(language_loss(model), tx), ((p, state), tables, data)
