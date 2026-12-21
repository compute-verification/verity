"""Outcome-supervised GRPO, adapted from https://arxiv.org/abs/2402.03300 section 4."""

import jax
import jax.numpy as jnp

from ..generate import generate
from ..train import adamw, learner, log_probs


def reward(actions, answers):
    """Fraction of matching tokens per completion."""
    return (actions == answers[:, None, :]).astype(jnp.float32).mean(-1)


def objective(model, clip=0.2, kl=0.04):
    def loss(p, frozen, batch):
        tables, reference = frozen
        tokens, old, advantage, mask = batch

        def scores(params):
            return log_probs(
                model(params, tables, tokens), jnp.roll(tokens, -1, axis=1)
            )

        logp = scores(p)
        ratio = jnp.exp(logp - old)
        clipped = jnp.where(
            ratio > 1 + clip, 1 + clip, jnp.where(1 - clip > ratio, 1 - clip, ratio)
        )
        raw = ratio * advantage
        bounded = clipped * advantage
        gain = jnp.where(raw > bounded, bounded, raw)
        delta = scores(reference) - logp
        penalty = jnp.exp(delta) - delta - 1.0
        return ((kl * penalty - gain) * mask).sum() / mask.sum() / tokens.shape[0]

    return loss


def grpo(
    model, batch, context, *, group=4, completion=8, epochs=2, rate=1e-6, grade=reward
):
    """One group per prompt. Freeze the behavior policy across the optimization epochs."""
    if min(batch, context, completion, epochs) < 1 or group < 2:
        raise ValueError(
            "positive lengths and at least two samples per prompt required"
        )
    tx = adamw(rate)
    update = learner(objective(model), tx)
    length = context + completion

    def train(state, frozen, data):
        tables, _ = frozen
        p, _ = state
        prompts, answers, noise = data
        tokens, actions = generate(
            model, p, tables, jnp.repeat(prompts, group, 0), noise
        )
        rewards = grade(actions.reshape(batch, group, completion), answers)
        centered = rewards - rewards.mean(-1, keepdims=True)
        advantage = centered / jnp.sqrt(
            (centered * centered).mean(-1, keepdims=True) + 1e-8
        )
        old = log_probs(model(p, tables, tokens), jnp.roll(tokens, -1, axis=1))
        index = jnp.arange(length)
        mask = jnp.where(
            index <= context - 2, 0.0, jnp.where(index <= length - 2, 1.0, 0.0)
        )
        samples = (tokens, old, advantage.reshape(-1, 1), mask)
        return update(
            state,
            frozen,
            jax.tree.map(lambda a: jnp.broadcast_to(a, (epochs, *a.shape)), samples),
        )

    p = model.parameters()
    tables = jax.eval_shape(lambda: model.positions(length))
    array = jax.ShapeDtypeStruct
    data = (
        array((batch, context), jnp.int32),
        array((batch, completion), jnp.int32),
        array((completion, batch * group, model.vocab), jnp.float32),
    )
    return train, ((p, jax.eval_shape(tx.init, p)), (tables, p), data)
