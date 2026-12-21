"""Fixed-length autoregressive sampling with explicit Gumbel draws."""

import jax
import jax.numpy as jnp


def generate(model, p, tables, prompts, noise):
    """Recompute the causal decoder on a padded sequence for each new token."""
    steps, batch, _ = noise.shape
    tokens = jnp.concatenate((prompts, jnp.zeros((batch, steps), jnp.int32)), axis=1)
    positions = jnp.arange(tokens.shape[1])

    def sample(carry, draw):
        sequence, index = carry
        logits = model(p, tables, sequence)
        current = jnp.where((positions == index)[None, :, None], logits, 0.0).sum(1)
        action = jnp.argmax(current + draw, axis=-1)
        index = index + 1
        return (jnp.where(positions == index, action[:, None], sequence), index), action

    (tokens, _), actions = jax.lax.scan(
        sample, (tokens, jnp.int32(prompts.shape[1] - 1)), noise
    )
    return tokens, actions.T
