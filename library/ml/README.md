# ML programs

Start with a [recipe](verity_ml/recipes). A model maps weights, position
tables and token IDs to logits. The same function serves inference, supervised
training and sampling. This package depends on JAX and Optax. It has no
dependency on the circuit compiler, security definitions or datasets.

~~~sh
uv pip install --no-sources -e ./library/ml
python -m unittest discover -s tests/library/ml
~~~

## Execute small, trace large

~~~python
import jax
import jax.numpy as jnp
from verity_ml.recipes.llama import tiny, llama405b
from verity_ml.train import adamw, pretrain

p = tiny.init(seed=3)
tables = tiny.positions(4)
tokens = jnp.array([[1, 2, 3, 4, 5]])
logits = tiny(p, tables, tokens[:, :-1])

step, _ = pretrain(tiny, batch=1, context=4)
state = (p, adamw(0.0001).init(p))
state, losses = step(state, tables, tokens[None])

train, inputs = pretrain(llama405b, batch=2048, context=8192)
graph = jax.make_jaxpr(train)(*inputs)
~~~

Use `parameters()` for shapes. `init()` allocates real arrays and is intended
only for small examples. Each stage stacks independently parameterized layers.
A scan traverses the stack, then differentiation traverses it in reverse.
The [JAX frontend](../../integrations/jax/README.md) translates the resulting
program. [Training calibration](../../calibration/learning/learning/experiments/README.md#query-full-sized-training-algorithms)
stores and measures it.

## Recipe assumptions

- [Llama 3 405B](verity_ml/recipes/llama.py) follows the
  [Llama 3 report](https://arxiv.org/abs/2407.21783). The 126 layers use
  grouped-query attention with 128 query heads and eight key/value heads,
  SwiGLU and RMSNorm. Base RoPE uses theta 500,000. No long-context scaling.
- [DeepSeek-V3](verity_ml/recipes/deepseek.py) follows the
  [technical report](https://arxiv.org/abs/2412.19437). The main decoder
  uses latent attention, three dense layers and 58 mixture layers. Each
  mixture combines a shared expert with eight of 256 routed experts.
  Four of eight groups qualify by the sum of their two best scores.
  The balancing bias is fixed to zero. Training omits auxiliary balancing
  loss, multi-token prediction and FP8. The two implementations test the
  same mathematical rule with different arithmetic and routing costs.
- [GRPO](verity_ml/recipes/grpo.py) adapts
  [DeepSeekMath](https://arxiv.org/abs/2402.03300). The catalog uses the
  Llama model and an illustrative token-match reward. One 128-token prompt
  produces four eight-token samples using external Gumbel draws. Generation
  recomputes the padded causal sequence without a KV cache. Group rewards
  are standardized with population variance. Two updates use frozen behavior
  scores, a separate fixed reference, clipping at 0.2 and KL coefficient
  0.04. Replace the reward with any JAX function of completions and answers.

The catalog chooses workloads for comparison. Supervised examples use next-token
cross-entropy, full-square causal attention, separate embedding and output
weights, and one AdamW update at 0.0001. GRPO uses 0.000001. All use a global
gradient norm cap of one, moment coefficients 0.9 and 0.95, and weight decay
0.01. Starting optimizer state, rotation tables, data and sampling randomness
are explicit inputs. Counts exclude preparing them, distributed communication
and hardware scheduling. Activations are retained for backward computation.
No measurements of proprietary training runs are implied.
