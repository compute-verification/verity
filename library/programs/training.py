"""Write the training programs of the dataset: the catalog's full-size workloads, then each training algorithm on
Llama 3 405B and DeepSeek-V3. Usage: training.py DIR. Each takes about a second, with no weights and no GPU."""
import sys

from verity_jax import derive, trace
from verity_ml.recipes import algorithms, deepseek, grpo, llama
from verity_ml.train import pretrain
from verity_program import dataset

SOURCE = "library/ml, traced from JAX"
MODELS = {"llama405b": (llama.llama405b, 2048, 8192), "deepseek-v3": (deepseek.deepseek_v3, 1536, 4096)}
ALGORITHMS = [("adamw", "full"), *((rule, "full") for rule in algorithms.OPTIMIZERS),
              *(("adamw", name) for name in ("lora", "qat", "last-layers", "grow"))]
#: the tiny versions run in Lean and agree with JAX: tests/integrations/jax/test_learning.py and test_algorithms.py
CHECK = "agrees with its source"


def main(out):
    jobs = {
        "llama405b-pretrain": lambda: pretrain(llama.llama405b, 2048, 8192, rate=1e-4),
        "deepseek-v3-pretrain": lambda: pretrain(deepseek.deepseek_v3, 1536, 4096, rate=1e-4),
        "deepseek-v3-every-expert-pretrain": lambda: pretrain(deepseek.exhaustive(deepseek.deepseek_v3), 1536, 4096, rate=1e-4),
        "llama405b-grpo": lambda: grpo.grpo(llama.llama405b, 1, 128, group=4, completion=8, epochs=2, rate=1e-6),
    }
    for model, (m, batch, context) in MODELS.items():
        for rule, name in ALGORITHMS[1:]:
            jobs[f"{model}-{name}-{rule}"] = (lambda m=m, b=batch, t=context, n=name, r=rule:
                                              algorithms.recipe(m, n, b, t, rule=r, rate=1e-4))
    for name, make in jobs.items():
        fn, args = make()
        family, defs = derive(trace(fn, *args))
        dataset.save(out, f"training/{name}", family, defs, kind="training", source=SOURCE, check=CHECK, settings=dict(
            steps=1 if "grpo" not in name else 2))
        print(name, flush=True)


if __name__ == "__main__":
    main(*sys.argv[1:])
