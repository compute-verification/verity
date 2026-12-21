"""Trace or execute the same functional learning program."""

import argparse
import json
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np
from verity_ml.train import learner, optimizer

from .. import corpus
from ..programs.decoder import Decoder
from ..programs.functional import (
    adapt,
    materialize,
    next_byte,
    objective,
)
from ..programs.updates import PROGRAMS

CONTINUATIONS = ("full", "scale", "scale-norm-4bit", "spread", "rollout")
RECIPES = (*CONTINUATIONS, "gqa", "experts", "gru", "distill", "reference", "bigram")


def options(description, recipes, **defaults):
    parser = argparse.ArgumentParser(description=description)
    parser.add_argument("recipes", nargs="+", choices=recipes)
    parser.add_argument(
        "--optimizer", choices=["adamw", "sgd", "muon", "plain"], default="adamw"
    )
    for k, v in defaults.items():
        parser.add_argument("--" + k, type=int, default=v)
    parser.add_argument("--rate", type=float, default=0.001)
    return parser


def setup(loss, tx, params, frozen, batches):
    return learner(loss, tx), ((params, tx.init(params)), frozen, batches)


def example(recipe, width, depth, context, batch, steps, rule, rate, seed=0):
    tx = optimizer(rule, rate)
    if recipe == "bigram":
        params = jnp.zeros((256, 256))
        frozen = {}
        loss = next_byte
        data = (jax.ShapeDtypeStruct((steps, batch * context, 256), jnp.float32),) * 2
    else:
        model = Decoder(
            width,
            depth,
            context,
            recipe if recipe in ("gqa", "experts", "gru") else "dense",
        )
        params, frozen = adapt(model.init(seed), recipe, seed)
        if recipe == "distill":
            frozen = model.init(seed + 1)
        loss = objective(model, recipe)

        def ids(n):
            return jax.ShapeDtypeStruct((steps, batch, n), jnp.int32)

        data = ids(context if recipe == "distill" else context + 1)
        if recipe == "reference":
            frozen = {"mask": jnp.where(jnp.tri(context, dtype=bool), 0.0, -jnp.inf)}
            data = (
                jax.ShapeDtypeStruct((steps, batch, context, 256), jnp.float32),
            ) * 2
        if recipe == "rollout":
            t = min(4, context)
            data = (
                ids(context + 1 - t),
                ids(t),
                jax.ShapeDtypeStruct((steps, batch, t, 256), jnp.float32),
            )
    return setup(loss, tx, params, frozen, data)


def main(argv):

    parser = options(
        __doc__,
        sorted(
            set(RECIPES)
            | {
                k
                for k, v in PROGRAMS.items()
                if not v.terminal and v.optimizer == "adamw"
            }
        ),
        width=32,
        depth=6,
        context=16,
        batch=2,
        steps=1,
    )
    parser.add_argument("--output", type=Path)
    parser.add_argument(
        "--circuit", action="store_true", help="require complete reference lowering"
    )
    args = parser.parse_args(argv)
    shape = {
        k: getattr(args, k) for k in ("width", "depth", "context", "batch", "steps")
    }
    if min(shape.values()) < 1 or not 0 < args.rate < math.inf:
        parser.error("dimensions and learning rate must be positive")
    for name in args.recipes:
        fn, inputs = example(name, **shape, rule=args.optimizer, rate=args.rate)
        try:
            row = acquire(
                name,
                fn,
                inputs,
                dict(optimizer=args.optimizer, rate=args.rate, **shape),
                args.output,
                args.circuit,
            )
        except NotImplementedError as exc:
            parser.error(str(exc))
        print(json.dumps(row, allow_nan=False), flush=True)


def acquire(name, fn, inputs, metadata, output=None, circuit=True):
    """Store a trace and its optional Boolean implementation under one study row."""
    from verity_jax import analyze, derive, trace

    g = trace(fn, *inputs)
    report = analyze(g)
    for port, (path, _) in zip(
        report["inputs"],
        jax.tree_util.tree_flatten_with_path(inputs)[0],
        strict=True,
    ):
        port["path"] = jax.tree_util.keystr(path)
    params = jax.tree.leaves(inputs[0][0])
    summary = report["summary"].copy()
    summary.pop("operations")
    row = dict(
        frontend="jax",
        jax=jax.__version__,
        recipe=name,
        **metadata,
        trainable=sum(x.size for x in params),
        **summary,
    )
    if circuit:
        from verity.circuits import codec

        from ..survey import costs

        program = derive(g, theta=range(len(params)))
        row.update(costs(program, row["macs"]))
        if output:
            row["circuit"] = corpus.store_bytes(
                output, "circuits", b"".join(codec.descriptor_chunks(program))
            )
    if output:
        row["graph"] = corpus.store(output, "jaxprs", report)
        corpus.append(output, row)
    return row


def catalog(argv):
    """Measure full-sized architecture recipes without allocating training tensors."""
    from verity_ml.recipes.deepseek import deepseek_v3, exhaustive
    from verity_ml.recipes.grpo import grpo
    from verity_ml.recipes.llama import llama405b
    from verity_ml.train import pretrain

    recipes = {
        "llama405b": (llama405b, 2048, 8192),
        "deepseek-v3": (deepseek_v3, 1536, 4096),
        "deepseek-v3-all": (exhaustive(deepseek_v3), 1536, 4096),
        "grpo": (llama405b, 1, 128),
    }
    parser = argparse.ArgumentParser(description=catalog.__doc__)
    parser.add_argument("recipes", nargs="+", choices=recipes)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--trace-only", action="store_true")
    for option in ("batch", "context"):
        parser.add_argument("--" + option, type=int)
    a = parser.parse_args(argv)
    for name in a.recipes:
        model, b, t = recipes[name]
        b = b if a.batch is None else a.batch
        t = t if a.context is None else a.context
        if min(b, t) < 1:
            parser.error("positive batch and context required")
        meta = dict(
            batch=b,
            context=t,
            width=model.width,
            depth=sum(n for n, _ in model.stages),
            vocab=model.vocab,
            optimizer="adamw",
            precision="fp32",
        )
        if name == "grpo":
            meta.update(steps=2, group=4, completion=8, rate=1e-6)
            fn, inputs = grpo(
                model,
                b,
                t,
                group=meta["group"],
                completion=meta["completion"],
                epochs=meta["steps"],
                rate=meta["rate"],
            )
        else:
            meta.update(steps=1, rate=0.0001)
            fn, inputs = pretrain(model, b, t, rate=meta["rate"])
        row = acquire(name, fn, inputs, meta, a.output, not a.trace_only)
        print(json.dumps(row, allow_nan=False), flush=True)


def fit(argv):
    """Compare continuations of a common checkpoint on the search split."""
    from ..tasks.enwik8 import batches as sample
    from ..tasks.enwik8 import data, windows

    parser = options(
        fit.__doc__,
        CONTINUATIONS,
        width=32,
        depth=2,
        context=32,
        batch=4,
        pretrain=64,
        steps=16,
        seed=0,
    )
    parser.add_argument("--data", type=Path, default=os.getenv("REPO_RUN_DATA"))
    a = parser.parse_args(argv)
    if (
        not a.data
        or min(a.width, a.depth, a.batch, a.context, a.pretrain, a.steps) < 1
        or not 0 < a.rate < math.inf
        or a.seed < 0
        or a.context >= 2_500_000
    ):
        parser.error(
            "provide --data or REPO_RUN_DATA and positive dimensions, steps and rate"
        )
    text, valid = data(a.data)
    model = Decoder(a.width, a.depth, a.context)

    panel = windows(
        valid,
        np.linspace(0, 2_500_000 - a.context - 1, 8 * a.batch, dtype=int),
        a.context,
    )

    evaluate = jax.jit(lambda p: jnp.exp(objective(model, "full")(p, {}, panel)))

    def run(p, f, batches, name, tx):
        train, args = setup(objective(model, name), tx, p, f, batches)
        (p, _), losses = train(*args)
        if not jnp.isfinite(losses).all():
            raise ValueError("nonfinite training loss")
        return materialize(p, f, name)

    start = run(
        model.init(a.seed),
        {},
        sample(text, a.seed, a.pretrain, a.batch, a.context)[:],
        "full",
        optimizer("adamw", 0.001),
    )
    before = float(evaluate(start))
    rows = sample(text, a.seed, a.steps, a.batch, a.context, continuation=True)[:]
    for name in a.recipes:
        batches = rows
        if name == "rollout":
            t = min(4, a.context)
            noise = jax.random.gumbel(
                jax.random.key(a.seed), (a.steps, a.batch, t, 256)
            )
            batches = (rows[:, :, :-t], rows[:, :, -t:], noise)
        end = run(
            *adapt(start, name, a.seed), batches, name, optimizer(a.optimizer, a.rate)
        )
        result = {k: v for k, v in vars(a).items() if k not in ("data", "recipes")}
        print(
            json.dumps(
                dict(
                    result,
                    recipe=name,
                    jax=jax.__version__,
                    search_perplexity=[before, float(evaluate(end))],
                ),
                allow_nan=False,
            ),
            flush=True,
        )
