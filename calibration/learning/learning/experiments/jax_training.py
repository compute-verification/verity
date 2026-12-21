"""Trace or execute the same functional learning program."""

import argparse
import json
import math
import os
from pathlib import Path

import jax
import jax.numpy as jnp
import numpy as np

from .. import corpus
from ..programs.decoder import Decoder
from ..programs.functional import (
    adapt,
    learner,
    materialize,
    next_byte,
    objective,
    optimizer,
)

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
    from verity_jax import analyze, derive, trace

    parser = options(
        __doc__ + " Use --frontend torch for legacy FX reports.",
        RECIPES,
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
            optimizer=args.optimizer,
            rate=args.rate,
            **shape,
            trainable=sum(x.size for x in params),
            **summary,
        )
        if args.circuit:
            from verity.circuits import codec, count

            try:
                program = derive(g, theta=range(len(params)))
            except NotImplementedError as exc:
                parser.error(
                    f"{exc}. For complete lowering try reference --optimizer plain."
                )
            row["gates"] = count.count(program)[codec.descriptor_id(program.root)].gates
            if args.output:
                row["circuit"] = corpus.store_bytes(
                    args.output, "circuits", b"".join(codec.descriptor_chunks(program))
                )
        if args.output:
            row["graph"] = corpus.store(args.output, "jaxprs", report)
            corpus.append(args.output, row)
        print(json.dumps(row, allow_nan=False), flush=True)


def fit(argv):
    """Compare continuations of a common checkpoint on the search split."""
    from ..tasks.enwik8 import raw_splits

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
    text, valid = [np.frombuffer(x, dtype=np.uint8) for x in raw_splits(a.data)]
    model = Decoder(a.width, a.depth, a.context)

    def windows(raw, starts):
        return jnp.asarray(
            raw[starts[..., None] + np.arange(a.context + 1)], dtype=jnp.int32
        )

    panel = windows(
        valid, np.linspace(0, 2_500_000 - a.context - 1, 8 * a.batch, dtype=int)
    )

    def sample(pool, n, offset):
        rng = np.random.default_rng(a.seed + offset)
        return windows(pool, rng.integers(len(pool) - a.context, size=(n, a.batch)))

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
        sample(text[:72_000_000], a.pretrain, 100),
        "full",
        optimizer("adamw", 0.001),
    )
    before = float(evaluate(start))
    rows = sample(text[72_000_000:], a.steps, 200)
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
