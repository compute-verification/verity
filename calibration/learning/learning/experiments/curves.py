"""Adapt enwik8 sweep and continuation output to the same matrix-cost model."""

from collections import Counter

from .. import require
from ..matrices import macs, pretraining_macs, products
from ..population import curve
from .frontier import CHECK, VERSION
from .reference import validate


def records(root, r):
    require(r.get("task") == VERSION, "wrong learning task")
    sweep = "recipe" in r
    if sweep:
        require(type(r["recipe"]) is int and r["recipe"] >= 0, "unknown recipe")
        validate([r])
        device = "rocm"
        cohort = "screen" if r["seed"] == 12101 else "replica"
    else:
        require(
            r["experiment"] == "continuation"
            and r["phase"] in ("reference", "search", "confirm", "resolution"),
            "unknown run",
        )
        cohort = r["phase"]
        device = r["device"]
        require(
            device in ("cpu", "rocm")
            and (r["batch"], r["context"], r["depth"])
            == ((64, 256, 6) if device == "rocm" else (4, 32, 6)),
            "unknown panel",
        )
    dims = tuple(r[k] for k in ("width", "depth", "batch", "context"))
    full, _, offset = products("full", *dims)
    require(macs(full) == pretraining_macs(r, 1), "inconsistent pretraining cost")
    prefix = Counter()
    step, merge = full, Counter()
    if sweep:
        program = f"recipe-{r['recipe']}"
        observations = (
            (panel, n, y[j])
            for j, panel in enumerate(("search", "confirm"))
            for (u, n), y in zip(r["profile"], r["scores"], strict=True)
            if u not in CHECK
        )
    else:
        panel = "confirm" if r["phase"] in ("confirm", "resolution") else "search"
        if r["phase"] == "reference":
            program = "reference"
            observations = (
                (panel, n, y)
                for n, y in zip(r["steps"], r["bpb"], strict=True)
                if n != (281 if device == "cpu" else 2253)
            )
        else:
            (start,) = r["steps"]
            require(start == (2048 if device == "rocm" else 256), "unknown start")
            prefix = Counter({shape: count * start for shape, count in full.items()})
            update_batch = r.get("update_batch", r["batch"])
            step, merge, offset = products(r["arm"], *dims[:2], update_batch, dims[3])
            program = f"{r['arm']}-{r['lr']}"
            if update_batch != r["batch"]:
                program += f"-batch{update_batch}"
            observations = (
                (panel, n, y) for n, y in zip(r["checkpoints"], r["loss"], strict=True)
            )
    fixed = prefix + merge
    return curve(
        root,
        cohort=cohort,
        profile=f"{VERSION}-{device}"
        + (f"-cooldown{r['cooldown']}" if r.get("cooldown") else ""),
        program=f"{program}-{dims[0]}x{dims[1]}",
        seed=r["seed"],
        fixed=fixed,
        update=step,
        offset=offset,
        observations=observations,
    )
