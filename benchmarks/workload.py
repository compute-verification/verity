"""The requests every serving benchmark sends and when: an input dataset under a timing rule, both named by parameters."""

from __future__ import annotations

import re
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import input_datasets

from benchmarks.bench import Parameter, Refused

#: a benchmark's workload parameters and their defaults: the dataset, its split ("" for all of it), the timing rule
#: (`at-once`, or `rate` at ``rate`` requests a second) and the timing's seed
PARAMETERS: dict[str, Parameter] = {"dataset": "glm53_requests_1_8_2", "split": "", "timing": "at-once", "rate": 0.0,
                                    "timing_seed": 0}


@dataclass(frozen=True)
class Workload:
    """``requests``: each request's arrival in seconds from the start and its body, in order; ``identity``: what pins
    both (`Measured.dataset`)."""

    identity: str
    requests: tuple[tuple[float, dict[str, Any]], ...]


SPELLED = re.compile(r"([1-9]\d*)x([1-9]\d*)(?:-([1-9]\d*))?x([1-9]\d*)(?:-([1-9]\d*))?")
"""A token-requests dataset spelled by its sizes, ``RxPxO``: R requests of P prompt token ids each decoding exactly O,
greedily. P or O may be a range ``LO-HI``, each request's length then uniform in it: requests of mixed sizes."""


def spelled(text: str, vocabulary: int, seed: int) -> input_datasets.Dataset | None:
    """The dataset ``text`` spells (`SPELLED`), its token ids below ``vocabulary`` generated from ``seed``; None where it
    spells none."""
    m = SPELLED.fullmatch(text)
    if m is None:
        return None
    r, p, p_hi, o, o_hi = (None if g is None else int(g) for g in m.groups())
    if (p_hi is not None and p_hi < p) or (o_hi is not None and o_hi < o):
        raise input_datasets.Refused("unknown-dataset", f"{text}: a range LO-HI has LO at most HI")
    return input_datasets.generated("completion-requests", {
        "generator": "token-requests", "version": 1, "seed": seed, "parameters": {
            "count": r, "token_ids": [0, vocabulary], "prompt_tokens": [p, p_hi or p], "output_tokens": [o, o_hi or o],
            "sampling": {"temperature": 0.0, "top_p": 1.0, "ignore_eos": True}}})


def workload(p: Mapping[str, Parameter], vocabulary: int | None = None, seed: int = 0) -> Workload:
    """The workload ``p``'s `PARAMETERS` name: a dataset by its name, or `SPELLED` where ``vocabulary`` is given.
    Refused, naming the parameter, where the dataset, split or rule is not one."""
    try:
        dataset = spelled(str(p["dataset"]), vocabulary, seed) if vocabulary is not None else None
        if dataset is not None and p["split"]:
            raise input_datasets.Refused("unknown-split", f"a spelled dataset has no split {p['split']!r}")
        dataset = dataset or input_datasets.open(str(p["dataset"]), str(p["split"]) or None)
    except input_datasets.Refused as e:
        raise Refused(f"--dataset {p['dataset']} --split {p['split']!r}: {e}") from e
    if p["timing"] == "at-once":
        timed = dataset.timed("at-once")
    elif p["timing"] == "rate" and float(p["rate"]) > 0:
        timed = dataset.timed("rate", seed=int(p["timing_seed"]), rate=float(p["rate"]))
    else:
        raise Refused(f"--timing {p['timing']} --rate {p['rate']}: at-once, or rate with a positive --rate")
    return Workload(timed.identity, tuple((float(t), dict(body)) for t, body in timed))
