"""The requests every serving benchmark sends and when: an input dataset under a timing rule, both named by parameters."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

import input_datasets

from benchmarks.next.bench import Parameter, Refused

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


def workload(p: Mapping[str, Parameter]) -> Workload:
    """The workload ``p``'s `PARAMETERS` name. Refused, naming the parameter, where the dataset, split or rule is not
    one."""
    try:
        dataset = input_datasets.open(str(p["dataset"]), str(p["split"]) or None)
    except input_datasets.Refused as e:
        raise Refused(f"--dataset {p['dataset']} --split {p['split']!r}: {e}") from e
    if p["timing"] == "at-once":
        timed = dataset.timed("at-once")
    elif p["timing"] == "rate" and float(p["rate"]) > 0:
        timed = dataset.timed("rate", seed=int(p["timing_seed"]), rate=float(p["rate"]))
    else:
        raise Refused(f"--timing {p['timing']} --rate {p['rate']}: at-once, or rate with a positive --rate")
    return Workload(timed.identity, tuple((float(t), dict(body)) for t, body in timed))
