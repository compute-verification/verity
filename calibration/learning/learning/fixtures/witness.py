"""Additional joint upper bounds from user-supplied PyTorch decoders."""

from dataclasses import dataclass
from itertools import chain
from typing import Callable

from . import regression, require
from .measure import columns


@dataclass(frozen=True)
class Witness:
    decode: Callable
    advice: Callable | None = None
    targets: tuple[int, ...] | None = None


def first_update(theta, x, y):
    """For the comparison attack, both learners start at zero and use lr=1/4."""
    return (y.T @ x) * 0.25


def reconstruct(r, witness):
    """Match a single fixed decoder to actual weight wires over the whole input domain."""
    from .sweep import imports

    imports()
    import torch
    from verity_torch.frontend.derive import derive
    from verity_torch.frontend.rules.training import training_rules
    from verity_vllm.definitions.numerics.serve3_reference import materialize

    from verity.circuits import codec

    from .capture import compile_program

    if not isinstance(witness, Witness):
        witness = Witness(witness)
    advice_bits = 0
    decoder = None
    matches = None
    evidence = {}
    for design, cases in r["trials"].items():
        _, missing = columns(r, cases)
        advice = []
        for batch, case in zip(regression.inputs(r["d"], design), cases, strict=True):
            theta = regression.start(r["d"])[0].weight.detach()
            args = (theta, *batch)
            free_words = list(
                chain.from_iterable(regression.input_words(theta, batch, r["n"]))
            )
            require(
                case["words"][: len(r["free"])] == free_words,
                "witness inputs disagree with learner",
            )
            if witness.advice is not None:
                extra = witness.advice(*(t.clone() for t in args))
                require(
                    isinstance(extra, torch.Tensor) and extra.dtype == torch.float32,
                    "advice must be an FP32 tensor",
                )
                args += (extra.detach(),)
                advice.append(regression.bits(extra))
                advice_bits = 32 * extra.numel()
            shape = [tuple(t.shape) for t in args]
            if decoder is None:
                signature = shape
                decoder = derive(
                    witness.decode, args, mode="reference", rules=training_rules()
                )
                key, raw, costs = compile_program(decoder)
                gates = costs[codec.descriptor_id(decoder.circuit.root)].gates
                require(
                    decoder.input_gates == sum(t.numel() for t in args),
                    "unexpected decoder inputs",
                )
                outputs = decoder.circuit.root_outputs()
                matches = [set(r["weights"]) for _ in outputs]
                if witness.targets is not None:
                    require(
                        len(witness.targets) == len(outputs),
                        "target count differs from decoder output width",
                    )
                    for options, target in zip(matches, witness.targets):
                        options.intersection_update([target])
            require(signature == shape, "decoder input shape changed")
            with torch.no_grad():
                result = witness.decode(*(t.clone() for t in args))
            require(
                isinstance(result, torch.Tensor) and result.dtype == torch.float32,
                "decoder must return one FP32 tensor",
            )
            tab = materialize(decoder, [regression.bits(t) for t in args])
            actual = [int(tab[i]) for i in outputs]
            require(
                actual and actual == regression.bits(result),
                "decoder circuit disagrees with PyTorch",
            )
            weights = dict(
                zip(r["weights"], case["words"][len(r["free"]) :], strict=True)
            )
            for options, value in zip(matches, actual, strict=True):
                options.intersection_update(w for w, v in weights.items() if v == value)
                require(
                    options, "decoder output does not reconstruct a fixed weight wire"
                )
        evidence[design] = {"advice": advice, "missing": sorted(missing)}
    targets = set().union(*matches)
    require(
        any(targets.intersection(t["missing"]) for t in evidence.values()),
        "decoder only recovers free weights",
    )
    for t in evidence.values():
        uncovered = set(t.pop("missing")) - targets
        t["covered_fmas"] = sum(m[2] not in uncovered for m in r["macs"])
        t["phi3_upper_bits"] = {
            str(q): advice_bits
            for q in (50, 90, 100)
            if 100 * t["covered_fmas"] >= q * len(r["macs"])
        }
    return {
        "circuit": r["id"],
        "decoder": key,
        "gates": gates,
        "advice_bits": advice_bits,
        "output_wires": [sorted(x) for x in matches],
        "fmas": len(r["macs"]),
        "domains": evidence,
    }, raw
