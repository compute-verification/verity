"""The scalar routines on words: a Boolean Definition of `operations.math` at a binding as one word primitive, its
evaluator the routine's reference and its Boolean version that Definition (`word`). A word body calls these; lifted to
bits (`verity.circuits.ops.boolean.versions`), each Call is the Boolean Definition's."""
from __future__ import annotations

import importlib
import re
from types import SimpleNamespace

import numpy as np
from verity.circuits import boolean as BL
from verity.circuits.defs import CompositeDefinition, PrimitiveDefinition, SpecializedDefinition, bind
from verity.circuits.ops.fp32 import bits_of
from verity.circuits.ops.prims import const
from verity.circuits.types import Value

__all__ = ["BF16", "BIT", "E4M3", "E8M0", "F32", "I32", "boolean_families", "f32c", "on_bits", "word"]

BIT, BF16, F32, I32 = Value(1), Value(16), Value(32), Value(32)
E4M3 = E8M0 = Value(8)

#: the modules whose ``ROUTINES`` hold the references, by Definition name
_REFERENCES = ("operations.math.float_reference", "operations.math.int_reference", "operations.math.libdevice_reference")
#: word primitive id -> (the primitive, the bound Boolean Definition it computes)
_WORDS: dict[str, tuple[PrimitiveDefinition, SpecializedDefinition]] = {}


def f32c(x: float) -> PrimitiveDefinition:
    """The constant f32 word nearest ``x``."""
    return const(32, bits_of(np.float32(x)))


def _camel(value) -> str:
    return "".join(part.capitalize() for part in str(value).split("_"))


def _suffix(statics: dict) -> str:
    """The binding in a name: each value in camel case, a flag by its static's name when set."""
    return "".join(_camel(k) * v if isinstance(v, bool) else _camel(v) for k, v in statics.items())


def _reference(name: str):
    for module in _REFERENCES:
        table = importlib.import_module(module).ROUTINES
        if name in table:
            return table[name]
    raise KeyError(f"{name} has no reference in {', '.join(_REFERENCES)}")


def word(boolean: CompositeDefinition, **statics) -> PrimitiveDefinition:
    """``boolean`` at ``statics`` as a word primitive, `<Name>Word<binding>`: one output word per call, each parameter a
    word. One primitive per binding."""
    bound = bind(boolean, **statics)
    name = f"{boolean.name}Word{_suffix({k: statics[k] for k in boolean.statics})}"
    hit = _WORDS.get(f"{name}_v{boolean.version}")
    if hit is not None:
        return hit[0]
    params, ret = bound.signature()
    types = [BL.word_type(t) for _, t in params] + [BL.word_type(ret)]
    if not all(isinstance(t, Value) for t in types):
        raise TypeError(f"{bound.id}: a word primitive takes and returns single words")
    S = SimpleNamespace(**statics)

    def evaluate(*x: int) -> int:
        return int(_reference(boolean.name)(S, *(np.array([v], np.uint64) for v in x))[0])

    p = PrimitiveDefinition(name, boolean.version, tuple((n, t) for (n, _), t in zip(params, types)), types[-1], evaluate,
                            doc=f"{bound.id} on words: {boolean.doc}", conformance=boolean.conformance)
    _WORDS[p.id] = (p, bound)
    return p


def on_bits(primitive: PrimitiveDefinition) -> SpecializedDefinition:
    """The bound Boolean Definition a primitive `word` made computes."""
    return _WORDS[primitive.id][1]


def boolean_families() -> tuple:
    """The Boolean version of each word primitive `word` made, for `versions.catalog_loader`."""
    return ((re.compile(r"^\w+Word\w*_v\d+$"), lambda m: _WORDS[m[0]][1] if m[0] in _WORDS else None),)
