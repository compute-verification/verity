"""The circuits that float operations stand for, saved as programs on bits.

`library/programs/kernels` holds one compressed program file for each, and `names.json` the names of the calls in them.
`tests/integrations/program/kernels.py` checks them against `library/circuits`, or writes them again.
"""
import json
import lzma
from functools import cache
from pathlib import Path

from . import frontend

FOLDER = Path(__file__).parents[3] / "library/programs/kernels"


@cache
def names():
    return json.loads((FOLDER / "names.json").read_text())


@cache
def load(name):
    """The names of a circuit's calls, and its definitions. The last one is the circuit."""
    number, defs = frontend.read(lzma.decompress((FOLDER / f"{name}.bin.xz").read_bytes()))
    assert number == 1, "not a program on bits"
    return names()[name], defs


def include(module, name):
    """Add a circuit to a module. Gives its number there, and its bits out."""
    tags, defs = load(name)
    number = []
    for form, *f in defs:
        if form == "let":
            f = number[f[0]], f[1], number[f[2]]
        elif form == "scan":
            f = f[0], number[f[1]]
        elif form == "annotate":
            f = module.family.tag(tags[f[0]]), number[f[1]]
        elif form == "ret":
            f = frontend.folded(f[0]), *f[1:]
        number.append(module.intern(form, *f))
    end = defs[-1]
    while end[0] in ("let", "annotate"):
        end = defs[end[3 if end[0] == "let" else 2]]
    return number[-1], 1 if end[0] == "prim" else frontend.wires_of(end[2])
