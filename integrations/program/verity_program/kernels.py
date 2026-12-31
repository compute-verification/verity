"""Circuits saved as programs on bits: the float operations, and the GPU kernels that calibration measures.

`library/programs/kernels` holds the files. Circuits in one file share their definitions, and each is found by its name.
`names.json` says for each file which definition each circuit is, and the names of the calls in it.
`tests/integrations/program/kernels.py` checks the files against `library/circuits`, or writes them again.
"""
import json
import lzma
from functools import cache
from pathlib import Path

from . import frontend, gates

FOLDER = Path(__file__).parents[3] / "library/programs/kernels"


@cache
def names():
    return json.loads((FOLDER / "names.json").read_text())


@cache
def read(file):
    number, defs = frontend.read(lzma.decompress((FOLDER / f"{file}.bin.xz").read_bytes()))
    assert number == 1, "not a program on bits"
    return defs


def load(name):
    """The family and definitions of a circuit. The last definition is the circuit."""
    for file, held in names().items():
        if name in held["circuits"]:
            family = gates.bits()
            family.tags = list(held["calls"])
            return family, frontend.reachable(read(file), held["circuits"][name])
    raise KeyError(name)


def include(module, name):
    """Add a circuit to a module. Gives its number there, and its bits out."""
    family, defs = load(name)
    number, out = frontend.include(module, defs, tags=family.tags)
    return number, frontend.wires_of(out)
