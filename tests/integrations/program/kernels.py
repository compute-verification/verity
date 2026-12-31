"""Check the saved circuits against `library/circuits`, or write them again. Usage: kernels.py [write]"""
import json
import lzma
import sys
import warnings

import library  # sets the path
import layers
from circuit_check import targets
from verity_program import frontend, gates, kernels
from verity_program.library import Library


#: the operations that `calibration/training/training_slowdown/gates.py` prices
PRICED = ("HopperBF16WgmmaDot16_v2", "BlackwellE4m3QmmaDot32_v2", "BlackwellE5m2QmmaDot32_v2", "BlackwellNvf4OmmaDot64_v2",
          "HopperTf32WgmmaDot8_v2", "F32Fma_v4", "Bf16MulBf16_v2", "Bf16Add_v2")


def files():
    """The circuits of each file, by name."""
    for name in sorted({name for name, _ in gates.PRICES.values() if name}):
        yield name, {name: library.circuit(name)}
    yield "layers", layers.circuits()
    yield "prices", {name: library.circuit(name) for name in PRICED}


def translated(circuits):
    with frontend.BUILDING:
        made = Library()
        frontend.MODULE = made.module
        try:
            held = {name: made.define(fn)[0] for name, fn in circuits.items()}
            return made.family, list(made.module.defs), held
        finally:
            frontend.MODULE = None


def main(write=None):
    warnings.simplefilter("ignore")
    targets.load_registries()
    names, wrong = {}, []
    for file, circuits in files():
        family, defs, held = translated(circuits)
        data = frontend.write(family, defs)
        names[file] = dict(circuits=held, calls=family.tags)
        path = kernels.FOLDER / f"{file}.bin.xz"
        if write:
            path.write_bytes(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
        elif lzma.decompress(path.read_bytes()) != data or kernels.names()[file] != names[file]:
            wrong.append(file)
        print(file, len(circuits), "circuits", len(data), "bytes", flush=True)
    if write:
        (kernels.FOLDER / "names.json").write_text(json.dumps(names, indent=0) + "\n")
    else:
        assert kernels.names().keys() == names.keys()
    sys.exit(f"changed: {wrong}" if wrong else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
