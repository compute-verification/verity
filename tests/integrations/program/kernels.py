"""Check the saved circuits of the float operations against `library/circuits`. Usage: kernels.py [write]"""
import json
import lzma
import sys
import warnings

import library  # sets the path
from circuit_check import targets
from verity_program import frontend, gates, kernels
from verity_program.library import translate


def main(write=None):
    warnings.simplefilter("ignore")
    targets.load_registries()
    names, wrong = {}, []
    for name in sorted({name for name, _ in gates.PRICES.values() if name}):
        family, defs = translate(library.circuit(name))
        data = frontend.write(family, defs)
        names[name] = family.tags
        file = kernels.FOLDER / f"{name}.bin.xz"
        if write:
            file.write_bytes(lzma.compress(data, preset=9 | lzma.PRESET_EXTREME))
        elif lzma.decompress(file.read_bytes()) != data or kernels.names()[name] != family.tags:
            wrong.append(name)
        print(name, len(data), "bytes")
    if write:
        (kernels.FOLDER / "names.json").write_text(json.dumps(names, indent=0) + "\n")
    else:
        assert kernels.names().keys() == names.keys()
    sys.exit(f"changed: {wrong}" if wrong else 0)


if __name__ == "__main__":
    main(*sys.argv[1:])
