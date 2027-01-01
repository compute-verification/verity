"""Run a program on bits on one input with `bitrun.c`, where Lean's `execute`, which also builds the circuit, needs too much memory.
`on_gpu.py --lean` compares the two."""
import ctypes
import pathlib
import subprocess
import tempfile

import numpy as np

from verity_program.lower import frontend_size

FORMS = ["prim", "ret", "let", "branch", "scan", "annotate"]
SOURCE = pathlib.Path(__file__).with_name("bitrun.c")


def library():
    if not hasattr(library, "made"):
        folder = library.folder = tempfile.TemporaryDirectory()
        subprocess.run(["cc", "-O2", "-shared", "-fPIC", "-o", f"{folder.name}/bitrun.so", str(SOURCE)], check=True)
        library.made = ctypes.CDLL(f"{folder.name}/bitrun.so")
    return library.made


def slices(runs):
    rows = [(a, n, d, *(m or (1, 0))) for a, n, d, *m in runs]
    return [len(rows), *(x for r in rows for x in r)]


class Compiled:
    def __init__(self, defs):
        self.defs, sizes, rows = defs, [], []  # the wires in and out, and the last body's own wires and state
        for form, *f in defs:
            kept = 0
            if form == "prim":
                size, fields = (f[0], 1, 0), [f[1]]
            elif form == "ret":
                held = frontend_size(f[0])
                size, fields = (held, frontend_size(f[1]), held), slices(f[2])
                kept = frontend_size(f[1][1]) if f[1][0] == "sum" else 0
            elif form == "let":
                _, out, held, kept = sizes[f[2]]
                size, fields = (sizes[f[2]][0] - sizes[f[0]][1], out, held), [f[0], f[2], *slices(f[1])]
            elif form == "branch":
                size, fields, kept = sizes[f[1]][:3], f, sizes[f[1]][3]
            elif form == "scan":
                given, made, _, state = sizes[f[1]]
                size, fields = (state + f[0] * (given - state), state + f[0] * (made - state), 0), [*f, state]
                kept = state
            else:
                *size, kept = sizes[f[1]]
                fields = [f[1]]
            sizes.append((*size, kept))
            rows.append([FORMS.index(form), *size, *fields])
        self.sizes = sizes
        self.code = np.array([x for r in rows for x in r], np.int64)
        self.start = np.cumsum([0, *map(len, rows[:-1])], dtype=np.int64)

    def __call__(self, x, memory=1 << 28):
        """The output bits, and the gates computed."""
        x, (given, made, *_), count = np.ascontiguousarray(x, np.uint8), self.sizes[-1], ctypes.c_int64()
        assert len(x) == given, f"{len(x)} bits for {given} wires"
        out, room, at = np.empty(made, np.uint8), np.empty(memory, np.uint8), lambda a: a.ctypes.data_as(ctypes.c_void_p)
        bad = library().execute(at(self.code), at(self.start), ctypes.c_int64(len(self.defs) - 1), at(x), at(out), at(room),
                                ctypes.c_int64(memory), ctypes.byref(count))
        assert not bad, "out of memory" if bad == 1 else "a gate that is not Core's"
        return out, count.value
