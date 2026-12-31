"""A dataset of programs, and one analysis for any of them.

A program in the dataset is two files: `NAME.bin`, the program as Core reads it, and `NAME.json`, what it is: its kind
(training, inference or kernel), where it came from, its settings, how far it has been checked, and the names of its
calls, which a program file numbers but does not name. Anything that writes programs can add to a dataset with `save`.

    python -m verity_program.dataset index DIR      one line for each program, with its analysis, into DIR/index.jsonl
    python -m verity_program.dataset show FILE.bin  the analysis of one program
"""
import json
import sys
from collections import Counter
from pathlib import Path

from .count import measure, price, unpriced
from .frontend import read
from .gates import bits, scalars

FAMILIES = {f.id: f for f in (scalars(), bits())}
#: what each kind of check means, weakest first
CHECKS = ("written", "runs in Lean", "agrees with its source", "exact on CPU")


def save(folder, name, family, defs, **about):
    """Write one program and what it is. `about` holds its kind, source, settings and check."""
    from .frontend import write

    path = Path(folder) / name
    path.parent.mkdir(parents=True, exist_ok=True)
    folder = Path(folder)
    (folder / f"{name}.bin").write_bytes(write(family, defs))
    (folder / f"{name}.json").write_text(json.dumps({**about, "family": family.id, "names": list(family.tags)}, indent=1))


def analyze(data, names=()):
    """What a program file does, read off its definitions without running it. A loop's body is counted once."""
    number, defs = read(data)
    family = FAMILIES[number]
    family.tags = list(names) or [f"call {i}" for i in range(1 + max((d[1] for d in defs if d[0] == "annotate"), default=0))]
    forms = Counter(d[0] for d in defs)
    gates, calls = measure(family, defs, branches=True)
    priced = price(gates)
    total = sum(priced.values())
    matmul = priced.get("F32Fma_v1", 0)
    return dict(
        bytes=len(data),
        definitions=len(defs),
        forms=dict(forms),
        upper_bound=bool(forms["branch"]),
        gates=dict(gates.most_common()),
        boolean_gates=total,
        unpriced=unpriced(gates),  # gates counted above at nothing, such as the scheduler's integer steps
        # Matrix multiplication shows as fused multiply-adds. A program that multiplies and adds separately, as vLLM's
        # traces do, has no share here.
        matmul_share=matmul / total if total and matmul else None,
        by_call={
            name: dict(calls=n, boolean_gates=sum(price(inside).values()))
            for name, (n, inside) in sorted(calls.items(), key=lambda kv: -sum(price(kv[1][1]).values()))
        },
    )


def index(folder):
    folder = Path(folder)
    rows = []
    for meta in sorted(folder.rglob("*.json")):
        program = meta.with_suffix(".bin")
        if not program.exists():
            continue
        about = json.loads(meta.read_text())
        found = analyze(program.read_bytes(), about.get("names", ()))
        rows.append({"name": str(program.relative_to(folder).with_suffix("")),
                     **{k: v for k, v in about.items() if k != "names"}, **found})
    with (folder / "index.jsonl").open("w") as f:
        for row in rows:
            f.write(json.dumps(row) + "\n")
    return rows


def main(argv):
    command, path = argv
    if command == "index":
        for row in index(path):
            print(row["name"], row.get("kind"), f"{row['boolean_gates']:.3e}", row["bytes"])
    elif command == "show":
        meta = Path(path).with_suffix(".json")
        names = json.loads(meta.read_text()).get("names", ()) if meta.exists() else ()
        print(json.dumps(analyze(Path(path).read_bytes(), names), indent=1))
    else:
        raise SystemExit(__doc__)


if __name__ == "__main__":
    main(sys.argv[1:])
