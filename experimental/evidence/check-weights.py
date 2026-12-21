"""Independently check Core's two one-bit MACs. Python 3.10+, standard library."""
from itertools import combinations, combinations_with_replacement, product
import json
import sys


def require(test, message):
    if not test:
        raise ValueError(message)


def check(case):
    version, gates, outputs, parts = case["circuit"]
    require(version == 1 and parts is None, "circuit format")
    macs = case["macs"]
    require(case["inputs"] == ["theta", "x", "a"] and outputs == [7], "ports")
    rows = []
    for inputs in product([False, True], repeat=3):
        row = []
        for i, gate in enumerate(gates):
            if i < 3:
                require(gate is None, "input node")
                row.append(inputs[i])
            else:
                op, src = gate
                require(all(0 <= j < i for j in src), "noncausal wire")
                l, r = (row[j] for j in src)
                row.append({1: l & r, 2: l ^ r}[op])
        theta, x, a = inputs
        require(row[7] == (((theta ^ x) & a) ^ ((theta & x) ^ a)), "output")
        rows.append(row)
    require(rows == case["traces"], "Lean trace mismatch")
    used = set()
    for mac in macs:
        mul, add = mac["gates"]
        require(gates[mul][0] == 1 and gates[add][0] == 2, "MAC")
        require(mul in gates[add][1] and mac["weight"] == gates[mul][1][:1], "roles")
        require(used.isdisjoint({mul, add}), "double charge")
        used.update((mul, add))
    require(len(gates) - 3 == 5 and len(used) == 4, "price")

    # A wire is an eight-bit truth table. A fixed decoder simultaneously
    # serves all eight inputs. Advice can be any table. For these weights,
    # one extra table always suffices, so only zero advice needs a search.
    cols = [sum(bit << i for i, bit in enumerate(column)) for column in zip(*rows)]
    free = {0, 255, *cols[:3]}
    require(len({cols[i] for mac in macs for i in mac["weight"]} - free) <= 1, "fixture changed")
    results = {}
    for c in (0, 1):
        sets = [free]
        if c:
            sets.extend(free | {z} for l, r in combinations_with_replacement(free, 2)
                        for z in (l ^ r, l & r))
        for denom in (2, 1):
            eligible = [{cols[i] for m in subset for i in m["weight"]}
                        for n in range(1, len(macs) + 1) for subset in combinations(macs, n)
                        if denom * sum(len(m["gates"]) for m in subset) >= len(used)]
            results[f"gates={c},share=1/{denom}"] = min(len(goal - s) for goal in eligible for s in sets)
    require(list(results.values()) == [0, 1, 0, 0], "joint recovery frontier")
    return results


if __name__ == "__main__":
    print(json.dumps(check(json.load(sys.stdin)), sort_keys=True))
