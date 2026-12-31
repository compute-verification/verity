"""Count what a program does from its definitions, without running or expanding it. A loop's body is counted once."""
from collections import Counter
from .gates import PRICES


def measure(family, defs, branches=False):
    """How often each gate runs in the whole program, and in the calls of each name (the calls inside them included).

    A branch's count depends on the run. With `branches`, it is the larger arm's, so the total is an upper bound."""
    gates, calls = [], []
    for form, *f in defs:
        g, c = Counter(), {}

        def also(d, times=1):
            for op, n in gates[d].items():
                g[op] += n * times
            for tag, (runs, inside) in calls[d].items():
                old, sums = c.get(tag, (0, Counter()))
                c[tag] = old + runs * times, sums + Counter({op: n * times for op, n in inside.items()})
        if form == "prim":
            op, n = family.work(*f)
            g[op] = n
        elif form == "let":
            also(f[0]), also(f[2])
        elif form == "annotate":
            also(f[1])
            tag = family.tags[f[0]]
            # A name inside itself is counted once, for the outer call.
            c[tag] = 1, g.copy()
        elif form == "scan":
            also(f[1], f[0])
        elif form == "branch":
            if not branches:
                raise NotImplementedError("the count of a branch depends on the run")
            also(max(f[1:], key=lambda d: sum(gates[d].values())))
        gates.append(g), calls.append(c)
    return gates[-1], calls[-1]


def price(gates):
    """Two-input Boolean gates, by the library circuit that each gate stands for. Gates without a price are left out:
    `unpriced` names them."""
    out = Counter()
    for op, n in gates.items():
        name, cost = PRICES.get(op, (None, 0))
        if cost:
            out[name] += n * cost
    return out


def unpriced(gates):
    return {op: n for op, n in sorted(gates.items()) if op not in PRICES}
