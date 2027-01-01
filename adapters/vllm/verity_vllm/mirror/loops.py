"""Find a traced model's layers, and the loops over them.

PyTorch notes which module each operation came from, and models keep their layers in a numbered list. So the trace is cut
where the number changes. A run of layers becomes a loop when every copy is the same operations on the same shapes, and
each value a copy reads is one of these:

- shared: the same value for every copy, such as the position
- item: an input of the model that differs by copy, such as weights and caches
- carried: made at the same place in the copy before

Every operation and every operand is compared, so a loop is exactly the copies it replaces. Layers that alternate become a
loop over the pattern. A layer that matches no neighbour is written out once.
"""
import dataclasses, itertools, re
import torch
from torch.fx import Node


@dataclasses.dataclass
class Layer:
    nodes: list
    reads: list  # values from outside
    outs: list   # values used outside


@dataclasses.dataclass
class Loop:
    body: list     # the first copy's layers. They stand for every copy
    copies: list   # each copy's operations, in order
    shared: list
    carried: list  # (what the first copy reads, where in a copy the next value is made)
    items: list    # by copy
    made: list     # where in a copy the values used after the loop are made


def tensors(node):
    """What a value is: the shape and type of each tensor in it. A dimension that varies is given by its formula."""
    val = node.meta.get("val")
    if isinstance(val, (list, tuple)):
        return tuple((tuple(map(str, t.shape)), str(t.dtype)) for t in val)
    return (tuple(map(str, val.shape)), str(val.dtype)) if isinstance(val, torch.Tensor) else None


def home(node):
    """The numbered list and position of the outermost numbered module an operation ran in."""
    for path, _ in (node.meta.get("nn_module_stack") or {}).values():
        if found := re.match(r"(.*?)\.(\d+)(\.|$)", path):
            return found[1], int(found[2])


def form(nodes):
    """The operations with names removed, and the outside values they read, in order of first use."""
    place, reads = {n: i for i, n in enumerate(nodes)}, {}

    def plain(x):
        if isinstance(x, Node):
            if x in place:
                return "made", place[x]
            if tensors(x) is None:
                return "size", str(x.meta["val"])
            return "read", reads.setdefault(x, len(reads))
        if isinstance(x, (list, tuple)):
            return tuple(map(plain, x))
        return type(x).__name__, str(x)
    ops = tuple((str(n.target), plain(n.args), plain(sorted(n.kwargs.items())), tensors(n)) for n in nodes)
    return (ops, tuple(map(tensors, reads))), list(reads)


def computes(node):
    """Not a size or an assertion, which a program has no use for."""
    return node.op == "call_function" and tensors(node) and "_assert" not in str(node.target)


def used_outside(nodes, inside=None):
    """Where in these operations the values read by others, or returned by the model, are made."""
    inside = inside or set(nodes)
    return [i for i, n in enumerate(nodes) if any((computes(u) or u.op == "output") and u not in inside for u in n.users)]


def link(copies, given=()):
    """The loop over these copies, or None when one reads something a loop cannot give it. A copy is a list of layers.
    `given` are values made before all of them."""
    flat = [[n for layer in c for n in layer] for c in copies]
    forms, reads = zip(*map(form, flat))
    if len(set(forms)) > 1:
        return None
    place = [{n: i for i, n in enumerate(c)} for c in flat]
    shared, carried, items = [], [], []
    for slot in zip(*reads):
        before = {p.get(n) for p, n in zip(place, slot[1:])}
        if len(set(slot)) == 1:
            shared.append(slot[0])
        elif len(before) == 1 and None not in before:
            carried.append((slot[0], *before))
        elif all(n.op == "placeholder" or n in given for n in slot):
            items.append(slot)
        else:
            return None
    # Each copy's weights, then its caches, whose length varies.
    items.sort(key=lambda slot: any(not d.isdigit() for d in tensors(slot[0])[0]))
    body, start = [], 0
    for layer in copies[0]:
        stop = start + len(layer)
        # A value one copy hands on may stay inside another. The body hands on all of them.
        outs = sorted({i for c in flat for i in used_outside(c[start:stop])})
        body.append(Layer(layer, form(layer)[1], [layer[i] for i in outs]))
        start = stop
    inside, last = {n for c in flat for n in c}, {i for _, i in carried}
    made = {i for c in flat for i in used_outside(c, inside) if not (c is flat[-1] and i in last)}
    return Loop(body, flat, shared, carried, [list(c) for c in zip(*items)] or [[] for _ in flat], sorted(made))


def fold(layers, given=()):
    """Loops over neighbouring layers, each chosen to cover the most copies. What is left stays as it is."""
    forms, i = [form(l)[0] for l in layers], 0
    while i < len(layers):
        found = []
        for period in range(1, (len(layers) - i) // 2 + 1):
            n = 1
            while forms[i:i + period] == forms[i + n * period:i + (n + 1) * period]:
                n += 1
            if n > 1:
                found.append(((n - 1) * period, -period, n))
        for _, period, n in sorted(found, reverse=True):
            if loop := link([layers[i + k * -period:i + (k + 1) * -period] for k in range(n)], given):
                yield loop
                i += n * -period
                break
        else:
            yield Layer(layers[i], form(layers[i])[1], [layers[i][k] for k in used_outside(layers[i])])
            i += 1


def parts(graph, given=(), only=None):
    """The trace in order, as operations, layers and loops: all of it but what is `given`, or `only` some of it."""
    steps = [n for n in list(graph.nodes) if computes(n) and n not in given and (only is None or n in only)]
    cut = [(where, list(ns)) for where, ns in itertools.groupby(steps, home)]
    for listed, run in itertools.groupby(cut, lambda c: c[0] and c[0][0]):
        nodes = [ns for _, ns in run]
        yield from fold(nodes, given) if listed else itertools.chain(*nodes)
