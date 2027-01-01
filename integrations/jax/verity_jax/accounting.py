"""Accounting in a JAX step: every matrix product of a traced function becomes the accounted one, in both passes.

    step = replace(step, forced)      # step(...) -> out   becomes   step(salt, ...) -> out, checkpoints

XLA compiles the step around the kernels. Their programs are the shared ones of
`verity_program.constructions`. As there, they show where accounting plugs in, and are not secure.
"""

import functools

import jax
import jax.numpy as jnp
import numpy as np
from jax.extend.core import Literal
from verity_program import constructions
from verity_program.constructions import ROWS
from verity_program.frontend import Array, array, gate, scan, scan_with
from verity_program.views import array_of, beside, reshape, whole, wires

from . import lower
from .structure import matrix


# The kernels. XLA calls them and does not compile them: compiled, their rounding would be XLA's choice, and that changes from one
# version to the next. A 16-bit word is held in an int32.
def called(kernel, *shapes):
    made = [jax.ShapeDtypeStruct(*s) for s in shapes]
    return lambda *xs: jax.pure_callback(lambda *a: [np.asarray(y, m.dtype) for y, m in zip(kernel(*a), made, strict=True)], made, *xs)


@jax.jit
def forced_read(key, encoded, challenge):
    """Words, as the upper halves of float32 numbers, and the receipt for each block of their encoding."""
    blocks = (-(-key.size // ROWS**2), ROWS)
    words, receipt = called(constructions.read_on_arrays, (key.shape, jnp.int32), (blocks, jnp.int32))(key, encoded, challenge)
    return (words << 16).view(jnp.float32), receipt


@functools.partial(jax.jit, static_argnums=2)
def drawn(salt, tweak, n):
    return called(lambda s, t: [constructions.masks_on_arrays(s, t, n)], ((n,), jnp.float32))(salt, tweak)[0]


@jax.jit
def forced_matmul(x, weight, left, right):
    """The product, and the masked product it is made from."""
    made = (x.shape[0], weight.shape[1]), jnp.float32
    return tuple(called(constructions.multiply_on_arrays, made, made)(left, right, x, weight))


# Their programs.
def read_in_program(key, encoded, challenge):
    size, area = key.size, ROWS**2
    pad = [whole(lower.copy(lower.join([gate("const", param=0)] * (-size % area))))] * (size % area > 0)
    many = (size + area - 1) // area
    full = [lower.concatenate([reshape(x, (-1,)), *pad], 0) for x in (key, encoded)]

    def each(s, _, block):
        weight, receipt = constructions.read(block[:area], block[area:], s)
        return (), Array(area + ROWS, 1, lower.join([scan(lambda _, w: ((), gate("to32", w)), (), weight)[1].wires, receipt.wires]))

    made = scan_with(each, array_of(challenge), (), beside([wires(x) for x in full], many))[1]
    made = whole(made.wires, (many, area + ROWS))
    return made.along(1, 0, area).reshape((-1,))[:size], made.along(1, area, area + ROWS)


def matmul_in_program(x, weight, left, right):
    """The constructions' program, for each row."""
    (m, k), n = x.shape, weight.shape[1]

    def row(shared, _, x):
        left, right, weight = shared
        return (), constructions.multiply(left, right, x, weight)

    made = scan_with(row, (*map(array_of, (left, right, weight)),), (), Array(m, array(k), wires(x)))[1]
    made = whole(made.wires, (m, 2, n))
    return made.along(1, 0, 1), made.along(1, 1, 2)


lower.SUPPLIED |= {
    "forced_read": lambda e, *xs: read_in_program(*xs),
    "drawn": lambda e, salt, tweak: [whole(constructions.masks(*map(wires, (salt, tweak)), e.outvars[0].aval.size).wires)],
    "forced_matmul": lambda e, *xs: matmul_in_program(*xs),
}


# What a step computes. These compose the kernels, and nothing else says how.
def forced(salt, site, x, weight):
    """A matrix product and its checkpoint. `site` is the product's number in its step."""
    k, n = weight.shape
    masks = drawn(salt, site, k + k * n)
    return forced_matmul(x, weight, masks[:k], masks[k:].reshape(k, n))


def reads(stored, challenge):
    """Weights from what is held instead of them, and a receipt for each."""
    flat, top = jax.tree.flatten(stored, is_leaf=lambda x: isinstance(x, tuple) and len(x) == 2)
    made = [forced_read(key.ravel(), encoded.ravel(), challenge) for key, encoded in flat]
    return top.unflatten([w.reshape(key.shape) for (w, _), (key, _) in zip(made, flat)]), [r for _, r in made]


def encode(weight, draw):
    """A key, and the key less the weight, as 16-bit words. The weight is rounded to them."""
    key = draw.integers(0, 1 << 16, weight.shape, np.int32)
    words = np.asarray(jnp.asarray(weight, jnp.bfloat16).view(jnp.uint16), np.int32)
    return jnp.asarray(key), jnp.asarray((key - words) & 0xFFFF)


def replace(fn, product):
    """`fn` with product(salt, site, a, b) -> y, *answers for each matrix product in its trace, and the answers as well."""

    def accounted(salt, *args):
        graph, out = jax.make_jaxpr(fn, return_shape=True)(*args)
        made, _, answers = evaluate(graph, jax.tree.leaves(args), salt, jnp.int32(0), product)
        return jax.tree.unflatten(jax.tree.structure(out), made), answers

    return accounted


def evaluate(graph, args, salt, site, product):
    g, answers = graph.jaxpr, []
    env = dict(zip((*g.constvars, *g.invars), (*graph.consts, *args), strict=True))

    def get(v):
        return jnp.asarray(v.val, v.aval.dtype) if isinstance(v, Literal) else env[v]

    for e in g.eqns:
        xs, p = list(map(get, e.invars)), e.params
        if e.primitive.name == "dot_general" and matrix(e)[1] == 1:
            (m, k, n), _, (left, right) = matrix(e)
            y, *more = product(salt, site, xs[0].transpose(left).reshape(m, k), xs[1].transpose(right).reshape(n, k).T)
            ys, site = [y.reshape(e.outvars[0].aval.shape)], site + 1
            answers.append(more)
        elif e.primitive.name == "scan":
            s, c = p["num_consts"], p["num_carry"]

            def body(state, item, inner=p["jaxpr"], shared=xs[:s], c=c):
                out, at, more = evaluate(inner, [*shared, *state[1], *item], salt, state[0], product)
                return (at, out[:c]), (out[c:], more)

            (site, state), (ys, more) = jax.lax.scan(body, (site, xs[s : s + c]), xs[s + c :], p["length"], p["reverse"])
            ys, _ = [*state, *ys], answers.append(more)
        elif e.primitive.name == "jit" and p["name"] not in lower.SUPPLIED:
            ys, site, more = evaluate(p["jaxpr"], xs, salt, site, product)
            answers.append(more)
        else:
            ys = e.primitive.bind(*xs, **p)
            ys = ys if e.primitive.multiple_results else [ys]
        env.update(zip(e.outvars, ys, strict=True))
    return list(map(get, g.outvars)), site, answers
