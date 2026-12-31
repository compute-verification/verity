"""The measurement against values worked out by hand, and against every gate."""

import pytest
import synthetic as SY
from verity_program import frontend
from verity_program.products import measure


def test_net_by_hand():
    found = measure(*SY.program(), SY.PRODUCTS)
    assert {k: found[k] for k in SY.NET} == SY.NET


@pytest.mark.parametrize("shapes", [(4, 2), (2, 5), (6, 1)])
def test_against_every_gate(shapes):
    n, turns = shapes

    def f(x, w, xs, one):
        h = SY.lin(x, w)
        again = SY.lin(frontend.concat(frontend.Array(n, SY.LANE, frontend.pack(h))), w)
        return h, again, SY.lin_scan(xs, one)
    given = [frontend.array(*s) for s in ((n, SY.LANE), (n, frontend.array(n, SY.LANE)), (turns, frontend.array(2, SY.LANE)),
                                          (2, SY.LANE))]
    family, defs = SY.program(f, *given)
    want, split = SY.gate_by_gate(family, defs, sum(map(frontend.size, given)), SY.PRODUCTS)
    found = measure(family, defs, SY.PRODUCTS)
    assert ({k: found[k] for k in want}, found["split"]["halves"]) == (want, split)


def test_net_against_every_gate():
    family, defs = SY.program()
    want, split = SY.gate_by_gate(family, defs, frontend.size(frontend.shape(SY.SHAPES)), SY.PRODUCTS)
    found = measure(family, defs, SY.PRODUCTS)
    assert ({k: found[k] for k in want}, found["split"]["halves"]) == (want, split)


def test_a_product_that_shares_every_gate_is_refused():
    @frontend.named("dot")
    def mixed(state, a, b):
        x = SY.xor(SY.and_(a[0][0], a[1][0]), SY.and_(b[0][0], b[1][0]))
        return SY.xor(state[0], x), state[1]

    @frontend.named("lin")
    def lin(x, w):
        return mixed((SY.zero(), SY.zero()), x, w)
    with pytest.raises(ValueError, match="no gate of its own"):
        measure(*SY.program(lin, *[frontend.array(2, SY.LANE)] * 2), SY.PRODUCTS)
