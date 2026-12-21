"""Literal FP32 dot covers for saved matrix shapes. No execution or model imports."""

from .. import require


def cuts(shape, c, fma, qw, qa):
    """Cover every dot by row or column cuts, including short final tiles.

    Rates are 1/q bits per Boolean gate. An oversized dot can always be
    left uncovered. Each piece uses one literal vector plus one per dot.
    """
    m, d, n = shape
    require(min(m, d, n, c, fma, qw, qa) > 0, "positive dimensions and prices required")
    width = c // (d * fma)
    if not width:
        return m * d * n * fma

    def cap(k, q):
        return min(k * d * fma, 32 * d * (1 + k) * q)

    def split(size, q):
        copies, tail = divmod(size, width)
        return copies * cap(width, q) + (cap(tail, q) if tail else 0)

    return min(m * split(n, qw), n * split(m, qa))
