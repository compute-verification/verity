"""Small exhaustive checks for the Verity adapter."""

from .. import require as require


def evaluate(
    train,
    *,
    dimension=2,
    updates=2,
    rate=0.25,
    designs=("orthogonal", "triangular"),
    targets=(0.8, 0.0625),
    budgets=(0, 1),
):
    """Evaluate one in-memory PyTorch learner with no registration or file writes."""
    from . import sweep

    name = getattr(train, "__name__", "custom")
    spec = sweep.validate(
        dict(
            dimensions=[dimension],
            updates=[updates],
            rates=[rate],
            designs=list(designs),
            targets=list(targets),
            budgets=list(budgets),
        )
    )
    spec["learners"] = [name]
    run = sweep.trace()
    record, raw = run(updates, dimension, float(rate), train, spec["designs"])
    record["learner"] = name
    rows, certs = sweep.tables([record], spec)
    descriptors = {record["id"]: raw}
    return {
        "rows": rows,
        "observations": record,
        "descriptors": descriptors,
        "witnesses": certs,
    }
