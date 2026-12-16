"""Import roots for the filler's file entry points, including the tools run by bare python3."""
import sys
from importlib.util import find_spec
from pathlib import Path


def use_checkout() -> None:
    """Keep the named arm plugin contract and both report readers on this checkout."""
    here = Path(__file__).resolve().parent
    root = here.parents[2]
    roots = (here, here.parent / "harness", root, root / "benchmarks/harness", root / "tools/config")
    prefix = [str(p) for p in roots]
    if sys.path[:len(prefix)] != prefix:
        sys.path[:] = prefix + [p for p in sys.path if p not in prefix]
    # The benchmark namespace can be shadowed by an installed package, even with root first.
    for name in ("arms", "benchmarks.pouw.filler.scoring", "benchmarks.pouw.filler.share"):
        target = here / (name.rsplit(".", 1)[-1] + ".py")
        if name in sys.modules:
            origin = getattr(sys.modules[name], "__file__", None)
        else:
            spec = find_spec(name)
            origin = spec and spec.origin
        if not origin or Path(origin).resolve() != target:
            raise ImportError(f"expected {name} from {target}")
