"""`verity bench loop`'s environment variables, each declared once (`verity_config.settings`)."""
from __future__ import annotations

from verity_config.settings import VALUE, Registry
from verity_config.settings import Setting as S

REGISTRY = Registry(
    __file__, (),
    S("VERITY_LOOP_RUN", str, None, VALUE,
      "the run the prover's process is in, which `run.py` sets for it: JSON `{\"kind\", \"size\", \"out\"}`"),
)
