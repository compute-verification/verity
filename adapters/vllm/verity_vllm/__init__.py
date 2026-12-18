"""verity_vllm: Verity for vLLM serving.

:class:`Adapter` and :class:`Epoch` are the adapter's interface to Verity's prover (`verity_vllm.adapter`), and
:class:`TargetProfile` the declared target a circuit is built for. Importing the package imports neither torch nor
vLLM; each name loads its module when it is first used.

Outside this distribution, code imports only the public modules ``tests/test_vllm_public_api.py`` lists, and from each
only the names its ``__all__`` lists.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verity_vllm.adapter import Adapter, Epoch
    from verity_vllm.dispatch.target_profile import TargetProfile

__version__ = "0.1.0"

__all__ = ["Adapter", "Epoch", "TargetProfile"]

_HOME = {"Adapter": "verity_vllm.adapter", "Epoch": "verity_vllm.adapter", "TargetProfile": "verity_vllm.dispatch.target_profile"}


def __getattr__(name: str) -> Any:
    if name in _HOME:
        return getattr(import_module(_HOME[name]), name)
    raise AttributeError(f"module 'verity_vllm' has no attribute {name!r}")
