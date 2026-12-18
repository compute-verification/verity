"""verity_vllm: Verity for vLLM serving.

:class:`EnginePin` is a checkpoint pin and :class:`TargetProfile` the declared target a circuit is built for.  Importing the
package imports neither torch nor vLLM; each name loads its module when it is first used.

Outside this distribution, code imports only the public modules ``tests/test_vllm_public_api.py`` lists, and from each
only the names its ``__all__`` lists.
"""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from verity_vllm.engine.profiles.engine_pin import EnginePin
    from verity_vllm.program.frontend.target_profile import TargetProfile

__version__ = "0.1.0"

__all__ = ["EnginePin", "TargetProfile"]

_HOME = {"EnginePin": "verity_vllm.engine.profiles.engine_pin", "TargetProfile": "verity_vllm.program.frontend.target_profile"}


def __getattr__(name: str) -> Any:
    if name in _HOME:
        return getattr(import_module(_HOME[name]), name)
    raise AttributeError(f"module 'verity_vllm' has no attribute {name!r}")
