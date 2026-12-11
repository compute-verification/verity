"""Every file of the evidence tree (`verity_vllm.definitions.evidence`) is reached through a registered hardware target and cited
by a module of the adapter."""
from __future__ import annotations

from pathlib import Path

import verity_vllm
from verity_vllm.definitions import evidence as EV
from verity_vllm.program.frontend.gemm_targets import REGISTERED


def _target_key(prop: str, card: str) -> str | None:
    if card == EV.NO_GPU:
        return None
    keys = [k for k, t in REGISTERED.items() if EV.capability(card) in t.compute_capabilities]
    assert len(keys) == 1, f"{prop}/{card}: {len(keys)} registered GemmTargets cover its compute capability: {keys}"
    assert EV.card_of(prop, REGISTERED[keys[0]]) == card
    return keys[0]


def test_every_file_is_read() -> None:
    package = Path(verity_vllm.__file__).parent
    runs = sorted(p.relative_to(EV.EVIDENCE_DIR) for p in EV.EVIDENCE_DIR.glob("*/*/*.json"))
    texts = [p.read_text() for p in package.rglob("*.py") if p.resolve() != Path(EV.__file__).resolve()]
    unread = []
    for f in runs:
        prop, card, run = f.parts[0], f.parts[1], f.stem
        key = _target_key(prop, card)
        if not any(prop in t and (key in t if key else "None" in t) and (run == "default" or run in t) for t in texts):
            unread.append(str(f))
    assert unread == [], f"no module under {package} cites these: {unread}; cite each from its reader or delete it"
