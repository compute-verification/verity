"""Every file of the evidence tree (`verity_vllm.definitions.evidence`) is cited by a module of the adapter, which names its
property, the compute capability of its card (`card_of`) and its run."""
from __future__ import annotations

from pathlib import Path

import verity_vllm
from verity_vllm.definitions import evidence as EV


def test_every_file_is_read() -> None:
    package = Path(verity_vllm.__file__).parent
    runs = sorted(p.relative_to(EV.EVIDENCE_DIR) for p in EV.EVIDENCE_DIR.glob("*/*/*.json"))
    texts = [p.read_text() for p in package.rglob("*.py") if p.resolve() != Path(EV.__file__).resolve()]
    unread = []
    for f in runs:
        prop, card, run = f.parts[0], f.parts[1], f.stem
        cc = None if card == EV.NO_GPU else EV.capability(card)
        assert EV.card_of(prop, cc) == card
        if not any(prop in t and str(cc) in t and (run == "default" or run in t) for t in texts):
            unread.append(str(f))
    assert unread == [], f"no module under {package} cites these: {unread}; cite each from its reader or delete it"
