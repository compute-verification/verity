"""Every file of the evidence tree (`verity_vllm.definitions.evidence`) is cited by a module of the adapter."""
from __future__ import annotations

from pathlib import Path

import verity_vllm
from verity_vllm.definitions import evidence as EV


def test_every_file_is_read() -> None:
    package = Path(verity_vllm.__file__).parent
    runs = sorted(p.relative_to(EV.EVIDENCE_DIR) for p in EV.EVIDENCE_DIR.glob("*/*/*.json"))
    texts = [p.read_text() for p in package.rglob("*.py") if p.resolve() != Path(EV.__file__).resolve()]
    unread = [str(f) for f in runs if not any(f.parts[0] in t and f.parts[1] in t and (f.stem == "default" or f.stem in t)
                                              for t in texts)]
    assert unread == [], f"no module under {package} cites these: {unread}; cite each from its reader or delete it"
