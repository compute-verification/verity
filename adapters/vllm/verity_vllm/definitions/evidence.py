"""The evidence the Definitions' conformance texts and the row kernels' provenance records cite, one file a run under `evidence_runs/`
read into ``EVIDENCE[property][card][run]``: the property is the capture or probe that ran, the card a card file's name
(`card_files`), and the run ``default`` or, where a property has several runs on one card, its label.  A file holds evidence-store
art ids under the role each plays (``run_record``, the record a run published; ``art``, its output), record digests, the harness
commits that ran them and capture dates; `card_files` also gives the GPU card files a binding reads a device's figures from."""
from __future__ import annotations

import json
from pathlib import Path

EVIDENCE_DIR = Path(__file__).with_name("evidence_runs")


def _tree(root: Path) -> dict[str, dict[str, dict[str, dict]]]:
    tree: dict[str, dict[str, dict[str, dict]]] = {}
    for f in sorted(root.glob("*/*/*.json")):
        tree.setdefault(f.parent.parent.name, {}).setdefault(f.parent.name, {})[f.stem] = json.loads(f.read_text())
    return tree


EVIDENCE = _tree(EVIDENCE_DIR)


def runs(prop: str, card: str) -> dict[str, dict]:
    """The runs of ``prop`` on ``card``, by label."""
    return EVIDENCE[prop][card]


def entry(prop: str, card: str, run: str = "default") -> dict:
    """The file of one run; readers name the card here, as a card id, rather than key a mapping by it."""
    return EVIDENCE[prop][card][run]

CARDS = Path("calibration/hardware/cards")


def card_files() -> Path:
    """The source tree's GPU card files (`verity.device`), the first `CARDS` above this file, wherever the Definitions sit in
    the tree; FileNotFoundError where none is (an install outside a source tree)."""
    here = Path(__file__).resolve()
    for root in here.parents:
        if (root / CARDS).is_dir():
            return root / CARDS
    raise FileNotFoundError(f"no {CARDS} above {here}: the Definitions read the card files of the source tree they sit in")
