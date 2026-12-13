"""The evidence the Definitions' conformance texts and the row kernels' provenance records cite, one file a run under `evidence_runs/`
read into ``EVIDENCE[property][card][run]``: the property is the capture or probe that ran, the card a card file's name
(`card_files`), and the run ``default`` or, where a property has several runs on one card, its label.  A reader names the compute
capability of the target whose card ran it (`card_of`), never the card.  A file holds evidence-store
art ids under the role each plays (``run_record``, the record a run published; ``art``, its output), record digests, the harness
commits that ran them and capture dates; `card_files` also gives the GPU card files a binding reads a device's figures from."""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path

EVIDENCE_DIR = Path(__file__).with_name("evidence_runs")


def _tree(root: Path) -> dict[str, dict[str, dict[str, dict]]]:
    tree: dict[str, dict[str, dict[str, dict]]] = {}
    for f in sorted(root.glob("*/*/*.json")):
        tree.setdefault(f.parent.parent.name, {}).setdefault(f.parent.name, {})[f.stem] = json.loads(f.read_text())
    return tree


EVIDENCE = _tree(EVIDENCE_DIR)


#: the directory of a property's runs on no GPU, which no card file names
NO_GPU = "cpu"


@cache
def capability(card: str) -> tuple[int, int]:
    """Card file ``card``'s compute capability."""
    from verity.hardware.device import compute_capability, load_card

    return compute_capability(load_card(card, directory=card_files()))


def card_of(prop: str, cc: tuple[int, int] | None) -> str:
    """The card ``prop`` ran on at compute capability ``cc``: the one card of its runs whose capability it is, or `NO_GPU` for None;
    refused by name (LookupError) where none or several are."""
    found = [c for c in EVIDENCE[prop] if (c == NO_GPU if cc is None else c != NO_GPU and capability(c) == tuple(cc))]
    if len(found) != 1:
        raise LookupError(f"property {prop} has {len(found)} cards at compute capability {cc} among {sorted(EVIDENCE[prop])}: "
                          "a reader names the compute capability its evidence ran at")
    return found[0]


def runs(prop: str, cc: tuple[int, int] | None) -> dict[str, dict]:
    """The runs of ``prop`` on its card at ``cc`` (`card_of`), by label."""
    return EVIDENCE[prop][card_of(prop, cc)]


def entry(prop: str, cc: tuple[int, int] | None, run: str = "default") -> dict:
    """The file of one run of ``prop`` on its card at ``cc`` (`card_of`)."""
    return EVIDENCE[prop][card_of(prop, cc)][run]


CARDS = Path("calibration/hardware/cards")


def card_files() -> Path:
    """The source tree's GPU card files (`verity.hardware.device`), the first `CARDS` above this file, wherever the Definitions sit in
    the tree; FileNotFoundError where none is (an install outside a source tree)."""
    here = Path(__file__).resolve()
    for root in here.parents:
        if (root / CARDS).is_dir():
            return root / CARDS
    raise FileNotFoundError(f"no {CARDS} above {here}: the Definitions read the card files of the source tree they sit in")
