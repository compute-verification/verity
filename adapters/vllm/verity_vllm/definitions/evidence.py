"""The evidence the Definitions' conformance texts and the row kernels' provenance records cite, one file a run under `evidence_runs/`
read into ``EVIDENCE[property][card][run]``: the property is the capture or probe that ran, the card a card file's name
(`card_files`), and the run ``default`` or, where a property has several runs on one card, its label.  A reader names the hardware
target whose card ran it (`gemm_targets.GemmTarget`, `card_of`), never the card.  A file holds evidence-store
art ids under the role each plays (``run_record``, the record a run published; ``art``, its output), record digests, the harness
commits that ran them and capture dates; `card_files` also gives the GPU card files a binding reads a device's figures from."""
from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Protocol

EVIDENCE_DIR = Path(__file__).with_name("evidence_runs")


def _tree(root: Path) -> dict[str, dict[str, dict[str, dict]]]:
    tree: dict[str, dict[str, dict[str, dict]]] = {}
    for f in sorted(root.glob("*/*/*.json")):
        tree.setdefault(f.parent.parent.name, {}).setdefault(f.parent.name, {})[f.stem] = json.loads(f.read_text())
    return tree


EVIDENCE = _tree(EVIDENCE_DIR)


#: the directory of a property's runs on no GPU, which no card file names
NO_GPU = "cpu"


class Target(Protocol):
    compute_capabilities: tuple[tuple[int, int], ...]


@cache
def capability(card: str) -> tuple[int, int]:
    """Card file ``card``'s compute capability."""
    from verity.device import compute_capability, load_card

    return compute_capability(load_card(card, directory=card_files()))


def card_of(prop: str, target: Target | None) -> str:
    """The card ``prop`` ran on for ``target`` (a `gemm_targets.GemmTarget`): the one card of its runs whose compute capability is one
    of the target's, or `NO_GPU` for None; refused by name (LookupError) where none or several are."""
    found = [c for c in EVIDENCE[prop]
             if (c == NO_GPU if target is None else c != NO_GPU and capability(c) in target.compute_capabilities)]
    if len(found) != 1:
        raise LookupError(f"property {prop} has {len(found)} cards for target {getattr(target, 'key', target)} among "
                          f"{sorted(EVIDENCE[prop])}: a reader names the hardware target its evidence ran on")
    return found[0]


def runs(prop: str, target: Target | None) -> dict[str, dict]:
    """The runs of ``prop`` on ``target``'s card (`card_of`), by label."""
    return EVIDENCE[prop][card_of(prop, target)]


def entry(prop: str, target: Target | None, run: str = "default") -> dict:
    """The file of one run of ``prop`` on ``target``'s card (`card_of`)."""
    return EVIDENCE[prop][card_of(prop, target)][run]

CARDS = Path("calibration/hardware/cards")


def card_files() -> Path:
    """The source tree's GPU card files (`verity.device`), the first `CARDS` above this file, wherever the Definitions sit in
    the tree; FileNotFoundError where none is (an install outside a source tree)."""
    here = Path(__file__).resolve()
    for root in here.parents:
        if (root / CARDS).is_dir():
            return root / CARDS
    raise FileNotFoundError(f"no {CARDS} above {here}: the Definitions read the card files of the source tree they sit in")
