"""The evidence tree (`verity_vllm.definitions.evidence`): one canonical file a run at `<property>/<card>/<run>.json`, keyed by
the capture or probe with the card it ran on under it, every art id whole, and every file cited by a module."""
from __future__ import annotations

import json
import re
from pathlib import Path

from verity_vllm.definitions import evidence as EV

ROOT = EV.EVIDENCE_DIR
FILES = sorted(p.relative_to(ROOT) for p in ROOT.rglob("*") if p.is_file())
RUNS = [f for f in FILES if len(f.parts) == 3]
CHIP = re.compile(r"b300|h100|h200|b200|rtx|cc\d+|hopper|blackwell|sm_?\d+")
ART = re.compile(r"art:[0-9a-f]{64}")
#: registered properties whose name and schema carry the chip (renaming one changes its sealed records' digests); shrink-only
CHIP_NAMED = {"blackwell_fp8_capture", "glm53_b300_eh_proj_capture", "glm53_b300_glue_capture", "glm53_b300_prefill_capture"}
#: runs on a CPU node, `property/directory`, whose card no record names; shrink-only
NOT_CARDS = {"sampled_accept_ptx/cpu", "sampled_accept_split_rate/cpu"}
#: art ids cut short, as the conformance texts that cite them print them; shrink-only
SHORT_ARTS = {"art:41943522", "art:a827deda", "art:f0439f03"}


def _strings(x: object) -> list[str]:
    if isinstance(x, dict):
        return [s for v in x.values() for s in _strings(v)]
    if isinstance(x, list):
        return [s for v in x for s in _strings(v)]
    return [x] if isinstance(x, str) else []


def test_every_file_is_property_card_run() -> None:
    bad = [str(f) for f in FILES if len(f.parts) != 3 or f.suffix != ".json" or not all(re.fullmatch(r"[a-z0-9_-]+", s)
                                                                                         for s in (*f.parts[:2], f.stem))]
    assert bad == [], f"evidence files not at <property>/<card>/<run>.json under {ROOT}: {bad}"
    assert len(RUNS) == sum(len(runs) for cards in EV.EVIDENCE.values() for runs in cards.values())


def test_cards_are_card_files() -> None:
    dirs = {f"{f.parts[0]}/{f.parts[1]}" for f in RUNS}
    bad = sorted(d for d in dirs if d not in NOT_CARDS and not (EV.card_files() / f"{d.split('/')[1]}.toml").is_file())
    assert bad == [], f"not a card file's name under {EV.card_files()}: {bad}; put each run under the card it ran on"
    assert sorted(NOT_CARDS - dirs) == [], "NOT_CARDS names a directory that is gone: remove it from the list"


def test_no_chip_in_property_or_run_names() -> None:
    bad = [str(f) for f in RUNS if (f.parts[0] not in CHIP_NAMED and CHIP.search(f.parts[0])) or CHIP.search(f.stem)]
    assert bad == [], f"a chip in a property or run name: {bad}; the card directory says the hardware, name the property alone"
    assert sorted(CHIP_NAMED - {f.parts[0] for f in RUNS}) == [], "CHIP_NAMED names a property that is gone: remove it"


def test_art_ids_are_whole() -> None:
    arts = {f: [s for s in _strings(json.loads((ROOT / f).read_text())) if s.startswith("art:")] for f in RUNS}
    bad = {str(f): [a for a in v if not ART.fullmatch(a) and a not in SHORT_ARTS] for f, v in arts.items()}
    assert {f: v for f, v in bad.items() if v} == {}, "an art id that is not art: and 64 hex digits"
    assert sorted(SHORT_ARTS - {a for v in arts.values() for a in v}) == [], "SHORT_ARTS names an id that is gone: remove it"


def test_every_file_is_read() -> None:
    package = Path(EV.__file__).parent
    texts = [p.read_text() for p in package.rglob("*.py") if p.resolve() != Path(EV.__file__).resolve()]
    unread = [str(f) for f in RUNS if not any(f.parts[0] in t and f.parts[1] in t and (f.stem == "default" or f.stem in t)
                                              for t in texts)]
    assert unread == [], f"no module under {package} cites these: {unread}; cite each from its reader or delete it"


def test_files_are_canonical() -> None:
    bad = [str(f) for f in RUNS
           if (t := (ROOT / f).read_text()) != json.dumps(json.loads(t), indent=2, sort_keys=True, ensure_ascii=False) + "\n"]
    assert bad == [], f"not canonical: {bad}; write each as json.dumps(obj, indent=2, sort_keys=True) and a newline"
