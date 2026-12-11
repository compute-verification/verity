"""Pearl+'s prover's device for a list's run (`clear/spec_device.py`), built with the runtime's framing and the wire's
canonical JSON, which the device takes as arguments: a binding names `capabilities` as a role's device."""
from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Any

from verity.channel import canonical
from verity.runtime import loop

CLEAR = Path(__file__).resolve().parents[4] / "verity/protocols/accounting/compute/pouw/prover/clear"


def device(epoch: Path, w: dict, record: str | None = None) -> Any:
    """The prover's device over the epoch retained in `epoch`, whose window record is `w`, on the record of digest
    `record` (`spec_device.Device.of`)."""
    if str(CLEAR) not in sys.path:
        sys.path.insert(0, str(CLEAR))
    import spec_device as SD

    return SD.Device.of(Path(epoch), w, record, frame=loop.frame, canonical=canonical)


def capabilities(role: str, data: str) -> dict[str, Any]:
    """What the device gives `role`: its programs, from the JSON file `data` naming the retained epoch's directory
    (``epoch``), W (``w``) and the record's digest (``record``); and the prover's input, where the file holds one
    (``given``, hex), since a subparty is given its party's whole input."""
    d = json.loads(Path(data).read_text())
    given = {"given": bytes.fromhex(d["given"])} if "given" in d else {}
    return {"programs": device(Path(d["epoch"]), d["w"], d["record"]).programs(), **given}
