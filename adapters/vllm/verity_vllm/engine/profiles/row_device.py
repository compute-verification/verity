"""The device a workload id names and the target block a row declares: the device-class reading of a row id."""
from __future__ import annotations

import re
from typing import Any

from verity_vllm.config import RowEngine, UsageError, target_cc, target_num_sms

__all__ = ["declared_profile", "device_token_of_row", "row_family"]

_ROW_RE = re.compile(r"^[^_]+(?:_[^_]+)*__[^_]+__([a-z0-9]+)__tp\d+__")


def device_token_of_row(row_id: str) -> str | None:
    """`smollm2-135m__bf16__l40s__tp1__b1__...` -> `l40s`; None when the id does not carry the grammar."""
    parts = row_id.split("__")
    if len(parts) >= 4 and parts[3].startswith("tp"):
        return parts[2]
    m = _ROW_RE.match(row_id)
    return m.group(1) if m else None


def row_family(row_id: str) -> tuple[str | None, tuple[int, int] | None]:
    tok = device_token_of_row(row_id)
    try:
        return tok, target_cc(tok) if tok else None
    except UsageError:
        return tok, None


def _cc(v: Any) -> tuple[int, int] | None:
    if v is None:
        return None
    if isinstance(v, str):
        try:
            a, b = v.strip().split(".")
            return int(a), int(b)
        except ValueError:
            return None
    try:
        a, b = v
        return int(a), int(b)
    except (TypeError, ValueError):
        return None


def declared_profile(row_id: str | None, workload: dict) -> dict:
    """The declared TargetProfile block: the workload's `engine.target`, laid over the row's card (`config.target_card`: its
    capability and SM count) when the workload names no capability; {} when neither declares one."""
    t = dict(RowEngine.of(workload).target or {})
    tok, fam = row_family(row_id) if row_id else (None, None)
    if _cc(t.get("compute_capability")) is None and fam:
        t.pop("compute_capability", None)
        t = {"compute_capability": list(fam), "num_sms": target_num_sms(tok), **t}
    return t
