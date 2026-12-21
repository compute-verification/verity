"""Optional per-process placement observations outside the advice and replay protocols."""
from __future__ import annotations

import hashlib
import json
import os
import uuid
from pathlib import Path
from typing import Any, Literal

DIRECTORY = "VERITY_VLLM_PLACEMENT_DIR"


def device_digest(value: object) -> str | None:
    """Hash the canonical 16 bytes, never a device ordinal or a missing UUID."""
    try:
        if isinstance(value, bytes) and len(value) == 16:
            ident = uuid.UUID(bytes=value)
        else:
            ident = uuid.UUID(str(value).removeprefix("GPU-"))
    except ValueError:
        return None
    return hashlib.sha256(ident.bytes).hexdigest() if ident.int else None


def memory_limit(membership: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """Smallest finite visible cgroup v2 hard limit. Never infer a quota from host RAM."""
    try:
        entry, = (s[3:] for s in membership.read_text().splitlines() if s.startswith("0::/"))
        relative = Path(entry.lstrip("/"))
        if ".." in relative.parts:
            return None
        limits = []
        for directory in (relative, *relative.parents):
            path = root / directory / "memory.max"
            if directory == Path(".") and not path.exists():
                continue  # The unified hierarchy root normally has no memory.max.
            value = path.read_text().strip()
            if value != "max":
                if not value.isdecimal():
                    return None
                limits.append(int(value))
        return min(limits, default=None)
    except (OSError, ValueError):
        return None


def observe(worker: Any, role: Literal["record", "replay"]) -> None:
    """One private snapshot per worker process. No query or file when disabled."""
    directory = os.environ.get(DIRECTORY)
    if not directory:
        return
    try:
        path = Path(directory) / f"{role}-{os.getpid()}.json"
        if path.exists():
            return
        import torch

        props = torch.cuda.get_device_properties(worker.device)
        row = dict(role=role, rank=int(worker.rank), gpu_uuid_sha256=device_digest(getattr(props, "uuid", None)),
                   affinity_cpus=len(os.sched_getaffinity(0)), memory_limit_bytes=memory_limit())
        with path.open("x") as f:
            json.dump(row, f)
    except (OSError, ImportError, RuntimeError, AttributeError, ValueError, TypeError):
        # Missing diagnostic evidence is never a reason to change an engine outcome.
        return


def observations(directory: Path) -> list[dict[str, Any]]:
    """Project only the expected fields from the job's private directory."""
    rows = []
    for path in sorted(directory.glob("*.json")):
        try:
            if path.is_symlink() or path.stat().st_size > 1024:
                continue
            row = json.loads(path.read_text())
            if not isinstance(row, dict) or row.get("role") not in ("record", "replay"):
                continue
            digest = row["gpu_uuid_sha256"]
            if digest is not None and (not isinstance(digest, str) or len(digest) != 64
                                       or any(c not in "0123456789abcdef" for c in digest)):
                continue
            fields = {k: row[k] for k in ("rank", "affinity_cpus", "memory_limit_bytes")}
            if fields["memory_limit_bytes"] is None:
                del fields["memory_limit_bytes"]
            if any(type(v) is not int or v < 0 for v in fields.values()):
                continue
            rows.append(dict(role=row["role"], gpu_uuid_sha256=digest, memory_limit_bytes=None) | fields)
        except (OSError, KeyError, ValueError, RecursionError):
            continue
    return rows
