"""The engine pin: the checkpoint manifests (``manifests/checkpoints.json`` and its sibling manifests) and :class:`EnginePin`,
the pinned engine record every engine is built from: model, full revision and checkpoint role, checked against them."""
from __future__ import annotations

import hashlib
import json
import os
from dataclasses import dataclass
from importlib import resources
from pathlib import Path
from typing import Any

#: The source tree holding the ``verity_vllm`` package, ``manifests/`` and ``workloads/``.
ROOT = Path(str(resources.files("verity_vllm"))).resolve().parent
MANIFESTS = ROOT / "manifests"
CHECKPOINTS = MANIFESTS / "checkpoints.json"


def checkpoints_hf_home() -> str | None:
    """The HF cache the checkpoint pins name (``checkpoints.json`` ``hf_home``); None without the manifest."""
    try:
        return json.loads(CHECKPOINTS.read_text()).get("hf_home") or None
    except (OSError, ValueError):
        return None


#: pins kept beside a checkpoint manifest in `<stem>-<name>.json`, same schema and append-only too (the int8 recipe pins, and
#: the node-local checkpoints bound by their content: the manifest itself sits at the repository's 256 KiB file cap);
#: `checkpoint_entries` reads them after the manifest's own pins
SIBLING_MANIFESTS = ("int8", "local")
#: the revision prefix of a node-local checkpoint's pin, whose ``repo`` and ``local_path`` are its directory and whose
#: revision is this prefix and its `checkpoint_digest`
CONTENT = "sha256:"


def checkpoint_files(root: Path) -> list[Path]:
    """The files that bind a node-local checkpoint: all but a Hub snapshot's repository metadata (dot-files such as
    ``.gitattributes``, and Markdown), which no loader reads and which a re-fetched snapshot can add."""
    return sorted(p for p in root.iterdir() if p.is_file() and not p.name.startswith(".") and p.suffix != ".md")


def checkpoint_digest(root: str | Path) -> str:
    """SHA-256 over each of `checkpoint_files`' name, size and SHA-256, in order: what a node-local pin's revision binds."""
    files = checkpoint_files(Path(root))
    if not files:
        raise ValueError(f"checkpoint {root} has no files")
    digest = hashlib.sha256()
    for file in files:
        name = file.name.encode()
        digest.update(len(name).to_bytes(4, "big") + name + file.stat().st_size.to_bytes(8, "big"))
        content = hashlib.sha256()
        with file.open("rb") as stream:
            while chunk := stream.read(8 << 20):
                content.update(chunk)
        digest.update(content.digest())
    return digest.hexdigest()


def sibling_manifests(checkpoints: str | Path = CHECKPOINTS) -> list[Path]:
    p = Path(checkpoints)
    return [q for n in SIBLING_MANIFESTS if (q := p.with_name(f"{p.stem}-{n}.json")).is_file()]


def checkpoint_entries(checkpoints: str | Path = CHECKPOINTS) -> list[dict[str, Any]]:
    """Every pin of the manifest `checkpoints` and of its sibling manifests (`SIBLING_MANIFESTS`)."""
    out = list(json.loads(Path(checkpoints).read_text())["checkpoints"])
    for q in sibling_manifests(checkpoints):
        out += json.loads(q.read_text())["checkpoints"]
    return out


@dataclass(frozen=True)
class EnginePin:
    """The pinned engine a row or :class:`verity_vllm.LLM` runs.

    ``model`` is the HF repo id and ``revision`` its full commit sha, both as ``manifests/checkpoints.json`` pins them
    (a node-local checkpoint: its directory and `CONTENT` with its `checkpoint_digest`);
    ``case`` is the pin's role (the engine profile's key) and ``local_path`` the snapshot on this host.  ``world`` is the
    tensor-parallel degree.  Build it with :meth:`resolve`, which refuses an unpinned model or another revision.
    """

    model: str
    revision: str
    case: str
    local_path: str | None
    world: int = 1

    @classmethod
    def resolve(cls, model: str, revision: str, *, world: int = 1, checkpoints: str | Path = CHECKPOINTS) -> EnginePin:
        entries = [c for c in checkpoint_entries(checkpoints) if c.get("repo") == model]
        if not entries:
            pinned = sorted({str(c.get("repo")) for c in checkpoint_entries(checkpoints)})
            raise ValueError(f"model {model!r} is not pinned in {Path(checkpoints).name} (pinned: {', '.join(pinned)})")
        hits = [c for c in entries if str(c.get("revision", "")) == str(revision)]
        if not hits:
            revs = sorted({str(c.get("revision")) for c in entries})
            raise ValueError(f"model {model!r} revision {revision!r} is not the pinned revision ({', '.join(revs)}); "
                             f"pass the full commit sha")
        # a repo can be pinned under several roles; the downloaded one is the engine's
        hit = next((c for c in hits if c.get("downloaded") and c.get("local_path")), hits[0])
        return cls(model=model, revision=str(hit["revision"]), case=str(hit.get("role")), local_path=hit.get("local_path"),
                   world=int(world))


def checkpoint_dir(model: str, revision: str, hf_home: str, checkpoints: str | Path = CHECKPOINTS) -> str | None:
    """The local snapshot of a workload's (model, revision): the first pin whose revision starts with ``revision[:10]``
    and whose ``local_path`` exists, else the HF hub snapshot under ``hf_home`` of that revision prefix; None when absent."""
    local = None
    for c in checkpoint_entries(checkpoints):
        if c.get("repo") == model and str(c.get("revision", "")).startswith(revision[:10]):
            local = c.get("local_path")
            break
    if not local or not os.path.exists(local):
        base = f"{hf_home}/hub/models--{model.replace('/', '--')}/snapshots"
        for d in sorted(os.listdir(base)) if os.path.exists(base) else []:
            if d.startswith(revision[:10]):
                local = f"{base}/{d}"
    return local
