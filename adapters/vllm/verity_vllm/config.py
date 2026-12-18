"""The integration's typed configuration, and where its run definitions live.

* **Run definitions.**  ``manifests/`` (checkpoint pins, capture maps) and ``workloads/`` (row workloads) sit beside
  the package in the source tree; they are run definitions, not package data.  Library code locates them, and the source
  tree itself, through ``ROOT``, ``MANIFESTS``, ``WORKLOADS``, ``CHECKPOINTS`` and ``RECORDS``; a row id finds its file through
  :func:`row_file`, which also reads the directories ``$VERITY_WORKLOADS`` names.  A workload's bytes are a fixture in the
  evidence store: the tree keeps its name, its digest (``workloads/SHA256SUMS``) and its art id (``artifacts.json``),
  and every reader takes the file through :func:`workload_file`, which fetches it by that id and checks the digest.
* **What runs.**  :class:`RowConfig`, a row's one config (its file ``workloads/<row>.json``: the workload and the pinned
  :class:`RowEngine`), the done source a row of record must declare (``DONE_SOURCES``, :func:`done_source_refusal`: its public
  cap), the dtype vocabulary (``DTYPES``), a row's target
  card (:func:`target_card`, the card files'), the protocol-set grammar (``PROTOCOLS``, :func:`parse_protocols`), and :class:`EnginePin`, the pinned
  engine record every engine is built from: model, full revision and checkpoint role, checked against
  ``manifests/checkpoints.json``.
* **How a stage runs.**  :class:`BuildConfig`, :class:`MatchConfig` and :class:`CommitConfig`: defaults in code,
  overrides from flags or the environment of ``verity-vllm row``.
* **Where it runs.**  :class:`RunEnv`: interpreters, caches and roots.  ``pipeline/cli.py`` fills it from flags and the
  environment (the machine-path defaults live there); it is recorded as telemetry and never hashed.
"""
from __future__ import annotations

import json
import re
from collections.abc import Mapping
from dataclasses import dataclass, field, fields
from pathlib import Path
from typing import Any

from verity_vllm.check.workloads import row_file, workload_file
from verity_vllm.engine.profiles.row_ids import row_world
from verity_vllm.engine.profiles.engine_pin import CHECKPOINTS, MANIFESTS, EnginePin
from verity_vllm.engine.profiles.vllm_build import VLLM
from verity_vllm.records import workload as workload_record

#: The names the library's other modules read here.
__all__ = [
    "DTYPES", "RECORDS",
    "WORKLOAD_SCHEMA", "RowConfig", "RowEngine",
    "done_source_refusal",
    "rows_of_record",
]

#: The circuit database's index (`pipeline.config_record`, `verity-vllm records`); the rows it lists are the rows of record.
RECORDS = MANIFESTS / "records.json"


# ---------------------------------------------------------------------------------------------------------------- what runs

#: Row-id dtype token -> the checkpoint weight format the row serves.
DTYPES: dict[str, str] = {"bf16": "bfloat16", "fp8": "float8_e4m3fn", "int8": "int8"}

#: A row file (``workloads/<row>.json``): the workload and its pinned ``engine`` block (:class:`RowConfig`), the typed record
#: ``records.workload.Workload``.
WORKLOAD_SCHEMA = workload_record.SCHEMA


#: How a row's requests are done: at their public cap (``sampling.ignore_eos``: every request runs its ``max_tokens`` steps), or at an
#: EOS the model samples before it.  A row of record is done only at its public cap, so its served length is
#: public; the EOS a request samples there is a value, which decides no step.
DONE_SOURCES = ("public-cap", "eos-token")


def rows_of_record() -> frozenset[str]:
    """The row ids ``RECORDS`` lists (none without the file)."""
    rows = json.loads(RECORDS.read_text()).get("rows") if RECORDS.is_file() else None
    return frozenset(rows) if rows else frozenset()


def done_source(workload: Mapping[str, Any]) -> str:
    """The done source (``DONE_SOURCES``) a workload doc declares."""
    s = workload.get("sampling")
    return "public-cap" if isinstance(s, Mapping) and s.get("ignore_eos") is True else "eos-token"


def done_source_refusal(workload: Mapping[str, Any], *, of_record: bool = False) -> str | None:
    """Why a row of record (its ``sweep.row_id`` in ``RECORDS``, or any row with ``of_record``: one about to be indexed) is not done
    only at its public cap; None for a row that is, and for every research row (its EOS stops are its own).  Row files
    (:meth:`RowConfig.of`), the row precheck and `pipeline.global_program` refuse with it, and so does whatever indexes a row
    (``pipeline.config_record.index_refusal``: ``records publish``, ``pull`` and ``switch``, and ``row chain`` when it publishes)."""
    sw = workload.get("sweep")
    row = sw.get("row_id") if isinstance(sw, Mapping) else None
    if not of_record and row not in rows_of_record():
        return None
    sampling = workload.get("sampling")
    s: Mapping[str, Any] = sampling if isinstance(sampling, Mapping) else {}
    if done_source(workload) != "public-cap":
        why = (f"its done source is 'eos-token' (sampling.ignore_eos is {s.get('ignore_eos')!r}): declare sampling.ignore_eos: true, "
               f"so every request runs its public max_tokens")
    elif stops := [k for k in ("stop_token_ids", "stop") if s.get(k)]:
        why = f"sampling.{stops[0]} {s[stops[0]]!r} stops a request before its cap: drop it"
    elif (requests := workload.get("requests")) and (uncapped := [
            str(r.get("request_id", i)) for i, r in enumerate(requests)
            if isinstance(r.get("max_tokens"), bool) or not isinstance(r.get("max_tokens"), int) or r["max_tokens"] < 1]):
        why = f"request(s) {', '.join(uncapped[:4])} declare no public cap (a positive integer max_tokens)"
    else:
        return None
    return f"{row}: a row of record ({RECORDS.name}) is done only at its public cap, and {why}"


_SHA = re.compile(r"[0-9a-f]{40}")
#: The flat v1 keys the ``engine`` block replaced, by their place in it.
_V1_KEYS = {"engine_args_required": "args", "env_required": "env", "target": "target", "tokenizer_revision": "revision",
            "checkpoint_revision": "revision"}


@dataclass(frozen=True)
class RowEngine:
    """What, besides its requests, determines a row's circuit and its run: the checkpoint's full ``revision`` (its repo is the row's
    ``model``), the ``vllm`` commit, the engine ``args``, the ``env`` its engines run under (kernel selection: ``VLLM_BATCH_INVARIANT``,
    ``NCCL_P2P_DISABLE``), the declared ``target`` (``TargetProfile`` fields; None: the device's) and ``reasons``: why the row sets a
    switch away from vLLM's default, by the switch's name (``engine.served.DEFAULTS``; a served Commit refuses one without).  The κ
    profile a Match folds with is the role's (``observe.fold.profiles.generic.module_name``), never a field."""

    revision: str | None = None
    vllm: str = VLLM
    args: Mapping[str, Any] = field(default_factory=dict)
    env: Mapping[str, str] = field(default_factory=dict)
    target: Mapping[str, Any] | None = None
    reasons: Mapping[str, str] = field(default_factory=dict)

    @classmethod
    def of(cls, doc: Mapping[str, Any]) -> RowEngine:
        """The ``engine`` block of a row file (or any workload doc); refuses the flat v1 keys and another vLLM."""
        stale = sorted(k for k in _V1_KEYS if k in doc)
        if stale:
            raise ValueError(f"workload keys {', '.join(stale)} are the v1 layout: regenerate the file (`pipeline.workload`) or move "
                             f"them into its `engine` block ({', '.join(f'{k} -> engine.{_V1_KEYS[k]}' for k in stale)})")
        engine = doc.get("engine")
        e = engine if engine else {}
        unknown = sorted(set(e) - {f.name for f in fields(cls)})
        if unknown:
            raise ValueError(f"engine block: unknown field(s) {', '.join(unknown)} (known: {', '.join(f.name for f in fields(cls))})")
        eng = cls(revision=e.get("revision"), vllm=str(e.get("vllm", VLLM)),
                  args=dict(args) if (args := e.get("args")) else {},
                  env={str(k): str(v) for k, v in env.items()} if (env := e.get("env")) else {},
                  target=dict(e["target"]) if e.get("target") else None,
                  reasons={str(k): str(v) for k, v in reasons.items()} if (reasons := e.get("reasons")) else {})
        if eng.vllm != VLLM:
            raise ValueError(f"engine.vllm {eng.vllm!r}: this tree derives and serves on vLLM {VLLM} only (vllm_build.VLLM)")
        if eng.target and eng.target.get("vllm_revision", eng.vllm) != eng.vllm:
            raise ValueError(f"engine.target.vllm_revision {eng.target['vllm_revision']!r} disagrees with engine.vllm {eng.vllm!r}")
        return eng

    def to_json(self) -> dict[str, Any]:
        out: dict[str, Any] = {"revision": self.revision, "vllm": self.vllm, "args": dict(self.args)}
        if self.env:
            out["env"] = dict(self.env)
        if self.target:
            out["target"] = dict(self.target)
        if self.reasons:
            out["reasons"] = dict(self.reasons)
        return out


@dataclass(frozen=True)
class RowConfig:
    """A row's one config, its file ``workloads/<row>.json``: the checkpoint's repo (``model``) and role (``case``), the pinned
    :class:`RowEngine` and the workload (everything else in the file: requests, sampling, the sweep's parameters).

    The flags and environment variables of ``verity-vllm row`` override how its stages run, never this; what a run used is its
    effective config (``pipeline.row.effective_config``, ``<row dir>/effective_config.json``)."""

    model: str
    case: str | None
    engine: RowEngine
    workload: Mapping[str, Any]

    @classmethod
    def of(cls, doc: Mapping[str, Any]) -> RowConfig:
        if doc.get("schema") != WORKLOAD_SCHEMA:
            raise ValueError(f"workload schema {doc.get('schema')!r}, expected {WORKLOAD_SCHEMA!r}")
        rest = {k: v for k, v in doc.items() if k not in ("schema", "model", "case", "engine")}
        cfg = cls(model=str(doc["model"]), case=doc.get("case"), engine=RowEngine.of(doc), workload=rest)
        if cfg.engine.revision is not None and not _SHA.fullmatch(cfg.engine.revision):
            raise ValueError(f"engine.revision {cfg.engine.revision!r}: the checkpoint's full commit sha (manifests/checkpoints.json)")
        if cfg.row and row_world(cfg.row) > 1 and not isinstance(cfg.engine.args.get("disable_custom_all_reduce"), bool):
            raise ValueError(f"{cfg.row}: a tensor-parallel row states engine.args.disable_custom_all_reduce (true on a SYS box, "
                             f"`engine.profiles.transport.row_custom_all_reduce_off`)")
        if why := done_source_refusal(doc):
            raise ValueError(why)
        return cfg

    @classmethod
    def load(cls, row_or_path: str | Path) -> RowConfig:
        """A row's config by row id (:func:`row_file`) or by file (:func:`workload_file`)."""
        p = Path(row_or_path)
        return cls.of(json.loads((workload_file(p) if p.suffix == ".json" else row_file(str(row_or_path))).read_text()))

    @property
    def row(self) -> str | None:
        """The row id the requests were sampled for (``sweep.row_id``); a variant file (``olmoe-1b-7b-padded__…``) keeps its base row's."""
        sw = self.workload.get("sweep")
        return sw.get("row_id") if isinstance(sw, Mapping) else None

    def pin(self, world: int = 1, checkpoints: str | Path = CHECKPOINTS) -> EnginePin:
        if not self.engine.revision:
            raise ValueError(f"{self.row or self.model}: the row pins no checkpoint revision (engine.revision)")
        return EnginePin.resolve(self.model, self.engine.revision, world=world, checkpoints=checkpoints)

    def to_json(self) -> dict[str, Any]:
        return {"schema": WORKLOAD_SCHEMA, "model": self.model, **({"case": self.case} if self.case is not None else {}),
                "engine": self.engine.to_json(), **self.workload}
