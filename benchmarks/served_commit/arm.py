"""The profiling arms check commitments, retained values and linkage outside the timed run."""

from __future__ import annotations

import os
from typing import Any

from verity_bench.vllm.commit_arm import LEARN_ONLY, SCHEME, CompiledCommitArm


class ServedCommitArm(CompiledCommitArm):
    """With host retention, check that each committed input token matches the previous sample.
    Only bounded gate and warm-up runs may finish without a root."""

    precision = "bfloat16"
    control = "stock"
    execution: str | None = None
    commit_scheme = SCHEME

    def __init__(self, id: str, retain: str) -> None:
        super().__init__(id)
        self.retain = retain
        self.pending: Any = None
        self.run_name, self.learn_only = "", False

    def ready(self, target: Any) -> None:
        # Profiling varies the ring size and retention independently.
        os.environ["VERITY_RETAIN"] = self.retain
        self.source.note_engine(target.engine.model)
        engine = self.engine(target)
        com = self._collector(engine, commit_scheme=self.commit_scheme)
        self.source.attach(com)
        self._enable_windows(com, engine)

    def begin_run(self, target: Any) -> None:
        self._check()
        self.committer.reset()
        self.run_name = f"{target.phase}:{target.point}"
        self.learn_only = self.committer.learn_only = bool(self.committer.bounded) and target.phase in LEARN_ONLY
        self.source.begin_run()
        self.committer.install()

    def end_run(self, target: Any) -> None:
        # Hashing belongs to the timed run. Check linkage and write profiling records after the clock stops.
        self.pending = self._finalize()

    def _check(self) -> None:
        """The finished run's record: its commitment, the collector's errors and, with values retained, its linkage."""
        rc, self.pending = self.pending, None
        if rc is None:
            return
        com, stats = self.committer, self.source.stats
        link = None
        if self.retain == "host":
            from verity_vllm.acquire.sources.served_compiled_source import linkage

            link = linkage(com)
        errors = self.run_errors(rc)
        learned = len(((rc.extra or {}).get("bounded_staging") or {}).get("learned_only_steps") or ())
        rootless = not rc.run_root or learned > 0
        if rootless and not self.learn_only:
            errors.append(f"run {self.run_name} has no root ({learned} learned-only steps) and is not a declared warm-up")
        self.runs.append({
            "run": self.run_name,
            "run_root": bytes(rc.run_root).hex(),
            "learned_only_steps": learned,
            "steps": len(com._layouts),
            "committed_bytes": sum(m.nbytes for metas in com._layouts.values() for m in metas),
            "replayed_steps": stats["replayed_steps"],
            "eager_steps": stats["eager_steps"],
            "drain_s": stats["drain_s"],
            "errors": errors[:5],
            "linkage": link,
            "warmup": rootless and self.learn_only,
            "passed": not errors and (link is None or link["passed"]),
        })

    def extras(self, target: Any) -> dict[str, Any]:
        self._check()
        run = self.runs[-1]
        out = {k: run[k] for k in ("steps", "committed_bytes", "replayed_steps", "eager_steps", "drain_s", "learned_only_steps")}
        out["errors"] = len(run["errors"])
        if run["linkage"] is not None:
            out["linkage_checked"] = run["linkage"]["checked"]
            out["linkage_mismatches"] = run["linkage"]["mismatches"]
        return out

    def gate(self, target: Any) -> dict[str, Any]:
        self._check()
        failed = [r for r in self.runs if not r["passed"]]
        warmups = [{k: r[k] for k in ("run", "learned_only_steps")} for r in self.runs if r["warmup"]]
        return {"passed": bool(self.runs) and not failed, "retain": self.retain, "runs": len(self.runs),
                "failed": failed[:3], "warmups": warmups, "windows": self.windows, "source": self.source.summary()}
