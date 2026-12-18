"""Every Call of a capture evaluated on its captured operands and held to the capture.

    python -m verity_vllm.check.call_match check --capture DIR --out OUT [--shard I/K] [--jobs J]       # CPU
    python -m verity_vllm.check.call_match merge --out OUT SHARD_OUT...

``check`` folds the log under the profile of the model, rank and target its run header records (refused where it records
none) and evaluates the Calls whose index is I modulo K, up to
``--batch`` Calls of one Definition in a child under ``--call-s`` and ``--call-gb``, ``--jobs`` at a time, on their operands
stacked into one `evaluate_batch` (`call_eval.operands`; a Call `call_eval.alone` names is evaluated by itself,
`call_eval.evaluate_call`; a batch whose child dies is evaluated again in halves) and holds its returns to the capture
(`call_eval.call_twin`).
``OUT/table.json`` has, per step, layer and launch and per role (the binding pattern), the Calls exact, mismatched and
failed (a Call whose evaluation raised, each reason counted) and, by name with the reason, the launches the fold refused
(no Definition states them, so none is evaluated); ``merge`` sums shards' tables. Each exits 1 where a Call mismatched or
failed or the fold raised, else 0.
"""
from __future__ import annotations

import argparse
import dataclasses
import json
import os
import re
import signal
import tempfile
import time
from collections import Counter, defaultdict, deque
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from verity_vllm.base.options import UsageError, option
from verity_vllm.base.log import init_logger, write

logger = init_logger(__spec__.name)  # its module name under `python -m` too

__all__ = ["COMMANDS", "CheckOptions", "MergeOptions", "failing", "main"]

LAYER = re.compile(r"layers\.(\d+)[./]")
COUNTS = ("exact", "mismatched", "failed", "refused")


@dataclass(frozen=True, kw_only=True)
class CheckOptions:
    """Fold a capture and evaluate its Calls of one shard, each held to the capture."""
    capture: str = option("--capture")
    out: str = option("--out")
    shard: str = option("--shard", default="0/1", help="I/K: the Calls whose index is I modulo K")
    jobs: int = option("--jobs", type=int, default=1, help="children evaluating at a time")
    batch: int = option("--batch", type=int, default=64,
                        help="Calls of one Definition a child evaluates, together in one `evaluate_batch` (it packs 64 to a word)")
    batch_mb: int = option("--batch-mb", type=int, default=1024,
                           help="operand bytes one `evaluate_batch` of a child holds (it takes about 11 bytes per operand byte)")
    call_s: int = option("--call-s", type=int, default=600, help="a child's time for each `evaluate_batch`")
    call_gb: int = option("--call-gb", type=int, default=64,
                          help="address space a child may take past the fold's, at most its share of the job's cgroup room")


@dataclass(frozen=True, kw_only=True)
class MergeOptions:
    """Sum shards' tables into one."""
    out: str = option("--out")
    shards: list[str] = option("shards", nargs="+", help="each shard's check --out")


class _CosSin:
    """The weights parameter's ``cos_sin`` field from the capture's ``cos_sin_cache.npy``, which no snapshot holds; every other
    weight is read from its snapshot."""

    def __init__(self, wtype: Any, path: Path) -> None:
        from verity_torch.frontend.rules.family import _field_intervals
        self.path, self.intervals, self.w = path, _field_intervals(wtype, ""), None

    def available(self) -> bool:
        return self.path.exists()

    def words(self, lo: int, hi: int) -> np.ndarray:
        out = []
        for flo, fhi, name in self.intervals:
            if fhi <= lo or flo >= hi:
                continue
            if name != "cos_sin":
                raise LookupError(f"weights field {name}: read from its snapshot only")
            if self.w is None:
                self.w = np.ascontiguousarray(np.load(self.path)).reshape(-1)
            out.append(self.w[max(lo, flo) - flo:min(hi, fhi) - flo].astype(np.uint64))
        w = np.concatenate(out) if out else np.zeros(0, np.uint64)
        if w.size != hi - lo:
            raise LookupError(f"weights leaves [{lo}, {hi}) not covered")
        return w


def _vm_bytes() -> int:
    for line in Path("/proc/self/status").read_text().splitlines():
        if line.startswith("VmSize:"):
            return int(line.split()[1]) << 10
    return 0


def _room(proc: Path = Path("/proc/self/cgroup"), root: Path = Path("/sys/fs/cgroup")) -> int | None:
    """The bytes this process's cgroup (v2) and its ancestors may still take, the least of them; None under no limit."""
    text = proc.read_text() if proc.is_file() else ""
    if "::" not in text:
        return None
    rel = text.split("::", 1)[1].strip().strip("/")
    room = None
    for d in [root / rel, *(root / rel).parents]:
        if not d.is_relative_to(root):
            break
        limit, used = d / "memory.max", d / "memory.current"
        if limit.is_file() and used.is_file() and (top := limit.read_text().strip()) != "max":
            r = int(top) - int(used.read_text())
            room = r if room is None else min(room, r)
    return room


def _alarm(*_: Any) -> None:
    raise TimeoutError("over the Call's time")


def _reason(why: str) -> str:
    """A reason with its numbers and views elided, so equal reasons count together."""
    return re.sub(r"ViewDesc\([^)]*\)", "VIEW", re.sub(r"\d+", "N", why))[:160]


class _Children:
    """Calls evaluated in forked children, ``jobs`` at a time, each under ``seconds`` and ``extra_bytes`` of address space past
    the parent's, so one Call too large to evaluate is reported and frees what it took."""

    def __init__(self, jobs: int, seconds: int, extra_bytes: int) -> None:
        self.jobs, self.seconds, self.extra = jobs, seconds, extra_bytes
        self.dir = Path(tempfile.mkdtemp(prefix="call-match-"))
        self.running: dict[int, tuple[Path, Any]] = {}

    def start(self, fn: Any, tag: Any) -> None:
        import resource
        path = self.dir / f"{len(self.running)}-{time.monotonic_ns()}.json"
        limit, hard = _vm_bytes() + self.extra, resource.getrlimit(resource.RLIMIT_AS)[1]
        limit = limit if hard == resource.RLIM_INFINITY else min(limit, hard)
        pid = os.fork()
        if pid == 0:
            out: dict = {"error": "the child ended without a result"}
            try:
                resource.setrlimit(resource.RLIMIT_AS, (limit, limit))
                signal.signal(signal.SIGALRM, _alarm)
                signal.alarm(self.seconds)
                out = {"ok": fn()}
            except MemoryError:
                out = {"error": f"over {self.extra >> 30} GiB"}
            except Exception as e:  # noqa: BLE001 - recorded: the Call failed
                out = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
            finally:
                try:
                    path.write_text(json.dumps(out, default=str))
                finally:
                    os._exit(0)
        self.running[pid] = (path, tag)

    def wait(self) -> tuple[dict, Any]:
        pid, status = os.wait()
        path, tag = self.running.pop(pid)
        if not path.exists():
            how = f"signal {os.WTERMSIG(status)}" if os.WIFSIGNALED(status) else f"exit {os.WEXITSTATUS(status)}"
            return {"error": f"died ({how})"}, tag
        got = json.loads(path.read_text())
        path.unlink()
        return got, tag


def _row() -> dict:
    return {**dict.fromkeys(COUNTS, 0), "words": 0, "words_off": 0, "reasons": Counter(), "specs": set()}


def check(a: CheckOptions) -> int:
    from verity.circuits.evaluation import evaluate_batch

    from verity_vllm.replay import call_eval
    from verity_vllm.replay.events import DispatchEnter, RunHeader, TritonLaunch
    from verity_vllm.replay.fold_sources import SnapshotStore
    from verity_vllm.replay.log import read_log
    from verity_vllm.replay.recorded import fold_events
    from verity_vllm.replay.values import Values

    m_ = re.fullmatch(r"(\d+)/(\d+)", a.shard)
    if not m_ or not 0 <= int(m_[1]) < int(m_[2]):
        raise UsageError(f"--shard {a.shard!r}: I/K with 0 <= I < K")
    shard, of = int(m_[1]), int(m_[2])
    log, out = Path(a.capture), Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    events = list(read_log(log / "log.jsonl.gz"))
    where = {e.id: (e.step, e.module, e.op if isinstance(e, DispatchEnter) else e.fn)
             for e in events if isinstance(e, (DispatchEnter, TritonLaunch))}

    def layer_of(module: str | None) -> int | None:
        m = LAYER.search(module or "")
        return int(m[1]) if m else None

    header = next((e for e in events if isinstance(e, RunHeader)), None)
    model = (header.model if header else None) or {}
    if not model.get("case") or not model.get("repo") or not (header.profile or {}).get("target"):
        raise UsageError(f"{log}: its run header records no model (case, repo) or no target, which the fold reads the capture under")
    tp = (header.notes or {}).get("tp2") or {}
    t0 = time.time()
    res = fold_events(events, role=model["case"], world=int(tp.get("world_size") or 1), repo=model["repo"],
                      revision=model.get("revision"), kv_cache_dtype=(header.profile.get("cache") or {}).get("kv_cache_dtype", "auto"))
    fold_s = round(time.time() - t0)
    every = calls(res)
    logger.info("fold %ds: %d Calls, %d constants, %d refused launches, %d errors", fold_s, len(every),
                len(res.instances) - len(every), res.report.unsupported, len(res.errors))
    store = SnapshotStore(log)
    vals = Values(res, store, _CosSin(res.params[-1][1], log / "cos_sin_cache.npy"))
    writes = call_eval.write_events(res)

    def run(ms: list[dict], args: list[list[np.ndarray]]) -> list[dict]:
        signal.alarm(a.call_s)
        stacked = [np.stack([x[j].reshape(-1) for x in args]) for j in range(len(args[0]))]
        got = np.asarray(evaluate_batch(ms[0]["_spec"], *stacked)).reshape(len(ms), -1)
        return [call_eval.call_twin(store, m, [int(x) for x in g], writes) for m, g in zip(ms, got)]

    def evaluate_unit(ms: list[dict]) -> list[dict]:
        if len(ms) == 1 and call_eval.alone(ms[0]["_spec"]):
            return [{"ok": call_eval.evaluate_call(res, store, vals, ms[0], writes, evaluate_batch)}]
        return evaluate_many(ms, lambda m: call_eval.operands(res, store, vals, m), run, a.batch_mb << 20)

    by_launch: dict = defaultdict(_row)
    by_role: dict = defaultdict(_row)

    def note(m: dict, kind: str, why: str | None = None, tw: dict | None = None) -> None:
        step, module, op = where.get(m["event"], (m.get("step"), None, None))
        for r in (by_launch[(m.get("step", step), layer_of(module or m.get("name")), op or m.get("name"))],
                  by_role[m.get("pattern") or "?"]):
            r[kind] += 1
            r["specs"].add(m["_spec"].id.split("{")[0])
            if why:
                r["reasons"][_reason(why)] += 1
            if tw:
                r["words"] += int(tw.get("compared") or 0)
                r["words_off"] += len(tw.get("first_diff", ()))

    mine = [m for i, m in enumerate(every) if i % of == shard]
    room = _room()
    # a child over its share of the job's memory raises MemoryError, which `halves` takes, where the cgroup would kill the job
    extra = a.call_gb << 30 if room is None else max(1 << 30, min(a.call_gb << 30, room // max(1, a.jobs)))
    kids = _Children(max(1, a.jobs), a.call_s, extra)
    sampled: list[dict] = []

    queue = deque(units(mine, a.batch, lambda m: call_eval.alone(m["_spec"])))
    largest: dict[str, int] = {}

    def settle() -> None:
        got, ms = kids.wait()
        again = halves(ms, got, largest)
        if again:
            queue.extendleft(reversed(again))
            return
        for m, one in zip(ms, got["ok"] if "ok" in got else [got] * len(ms)):
            settle_one(m, one)

    def settle_one(m: dict, got: dict) -> None:
        if "error" in got:
            note(m, "failed", got["error"])
            return
        tw = got["ok"]
        if "rows" in tw:
            sampled.append({"step": m.get("step"), "event": m["event"], "spec": m["_spec"].id, "argmax": tw["argmax"],
                            "rows": tw["rows"]})
        kind = {True: "exact", False: "mismatched"}.get(tw.get("agree"), "failed")
        note(m, kind, None if kind == "exact" else (tw.get("why") or json.dumps(
            {k: v for k, v in tw.items() if k != "first_diff"})), tw)
        if kind == "mismatched":
            logger.info("mismatched %s event %s: %s", m["_spec"].id, m["event"], tw)

    while queue or kids.running:
        if not queue or len(kids.running) >= kids.jobs:
            settle()
            continue
        ms, *rest = pieces(queue.popleft(), largest)
        queue.extendleft(reversed(rest))
        kids.start(lambda ms=ms: evaluate_unit(ms), ms)
    if shard == 0:
        for event, op_, reason in res.report.refusals:
            step, module, op = where.get(event, (None, None, op_))
            for r in (by_launch[(step, layer_of(module), op or op_)], by_role[f"refused: {op_}"]):
                r["refused"] += 1
                r["reasons"][reason[:200]] += 1
    fold_doc = {"calls": len(every), "constants": len(res.instances) - len(every), "refused": res.report.unsupported,
                "errors": len(res.errors), "fold_s": fold_s}
    doc = {"capture": str(Path(a.capture)), "shard": [shard, of], "fold": fold_doc, "evaluated": len(mine),
           "by_launch": [{"step": k[0], "layer": k[1], "launch": k[2], **_plain(v)} for k, v in by_launch.items()],
           "by_role": {k: _plain(v) for k, v in by_role.items()}, "sampled_rows": sampled}
    (out / "table.json").write_text(json.dumps(_sorted(doc), indent=1, default=str) + "\n")
    _print(doc)
    return int(failing(doc))


def failing(doc: dict) -> bool:
    """Whether a table holds a Call that mismatched or failed, or a fold that raised."""
    return bool(doc["fold"]["errors"]) or any(r["mismatched"] or r["failed"] for r in doc["by_role"].values())


def units(ms: list[dict], batch: int, alone: Any) -> list[list[dict]]:
    """The Calls as a child takes them: one a Call ``alone`` says is evaluated on its own, the rest gathered by Definition,
    ``batch`` at most, a unit leaving as it fills and the unfilled ones last."""
    out: list[list[dict]] = []
    gathering: dict[str, list[dict]] = {}
    for m in ms:
        if alone(m):
            out.append([m])
            continue
        u = gathering.setdefault(m["_spec"].id, [])
        u.append(m)
        if len(u) >= batch:
            out.append(gathering.pop(m["_spec"].id))
    return out + list(gathering.values())


def halves(ms: list[dict], got: dict, largest: dict[str, int]) -> list[list[dict]]:
    """A unit of several Calls whose child died or ran out of memory, as its two halves to evaluate again, its Definition's
    ``largest`` lowered to the half so its later units go no larger; nothing for any other outcome."""
    if len(ms) < 2 or not str(got.get("error", "")).startswith(("died", "over ")):
        return []
    h = len(ms) // 2
    key = ms[0]["_spec"].id
    largest[key] = min(largest.get(key, h), h)
    return [ms[:h], ms[h:]]


def pieces(ms: list[dict], largest: dict[str, int]) -> list[list[dict]]:
    """A unit cut into pieces no larger than ``largest`` holds for its Definition."""
    c = largest.get(ms[0]["_spec"].id, len(ms))
    return [ms[i:i + c] for i in range(0, len(ms), c)]


def evaluate_many(ms: list[dict], operands: Any, run: Any, batch_bytes: int) -> list[dict]:
    """Calls of one Definition evaluated together: ``run(calls, their operands)`` gives their twins from one stacked
    `evaluate_batch`, over groups whose ``operands`` hold at least ``batch_bytes`` or the last. Each Call's ``{"ok": twin}``,
    or ``{"error"}`` for operands that raised; a group whose evaluation raises is evaluated a Call at a time, so an error
    is its own Call's."""
    out: list[dict] = [{} for _ in ms]
    held: list[tuple[int, list]] = []

    def flush() -> None:
        try:
            got = [{"ok": tw} for tw in run([ms[i] for i, _ in held], [x for _, x in held])]
        except Exception as e:  # noqa: BLE001 - each Call again alone, so an error is its own Call's
            logger.warning("%d Calls of %s evaluated together raised %s: each again alone", len(held), ms[0]["_spec"].id,
                           f"{type(e).__name__}: {str(e)[:200]}")
            got = []
            for i, x in held:
                try:
                    got += [{"ok": tw} for tw in run([ms[i]], [x])]
                except Exception as e:  # noqa: BLE001 - recorded: the Call failed
                    got.append({"error": f"{type(e).__name__}: {str(e)[:200]}"})
        for (i, _), one in zip(held, got):
            out[i] = one
        held.clear()
    for i, m in enumerate(ms):
        try:
            held.append((i, operands(m)))
        except Exception as e:  # noqa: BLE001 - recorded: the Call failed
            out[i] = {"error": f"{type(e).__name__}: {str(e)[:200]}"}
        if held and sum(x.nbytes for _, args in held for x in args) >= batch_bytes:
            flush()
    if held:
        flush()
    return out


def calls(res: Any) -> list[dict]:
    """The fold's instances that are Calls: a constant gate (a Compute's `Const` operand) writes no capture value."""
    return [m for m in res.instances if "const" not in m]


def _plain(r: dict) -> dict:
    return {**{k: r[k] for k in (*COUNTS, "words", "words_off")}, "specs": sorted(r["specs"]), "reasons": dict(r["reasons"])}


def _launch_key(t: dict) -> tuple[int, int, str]:
    return (-1 if t["step"] is None else t["step"], -1 if t["layer"] is None else t["layer"], str(t["launch"]))


def _sorted(doc: dict) -> dict:
    return {**doc, "by_launch": sorted(doc["by_launch"], key=_launch_key), "by_role": dict(sorted(doc["by_role"].items()))}


def _add(into: dict, r: dict) -> None:
    for k in (*COUNTS, "words", "words_off"):
        into[k] = into.get(k, 0) + r[k]
    into["specs"] = sorted(set(into.get("specs", [])) | set(r["specs"]))
    reasons = Counter(into.get("reasons", {}))
    reasons.update(r["reasons"])
    into["reasons"] = dict(reasons)


def _print(doc: dict) -> None:
    total = dict.fromkeys(COUNTS, 0)
    for role, r in doc["by_role"].items():
        for k in COUNTS:
            total[k] += r[k]
        write(f"{role:40s} exact {r['exact']:6d} mismatched {r['mismatched']:4d} failed {r['failed']:5d} "
              f"refused {r['refused']:4d}  {sorted(r['reasons'].items(), key=lambda kv: -kv[1])[:2]}")
    write(f"{'total':40s} " + " ".join(f"{k} {v}" for k, v in total.items()) + f" fold errors {doc['fold']['errors']}")


def merge(a: MergeOptions) -> int:
    docs = [json.loads((Path(s) / "table.json").read_text()) for s in a.shards]
    shards = sorted(d["shard"][0] for d in docs)
    of = {d["shard"][1] for d in docs}
    if len(of) != 1 or shards != list(range(next(iter(of)))):
        raise UsageError(f"shards {shards} of {sorted(of)}: give every shard of one K once")
    if len({d["fold"]["calls"] for d in docs}) != 1:
        raise UsageError("the shards folded different Calls: check one capture with one tree")
    by_launch: dict = {}
    by_role: dict = {}
    for d in docs:
        for t in d["by_launch"]:
            _add(by_launch.setdefault((t["step"], t["layer"], t["launch"]), {}), t)
        for role, r in d["by_role"].items():
            _add(by_role.setdefault(role, {}), r)
    doc = {"capture": docs[0]["capture"], "shards": len(docs), "fold": docs[0]["fold"],
           "evaluated": sum(d["evaluated"] for d in docs),
           "by_launch": [{"step": k[0], "layer": k[1], "launch": k[2], **v} for k, v in by_launch.items()],
           "by_role": by_role, "sampled_rows": sorted((r for d in docs for r in d.get("sampled_rows", ())), key=lambda r: r["event"])}
    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "table.json").write_text(json.dumps(_sorted(doc), indent=1, default=str) + "\n")
    _print(doc)
    return int(failing(doc))


COMMANDS = {"check": CheckOptions, "merge": MergeOptions}


def main(argv: list[str] | None = None) -> int:
    """The command line: ``check`` or ``merge`` and its options (`CheckOptions`, `MergeOptions`)."""
    p = argparse.ArgumentParser(prog="python -m verity_vllm.check.call_match")
    commands = p.add_subparsers(dest="command", required=True)
    for name, cls in COMMANDS.items():
        sp = commands.add_parser(name, help=cls.__doc__)
        for f in dataclasses.fields(cls):
            flags, kw = f.metadata["flags"], dict(f.metadata["kw"])
            if flags[0].startswith("-"):
                kw |= {"dest": f.name, "required": "default" not in kw}
            sp.add_argument(*flags, **kw)
    got = vars(p.parse_args(argv))
    a = COMMANDS[got.pop("command")](**got)
    return check(a) if isinstance(a, CheckOptions) else merge(a)


if __name__ == "__main__":
    raise SystemExit(main())
