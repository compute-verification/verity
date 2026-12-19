"""session.sh's Python: the checkpoint's staging or generation, the selector build's digest, the benchmark with its stages
marked, and the summary of every step from the step rows and the marks."""

from __future__ import annotations

import argparse
import functools
import hashlib
import importlib.util
import json
import re
import shutil
import sys
import tempfile
import time
import tomllib
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

HERE = Path(__file__).resolve().parent
ROOT = next(p for p in HERE.parents if (p / "AGENTS.md").is_file())
SHELL = ("cpu_suite", "build_selectors", "selector_ties", "stage_checkpoint")
RUN = ("adapter", "serve", "close_epoch", "replay_figure", "precheck_figure", "guard")
STEPS = SHELL + RUN
# the functions each of the benchmark's stages is timed by: (module, attribute, stage)
TIMED = (("benchmark", "launch", "serve"), ("benchmark", "drive", "serve"), ("benchmark", "recorded", "serve"),
         ("benchmark", "close", "close_epoch"), ("verity_vllm", "Adapter", "adapter"),
         ("verity_vllm.adapter", "aligned", "replay_figure"), ("verity_vllm.adapter", "prechecked", "precheck_figure"))


def supported() -> dict[str, Any]:
    return tomllib.loads((ROOT / "adapters/vllm/supported.toml").read_text())


def configuration(name: str) -> str:
    """``name``, else supported.toml's one configuration; exits naming them where neither is."""
    names = sorted(supported())
    if name in names or (not name and len(names) == 1):
        return name or names[0]
    sys.exit(f"CONFIGURATION={name!r}: name one of {names}")


def refusal(log: Path, rc: object) -> tuple[str, str]:
    """The last refusal of the adapter's ``log`` names, as (reason, detail), else (``exit rc``, its last line)."""
    from verity_vllm.errors import REASONS

    lines = [line.rstrip() for line in log.open(errors="replace") if line.strip()] if log.exists() else []
    pattern = re.compile(rf"Refused: ({'|'.join(map(re.escape, REASONS))}): (.*)")
    hits = [m for line in lines if (m := pattern.search(line))]
    if hits:
        return hits[-1][1], hits[-1][2][:2000]
    return f"exit {rc}", (lines[-1] if lines else "no output")[:2000]


def row(step: str, passed: bool | None, reason: str | None = None, detail: str | None = None,
        seconds: float | None = None) -> dict[str, Any]:
    return {"step": step, "ran": passed is not None, "pass": passed, "reason": reason, "detail": detail,
            "seconds": None if seconds is None else round(seconds, 1)}


def run_rows(marks: Sequence[dict[str, Any]], rc: int | None, out: Path) -> list[dict[str, Any]]:
    """The benchmark's stages as steps, from its marks and its exit ``rc`` (None while it runs or where the job ended inside
    it), up to the first that did not pass, then the guard as the record in ``out`` states it. A stage's failure is its
    refusal: for ``serve`` the one a server's log names, else the one it raised, else run.log's."""
    rows = []
    for stage in RUN[:-1]:
        ms = [m for m in marks if m["stage"] == stage]
        if not ms:
            if rc is None:
                rows.append(row(stage, False, "killed", "the job ended inside it"))
            elif rc:
                rows.append(row(stage, False, *refusal(out / "run.log", rc)))
            return rows
        failed = next((m for m in ms if m["event"] == "failed"), None)
        seconds = ms[-1]["t"] - ms[0]["t"]
        if failed is not None:
            told = [refusal(out / log, rc) for log in ("recording.log", "stock.log")] if stage == "serve" else []
            reason, detail = next((t for t in told if not t[0].startswith("exit ")), (failed["reason"], failed["detail"]))
            rows.append(row(stage, False, reason, detail, seconds))
        elif ms[-1]["event"] == "start":
            rows.append(row(stage, False, "killed", "the job ended inside it", None) if rc is None
                        else row(stage, False, *refusal(out / "run.log", rc), seconds))
        else:
            unstated = next((m["value"] for m in ms if isinstance(m.get("value"), str)), None)
            rows.append(row(stage, True, None, unstated and f"the circuit is refused ({unstated}); the plans are measured",
                            seconds))
        if not rows[-1]["pass"]:
            return rows
    if rc is not None and (out / "result.json").is_file():
        guard = json.loads((out / "result.json").read_text())["guard"]
        rows.append(row("guard", guard["held"], None if guard["held"] else "guard-failed", guard["checked"]))
    return rows


def summary(steps: Path, out: Path, configuration: str, current: str, rc: int | None) -> dict[str, Any]:
    """Every step: the shell's rows in ``steps``, the benchmark's from ``out``'s marks once it ran (``current`` ``run`` while
    it runs, else its exit ``rc``), ``current`` killed where the job ended inside it, the rest not reached."""
    got = {r["step"]: r for r in map(json.loads, steps.read_text().splitlines())} if steps.exists() else {}
    marks = out / "stages.jsonl"
    if current == "run" or rc is not None:
        ms = [json.loads(m) for m in marks.read_text().splitlines()] if marks.exists() else []
        got |= {r["step"]: r for r in run_rows(ms, rc, out)}
    if current in SHELL and current not in got:
        got[current] = row(current, False, "killed", "the job ended inside it")
    rows = [got.get(s, row(s, None)) for s in STEPS]
    return {"configuration": configuration, "steps": rows, "ok": all(r["pass"] for r in rows)}


@functools.cache
def generator() -> Any:
    """checkpoint.py, which writes a generated checkpoint."""
    spec = importlib.util.spec_from_file_location("serving_checkpoint", HERE / "checkpoint.py")
    assert spec is not None and spec.loader is not None
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def pin(repo: str, revision: str) -> dict[str, Any]:
    """adapters/vllm/manifests/checkpoints.json's entry for ``repo`` at ``revision``; exits where it has none."""
    found = next((c for c in json.loads((ROOT / "adapters/vllm/manifests/checkpoints.json").read_text())["checkpoints"]
                  if (c["repo"], c["revision"]) == (repo, revision)), None)
    if found is None:
        sys.exit(f"adapters/vllm/manifests/checkpoints.json pins no {repo}@{revision}")
    return found


def stage(directory: Path, name: str, present: bool) -> None:
    """The checkpoint of configuration ``name`` into ``directory``, or ``present`` there, and checked. A hub
    checkpoint's shards are each held to their sha256 in adapters/vllm/manifests/checkpoints.json. A generated one is
    written by checkpoint.py from its base's config.json and tokenizer files, the only files fetched of the base, and
    its shards held to the lengths its tensors make."""
    from verity_vllm.configuration import Generated, Hub, load

    start = time.monotonic()
    c = load(name)
    if isinstance(c.checkpoint.source, Generated):
        try:
            generated(directory, c, present)
        except (ValueError, OSError) as e:
            sys.exit(f"{name}: {e}")
        print(f"{directory}: generated from {c.checkpoint.source.base}'s config.json, in {time.monotonic() - start:.0f} s")
        return
    assert isinstance(c.checkpoint.source, Hub)
    want = pin(c.checkpoint.source.repo, c.checkpoint.source.revision)
    if not present:
        from huggingface_hub import snapshot_download

        snapshot_download(want["repo"], revision=want["revision"], local_dir=directory,
                          allow_patterns=["*.json", "*.safetensors", "*.txt", "*.model", "*.py", "*.jinja"])

    def wrong(shard: str) -> str | None:
        if not (directory / shard).is_file():
            return shard
        h = hashlib.sha256()
        with (directory / shard).open("rb") as f:
            while chunk := f.read(1 << 24):
                h.update(chunk)
        return None if h.hexdigest() == want["safetensors_sha256"][shard] else shard

    with ThreadPoolExecutor(16) as pool:
        if bad := [n for n in pool.map(wrong, want["safetensors_sha256"]) if n]:
            sys.exit(f"shards not the pin's: {bad}")
    print(f"{directory}: {len(want['safetensors_sha256'])} shards the pin's, in {time.monotonic() - start:.0f} s")


def generated(directory: Path, c: Any, present: bool) -> None:
    """``c``'s generated checkpoint written into ``directory``, or ``present`` there, and checked; ValueError where not."""
    from verity_vllm.configuration import Hub, load

    k = generator()
    if not present:
        base = load(c.checkpoint.source.base).checkpoint.source
        assert isinstance(base, Hub)
        want = pin(base.repo, base.revision)
        from huggingface_hub import snapshot_download

        fetched = Path(tempfile.mkdtemp(prefix="base.", dir=directory.parent))
        try:
            snapshot_download(want["repo"], revision=want["revision"], local_dir=fetched,
                              allow_patterns=["config.json", *k.COPIED])
            k.generate(c.name, fetched, directory)
        finally:
            shutil.rmtree(fetched)
    data = (directory / "config.json").read_bytes()
    if hashlib.sha512(data).hexdigest() != c.checkpoint.config_sha512:
        raise ValueError(f"{directory}/config.json is not {c.name}'s")
    k.check(json.loads(data), directory)


def selectors(manifest: Path, configuration: str) -> None:
    """Refuse a selector build in ``manifest`` whose sources' digest is not the one the configuration names."""
    from verity_vllm.configuration import load

    want = load(configuration).build.extensions["canonical-dsa-topk"]
    for key, build in json.loads(manifest.read_text())["builds"].items():
        if build["digest"] != want:
            sys.exit(f"the {key} build is of sources {build['digest']}, supported.toml names {want}")


def timed(marks: Path, stage: str, fn: Callable[..., Any]) -> Callable[..., Any]:
    def mark(event: str, **kw: Any) -> None:
        with marks.open("a") as f:
            f.write(json.dumps({"stage": stage, "event": event, "t": time.time(), **kw}) + "\n")

    def wrapped(*a: Any, **kw: Any) -> Any:
        mark("start")
        try:
            out = fn(*a, **kw)
        except BaseException as e:
            mark("failed", reason=getattr(e, "reason", type(e).__name__), detail=str(getattr(e, "detail", e))[:2000])
            raise
        mark("end", value=out if isinstance(out, str) else None)
        return out
    return wrapped


def serve(marks: Path, argv: Sequence[str]) -> int:
    """`verity bench` of this benchmark on ``argv``, each stage of `TIMED` marked in ``marks``."""
    import verity_vllm
    import verity_vllm.adapter

    sys.path.insert(0, str(ROOT))
    package = ".".join(HERE.relative_to(ROOT).parts)
    bench = importlib.import_module(f"{package.rsplit('.', 1)[0]}.bench")
    modules = {"benchmark": importlib.import_module(f"{package}.benchmark"), "verity_vllm": verity_vllm,
               "verity_vllm.adapter": verity_vllm.adapter}
    for module, name, stage in TIMED:
        setattr(modules[module], name, timed(marks, stage, getattr(modules[module], name)))
    return bench.main([HERE.name, *argv])


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="command", required=True)
    s = sub.add_parser("record", help="append a shell step's row: its exit and its log's refusal")
    s.add_argument("steps", type=Path)
    s.add_argument("step", choices=SHELL)
    s.add_argument("rc", type=int)
    s.add_argument("log", type=Path)
    s.add_argument("seconds", type=float)
    s = sub.add_parser("summary", help="write OUT/summary.json")
    s.add_argument("steps", type=Path)
    s.add_argument("out", type=Path)
    s.add_argument("configuration")
    s.add_argument("--current", default="")
    s.add_argument("--rc", type=int, default=None, help="the benchmark's exit, once it has exited")
    s.add_argument("--report", action="store_true", help="print the first step that failed, or that all passed")
    s = sub.add_parser("configuration", help="print the configuration the run serves")
    s.add_argument("name", nargs="?", default="")
    s = sub.add_parser("stage")
    s.add_argument("directory", type=Path)
    s.add_argument("configuration")
    s.add_argument("--present", action="store_true", help="check the shards already there, fetching nothing")
    s = sub.add_parser("selectors")
    s.add_argument("manifest", type=Path)
    s.add_argument("configuration")
    s = sub.add_parser("serve", help="the benchmark's arguments follow --")
    s.add_argument("marks", type=Path)
    s.add_argument("run", nargs=argparse.REMAINDER)
    a = ap.parse_args(argv)
    if a.command == "record":
        r = row(a.step, a.rc == 0, *(refusal(a.log, a.rc) if a.rc else (None, None)), a.seconds)
        with a.steps.open("a") as f:
            f.write(json.dumps(r) + "\n")
    elif a.command == "summary":
        s = summary(a.steps, a.out, a.configuration, a.current, a.rc)
        (a.out / "summary.json").write_text(json.dumps(s, indent=1) + "\n")
        failed = next((r for r in s["steps"] if r["pass"] is False), None)
        if a.report:
            print(f"session: FAILED {failed['step']}: {failed['reason']}: {failed['detail']}" if failed else
                  f"session: {'every step passed' if s['ok'] else 'stopped before every step ran'}; {a.out}")
    elif a.command == "stage":
        stage(a.directory, a.configuration, a.present)
    elif a.command == "configuration":
        print(configuration(a.name))
    elif a.command == "selectors":
        selectors(a.manifest, a.configuration)
    else:
        return serve(a.marks, a.run[1:] if a.run[:1] == ["--"] else a.run)
    return 0


if __name__ == "__main__":
    sys.exit(main())
