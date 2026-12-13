"""The two-member window and its records audit (`tests/benchmarks/one_stage/test_audit_two_members.py` says what each
part is): the window `window` writes, the binaries `binaries` builds, and `audit`, ``records_audit.py audit`` on it in a
process of its own on a local challenger's coins."""
from __future__ import annotations

import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path

import numpy as np

from verity.circuits.codec import descriptor_id, program_digest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.ops import gemm as G
from verity.commitments import docket_digest as DD
from verity.commitments import randomness as RND
from verity.commitments import registered_value as RV
from verity.commitments.periods import interface as IF
from verity.protocols.proof.spot.prover import docket as DK
from verity.protocols.proof.spot.verifier.one_stage import registered as REG

ROOT = Path(__file__).resolve().parents[2]
LEAN = ROOT / "verity" / "protocols" / "proof" / "flock" / "verifier" / ".lake" / "build" / "bin"
BUILD = ROOT / "verity" / "protocols" / "proof" / "flock" / "prover" / "check_build.sh"
TMPL_UNIT = ROOT / "tests" / "verity" / "protocols" / "proof" / "flock" / "prover" / "lean" / "TmplUnit.lean"
#: `check_build.sh bin`'s exit where the machine has no Flock checkout, not its toolchain or not its crates
NOTHING_TO_BUILD_ON = 3
KS = (128, 256)
TEMPLATES = tuple(bind(G.ScaledMmS8Coordinate, K=k, **G.GEMM_SM120_S8) for k in KS)
DESIGN = "stratified:1"
RULE = "stratified-rate:1/2"
RUN = "ab" * 64
#: the interleaved window's order of C's root: K = 128's two units, one range each, around K = 256's one
INTERLEAVED = tuple((descriptor_id(TEMPLATES[t]), u, 1) for t, u in ((0, 0), (1, 0), (0, 1)))
#: the interleaved window's design, which `ALL` names over its three proof blocks
INTERLEAVED_DESIGN = "stratified:3"
#: the rate that samples every proof block
ALL = "stratified-rate:1/1"


class Missing(Exception):
    """A binary the audit needs is not on this machine and is not built here."""


def fixed(w, seed: int = 0) -> dict[str, bytes]:
    """Salts handed in for every port a commit takes in full (`rows.full_ports`), so two commits of one period are one
    commitment."""
    from verity.commitments.periods import rows

    w = getattr(w, "window", w)
    return {p: hashlib.shake_256(f"{seed} {p}".encode()).digest(n * rows.SALT_BYTES) for p, n in rows.full_ports(w).items()}


def window(d: Path, own: str | None = None, tie: dict | None = None, after: dict | None = None,
           interleaved: bool = False) -> Path:
    """The window written to ``d``. ``own``: the K = 128 proof blocks read their ``sw`` from a value of that name the
    Program takes, registered afresh under the run root as one 32-bit word a unit, the width it is read at, and the window
    is in the run-inputs form (`IF.Circuit`'s ``run_inputs``), the one whose positions give a registered input node its
    rows (`Flock.OneCircuit.pos`). ``tie``: an earlier record W, which registers that value first instead (its entry is
    added to W's ``registered``), the window's docket chained right after W. ``after``: an earlier record W the window's
    docket is chained right after, none of whose values the window takes. ``interleaved``: K = 128 has two units in
    C's root, one range each around K = 256's (`INTERLEAVED`), under `INTERLEAVED_DESIGN`, in the run-inputs form, since
    a template split into members has its ports read from its run input nodes."""
    units = (2, 1) if interleaved else (1, 1)
    rng = np.random.default_rng(0)
    data = []
    for k, n in zip(KS, units):
        x, w = (rng.integers(-128, 128, (n, k)).astype(np.int8) for _ in range(2))
        sx, sw = ((np.abs(rng.standard_normal(n)) / 127).astype(np.float32) for _ in range(2))
        data.append((x, w, sx, sw))
    a = units[0]
    reg = None if own is None else IF.Registered({own: 2 * a}, reads=(
        IF.Read(descriptor_id(TEMPLATES[0]), "sw", own, 0, (a,), 0, (2 if a > 1 else 0,)),), values=(own,),
        formats={own: {"row_schema": REG.SCHEMA_V2, "word_bits": 32}})
    circuit = IF.Circuit("interleaved" if interleaved else "two-members", tuple(zip(TEMPLATES, units)), registered=reg,
                         run_inputs=interleaved or own is not None, order=INTERLEAVED if interleaved else None)
    values = {} if own is None else {own: RV.Registered.commit(program_digest(circuit.program()[0]), own,
                                                                [[v] for v in data[0][3].view(np.uint32).tolist()],
                                                                word_bits=32, schema=REG.SCHEMA_V2,
                                                                window=RUN if tie is None else None)}
    if tie is not None:
        tie["registered"].append(values[own].entry())
    earlier = tie if tie is not None else after
    win = IF.Window(circuit, RUN, RND.parse_design(INTERLEAVED_DESIGN if interleaved else DESIGN), 4, registered=values)
    for t, k, (x, w, sx, sw) in zip(TEMPLATES, KS, data):
        ins = [x.view(np.uint8), sx.view(np.uint32), w.view(np.uint8), sw.view(np.uint32)]
        out = np.asarray(evaluate_batch(t, *ins, kernel="reference"), dtype=np.uint16)
        win.record(t, ins, [out])
    win.write(win.close(salts_of=fixed(win)), d, {"label": "test"}, registrar=DK,
              previous=None if earlier is None else DD.digest(earlier))
    return d


def tmpl_unit_exe(d: Path) -> Path:
    """`flock-tmpl-unit` compiled into ``d``: a Lake package of its own there that requires the verifier's package by
    path, so it links that package's build (which `binaries` holds built) and copies none of it."""
    pkg = d / "flock-tmpl-unit-pkg"
    pkg.mkdir(parents=True, exist_ok=True)
    verifier = LEAN.parents[2]
    for f in (verifier / "lean-toolchain", TMPL_UNIT):
        (pkg / f.name).write_bytes(f.read_bytes())
    (pkg / "lakefile.toml").write_text(
        f'name = "flock_tmpl_unit"\n\n[leanOptions]\nautoImplicit = false\n\n[[require]]\nname = "flock_verifier"\n'
        f'path = "{verifier}"\n\n[[lean_exe]]\nname = "flock-tmpl-unit"\nroot = "{TMPL_UNIT.stem}"\n')
    p = subprocess.run(["lake", "build", "flock-tmpl-unit"], cwd=pkg, capture_output=True, text=True)
    exe = pkg / ".lake" / "build" / "bin" / "flock-tmpl-unit"
    if p.returncode != 0 or not exe.is_file():
        raise RuntimeError(f"lake build flock-tmpl-unit in {pkg}: {p.stdout[-2000:]}\n{p.stderr[-2000:]}")
    return exe


def binaries(d: Path, tmpl_unit: Path | None = None, compiled: bool = False) -> dict[str, Path]:
    """The prover, built into ``d``, the Lean verifier and the outer prover. Refuses with `Missing` where check's
    lean-build step has not built the Lean ones or this machine has nothing to build the prover on. ``tmpl_unit``: a
    built `flock-tmpl-unit`, which a window of a served model's size needs: the one made here is interpreted unless
    ``compiled`` (`tmpl_unit_exe`)."""
    lean = {"lean": LEAN / "verity-verify-proof", "zk-server": LEAN / "flock-zk-server", "lower": LEAN / "flock-lower-check"}
    if not all(p.is_file() for p in lean.values()):
        raise Missing(f"no {' or '.join(p.name for p in lean.values())} under {LEAN}: check's lean-build step builds them")
    prover = d / "flock-circuit"
    p = subprocess.run(["bash", str(BUILD), "bin", str(prover)], capture_output=True, text=True)
    if p.returncode == NOTHING_TO_BUILD_ON:
        raise Missing(p.stderr.strip())
    if p.returncode != 0 or not prover.is_file():
        raise RuntimeError(f"check_build.sh bin: {p.stdout[-2000:]}\n{p.stderr[-4000:]}")
    # the door's member circuits are templated: the prover reads each unit placed by `flock-tmpl-unit`, here run on the
    # verifier package's build rather than built as an executable of a copy of it
    if tmpl_unit is None and compiled:
        tmpl_unit = tmpl_unit_exe(d)
    if tmpl_unit is None:
        tmpl_unit = d / "flock-tmpl-unit"
        tmpl_unit.write_text(f"#!/bin/sh\ncd {LEAN.parents[2]} && exec lake env lean --run {TMPL_UNIT} \"$@\"\n")
        tmpl_unit.chmod(0o755)
    return {"bin": prover, **lean, "tmpl-unit-bin": tmpl_unit}


def audit(tmp: Path, window: Path, binaries: dict[str, Path], *flags: str,
          more: dict[str, str] | None = None, design: str = RULE, ports: int = 2,
          run: str = RUN) -> tuple[int, dict, Path, str]:
    """``records_audit.py audit`` of ``window`` into ``tmp/audit`` as `v3c_audit` runs it, on a local challenger's coins,
    under the rate ``design`` (``--sampling-design``, `RULE` unless given), which names the window's sampling design
    over its proof blocks, on ``ports`` reserved ports (at least the sessions it runs), held to the run root ``run``
    (``--run``: a served window's is its serve's), with ``more`` added to its environment -> (its exit code, its
    summary, its out directory, the end of its output for a failure's message)."""
    out, main = tmp / "audit", tmp / "main.txt"
    main.write_text(subprocess.run(["git", "-C", str(ROOT), "rev-list", "--first-parent", "HEAD"], capture_output=True,
                                   text=True, check=True).stdout)
    m0 = os.pathsep.join(str(ROOT / p) for p in ("", "benchmarks/numerical/python",
                                                 "verity/protocols/proof/flock/prover/python", "adapters/vllm"))
    argv = [sys.executable, str(ROOT / "benchmarks" / "prove_path" / "records_audit.py"), "audit", "--window", str(window),
            "--sampling-design", design, "--circuit", hashlib.sha512((window / "circuit.json").read_bytes()).hexdigest(),
            "--run", run, "--challenger", "local", "--main", str(main), "--m0-pythonpath", m0,
            *(x for k, p in binaries.items() for x in (f"--{k}", str(p))), "--ports", str(ports), "--out", str(out), *flags]
    # no setting of the prover's or the sessions' that the caller's environment happens to hold (FC_*, FLOCK_CHALLENGER)
    env = {k: v for k, v in os.environ.items() if not k.startswith(("FC_", "FLOCK_"))}
    p = subprocess.run(argv, cwd=ROOT, capture_output=True, text=True,
                       env={**env, "RAYON_NUM_THREADS": "4", "RUST_MIN_STACK": str(64 << 20), **(more or {})})
    summary = json.loads((out / "summary.json").read_text()) if (out / "summary.json").is_file() else {}
    return p.returncode, summary, out, f"{p.stdout[-6000:]}\n{p.stderr[-6000:]}"
