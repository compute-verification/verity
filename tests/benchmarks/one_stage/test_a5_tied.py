"""a5's stream on a window whose program takes a value an earlier docket registered first: the Spec names the value and
the stream registers the window's docket under the tie."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

from verity.circuits.codec import descriptor_id
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate_batch
from verity.circuits.ops import gemm as G
from verity.commitments import docket_digest as DD
from verity.commitments import domains as DM
from verity.commitments import randomness as RND
from verity.commitments import registered_value as RV
from verity.commitments.periods import interface as IF, rows as CS
from verity.protocols.proof.spot.prover import docket as DK
from verity.protocols.proof.spot.verifier.one_stage import registered as REG

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parents[2] / "benchmarks" / "one_stage"))
sys.path.insert(0, str(HERE.parents[2] / "benchmarks" / "prove_path"))
sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "verity" / "protocols" / "proof" / "spot" / "verifier"))
import a5 as A5  # noqa: E402
import fake_challenger as FC  # noqa: E402
import records_audit as RA  # noqa: E402

K = 64
COORD = bind(G.ScaledMmS8Coordinate, K=K, **G.GEMM_SM120_S8)
NAME = "tied-table/0"
RUN = "ab" * 64
N = 8
RATE = f"stratified-rate:2/{N}"


def _tied(d: Path):
    """`N` coordinates, each reading its weight scale, one 32-bit word, from a table of four that an earlier docket W
    registered first and the circuit's program takes (`IF.Registered.values`), the window's docket chained right
    after W: -> W and the members' public bodies."""
    rng = np.random.default_rng(2)
    scales = (np.abs(rng.standard_normal(4)) / 127).astype(np.float32)
    theirs = RV.Registered.commit("test/program", NAME, [[int(v)] for v in scales.view(np.uint32)], word_bits=32,
                                  schema=REG.SCHEMA_V2)
    w = {"format": DM.REGISTRATION, "registered": [theirs.entry()], "previous": None}
    read = IF.Read(descriptor_id(COORD), "sw", NAME, 0, (N // 4, 4), 0, (0, 2))
    circuit = IF.Circuit("test", ((COORD, N),), registered=IF.Registered(
        {NAME: 8}, reads=(read,), values=(NAME,), formats={NAME: {"row_schema": REG.SCHEMA_V2, "word_bits": 32}}))
    win = IF.Window(circuit, RUN, RND.parse_design("stratified:2"), 4, registered={NAME: theirs})
    x, wr = (rng.integers(-128, 128, (N, K)).astype(np.int8) for _ in range(2))
    sx = (np.abs(rng.standard_normal(N)) / 127).astype(np.float32)
    ins = [x.view(np.uint8), sx.view(np.uint32), wr.view(np.uint8), scales[np.arange(N) % 4].view(np.uint32)]
    win.record(COORD, ins, [np.asarray(evaluate_batch(COORD, *ins, kernel="reference"), dtype=np.uint16)])
    c = win.close()
    win.write(c, d, {"label": "test"}, registrar=DK, previous=DD.digest(w))
    return w, {m.key: c.public_body(k) for k, m in enumerate(win.window.members)}


def test_a_wired_windows_tied_value_is_named_by_its_spec_and_its_docket_registers(tmp_path):
    w, publics = _tied(tmp_path)
    doc, rec = (json.loads((tmp_path / f).read_text()) for f in ("circuit.json", "registration.json"))
    mine, _doc, _sets = RA.verifier_window(tmp_path, RATE, None)
    tied, _pins = RA.tie_of(doc, w, None)
    a = argparse.Namespace(rule=RATE, session_timeout=1, window_root=mine.run, delta=0.5, tie=tied)
    assert A5.program_values(mine.program) == () and A5.tied_values(a, mine.program) == ((NAME, 4, 32),)
    assert A5.tied_values(argparse.Namespace(), mine.program) == ()
    leaf, want = CS.leaf_layer(publics), CS.expected_ports(mine)
    stream, counts = A5.stream_of(a, mine, [{"defn": COORD, "m": m, "st": {}} for m in mine.members], want, leaf,
                                  FC.Challenger("a5-tied"))
    got = stream.register(rec, want, leaf_layer=leaf, window_root=a.window_root, counts=counts,
                          work_table=mine.work_table, partition=mine.partition, **A5.registering(a))
    assert got.digest == DD.digest(rec)
