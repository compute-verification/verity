"""`main`'s row commitment as recursion's (`VStar.FlockPlainFrames.rowCom`, which `flock-run row-commit` computes) is
`commit_rows`' commit string on a message of whole words, its row, and `hm96`'s of the message's SHA-512 on one of odd
length; the empty message, whose empty row `commit_rows` refuses, it refuses too."""
from __future__ import annotations

import hashlib
import json
import struct
import subprocess
from pathlib import Path

import pytest
import verity_difftest as D
from test_flock_run import LEAN
from verity_flock.rec_live import commit_rows, message_rows, top_rows

from verity.commitments import hm96


def _salt(k: int) -> bytes:
    return bytes((k * 7 + i) % 256 for i in range(hm96.SHA512.salt_bytes))


def _words(message: bytes) -> list[int]:
    return list(struct.unpack(f"<{len(message) // 2}H", message))


def test_the_row_commitment_is_commit_rows_on_a_row_hm96_on_an_odd_message_and_refuses_the_empty_one(tmp_path: Path) -> None:
    rows = [*message_rows([(3 << 100) + 5, 1 << 127, 0, 77]), *top_rows(bytes(range(64)) * 2), [0xFFFF] * 4096, [9]]
    rows = [struct.pack(f"<{len(r)}H", *r) for r in rows]
    others = [b"\x01", bytes(range(255))]
    messages = rows + others + [b""]
    pairs = [(m, _salt(k)) for k, m in enumerate(messages)]
    (tmp_path / "pairs.bin").write_bytes(b"".join(struct.pack("<I", len(b)) + b for pair in pairs for b in pair))
    out = subprocess.run([str(D.build(LEAN, "flock-run")), "row-commit", str(tmp_path / "pairs.bin")],
                         capture_output=True, text=True, check=True)
    inst = hm96.SHA512
    want = commit_rows([_words(m) for m in rows], [s for _, s in pairs[:len(rows)]]) + [
        inst.commit_string(inst.default_key, hashlib.sha512(m).digest(), s) for m, s in pairs[len(rows):-1]]
    assert json.loads(out.stdout) == [w.hex() for w in want] + [None]
    with pytest.raises(ValueError, match="positive"):
        commit_rows([[]], [_salt(0)])
