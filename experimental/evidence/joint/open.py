"""Disclose only the RoPE rows used by the two products in this CPU example."""
from pathlib import Path
import sys
import json

source, output = map(Path, sys.argv[1:3])
body = source.read_bytes().split(b"\n", 1)[1]
if len(body) != 96 * 448:
    raise ValueError("unexpected RoPE opening layout")

def opening(i):
    start = 96 * 128 + i * 192
    return body[i * 128:(i + 1) * 128] + body[start:start + 192]

# Only the trivial proof test receives the additional sampled openings.
if len(sys.argv) == 4:
    heads = json.loads(Path(sys.argv[3]).read_text())["units"]
    if len(heads) != 16 or heads != sorted(set(heads)) or not all(0 <= i < 32 for i in heads):
        raise ValueError("invalid subset")
    (output / "trivial").write_bytes(b"".join(opening(3*h+p) for h in heads for p in range(3)))
    sys.exit(0)

# The first 16 coefficient rows form the fixed right operand. Each
# consecutive group of 16 output rows forms a fresh left operand.
indices = [3 * h + 1 for h in range(16)] + [3 * h + 2 for h in range(32)]
rows = [opening(i) for i in indices]
(output / "openings").write_bytes(b"".join(rows))
(output / "operand").write_bytes(b"".join(
    b"\x00\x00" + row[j:j + 2] for row in rows[:16] for j in range(0, 128, 2)
))
