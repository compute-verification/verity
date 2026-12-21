"""Produce one deterministic CPU example with the repository's P2 encoder."""
from pathlib import Path
import sys

from verity.protocols.accounting.memory.pous.verifier.schemes.p2 import P2Params, encode_segment
from verity.protocols.accounting.memory.pous.verifier.setup import commit, sample_salt

params = P2Params(16448, 21065, 4, 2)
segments = [bytes([i + 1]) * params.segment_bytes for i in range(params.segments)]
digest = commit(params, segments)
salt = sample_salt(bytes(64), digest)
with Path(sys.argv[1]).open("xb") as f:
    f.write(digest)
    f.write(salt)
    for i, segment in enumerate(segments):
        f.writelines(encode_segment(params, None, salt, i, segment))
