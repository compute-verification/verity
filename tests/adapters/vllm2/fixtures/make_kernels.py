"""Writes kernels.json: the op-circuit ids (Definition and statics) the old compiler planned for rank 0 of step 0 of
the GLM-5.3 eight-rank B300 epoch. Run with the oracle's plan file as its argument."""

import gzip
import json
import sys
from pathlib import Path

ids: set[str] = set()
with gzip.open(sys.argv[1], "rt") as f:
    for line in f:
        record = json.loads(line)
        if record["step"] == 0 and record["rank"] == 0:
            ids |= {c["id"] for c in record["calls"] if not c["id"].startswith("Const")}
(Path(__file__).with_name("kernels.json")).write_text(json.dumps(sorted(ids), indent=0) + "\n")
