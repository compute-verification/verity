"""How many earlier wires the gates of one step read, as the cache grows and the run stays the same."""
import case, check
from case import recorded

print("positions | wires in one step's call | most earlier wires read by a step")
for positions in (16, 32, 64, 128):
    run = {**recorded("stops"), "positions": positions}
    out = check.serving(f"state-{positions}", case.prepare(run), case.program(run))
    steps = [c for c in out["calls"] if c["name"] == "step"]
    reads = []
    for c in steps:
        operands = {w for e in out["events"] if e[0] == "gate" and c["start"] <= e[1] < c["stop"] for w in e[3:]}
        reads.append(sum(w < c["start"] for w in operands))
    width = steps[0]["inputs"]  # the wires themselves when there are few
    print(positions, len(width) if isinstance(width, list) else width, max(reads), sep=" | ")
