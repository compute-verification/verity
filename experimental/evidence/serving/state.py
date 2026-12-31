"""How much of the carried state the gates of one scheduler step read, as the state grows and the run stays the same."""
import json, math, subprocess
import case
from case import BIN, OUT, recorded
run = recorded("fake")
print("positions registers | registers read by a step (max) | gates | tests | explicit wiring bits per scan")
def cost(S):
    return sum(2 * int(math.log2(i + 1)) + 2 for i in range(S))
for l in (16, 32, 64, 128):
    run["positions"] = l
    json.dump(case.prepare(run), open(f"{OUT}/state.case.json", "w"))
    subprocess.run([BIN, f"{OUT}/state.case.json", f"{OUT}/state.out.json"], check=True, stdout=subprocess.DEVNULL)
    ev = json.load(open(f"{OUT}/state.out.json"))["events"]
    tests = sum(e[0] == "test" for e in ev)
    ev = [e for e in ev if e[0] == "gate"]
    starts = [i for i, e in enumerate(ev) if e[0] == "gate" and e[2] == ["const", run["budget"]]
              and (i == 3 or (i > 3 and ev[i-1][2] == "sub" and ev[i-2][2] == "add"))]
    assert len(starts) == 4, starts
    reads = []
    for a, b in zip(starts, starts[1:] + [len(ev)]):
        made = {e[1] for e in ev[a:b]}
        ops = [w for e in ev[a:b] for w in e[3:]]
        reads.append(len({json.dumps(w) for w in ops} - {json.dumps(m) for m in made}))
    S = run["requests"] * (l * (run["layers"] + 1) + 14) + l + 25
    print(l, S, "|", max(reads), reads, "|", len(ev), "|", tests, "|", cost(S))
S = 2718043673
k = int(math.log2(S)); bits = sum((2*j+2) * (min(2**(j+1), S+1) - 2**j) for j in range(k+1))
print("256 x 131072 x 80:", S, "registers, explicit wiring", bits/8/1e9, "GB per scan")
