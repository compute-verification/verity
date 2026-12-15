# Verity

Verity represents computations as Boolean circuits. Its protocols check claims about those computations
and account for compute, memory and network use. The runtime carries messages between the parties.

## Run two parties on a CPU

The [deadline example](../tests/verity/runtime/deploy_example.py) gives a responder five simulated milliseconds
to return the SHA-512 of a challenger's nonce. Run this from the repository root with Python 3.12.
It uses only the standard library and files in this checkout.

~~~sh
state=$(mktemp -d)
PYTHONPATH=tests/verity/runtime python3.12 -B - "$state" <<'PY'
import sys
from pathlib import Path
import deploy_example as example
from verity.runtime.runner import run

parties = ["challenger", "responder"]
result = run(example.config(), parties, "simulated", sys.argv[1], protocols=example.PROTOCOLS,
             keys=example.keys(*parties), verify=example.verify, seed=b"example")
print(result.status, result.outcomes["responder"]["outcome"]["ok"])
assert (Path(sys.argv[1]) / "runs" / "1" / "record").read_bytes() == result.record()
PY
ls "$state/runs/1"
~~~

Expect `completed True`. The [runtime](runtime/README.md) finished and the responder received a positive verdict.
Each party keeps its own `.transcript`. The assertion compares the saved `record` with the public entries
from both transcripts. This example uses test keys and a simulated clock. It exercises no Lean verifier or GPU.

## Trace a remote verdict

1. [The list configuration](../benchmarks/runs/remote_list.toml) selects `verity/remote/v1` and sets the auditor's
   parameters. Bindings supply the devices and remaining parameters. [`build`](build.py) constructs the parties
   for the named spec. Even a dry run can trigger a Lean build if the host is missing.
2. [`product spec`](protocols/onsite/verifier/lean/CoreComposites.lean) hosts
   [`Core.Remote.V1.list`](protocols/remote/verifier/lean/CoreRemote.lean). It runs the inference-only policy,
   Pearl+ and SPOT on a single statement. [`LoopParty`](runtime/loop.py) carries out the compiled Lean
   [host's](runtime/lean/Runtime/Host.lean) moves, starting a host process for each role.
3. On the verifier's machine, [`list_verdict`](../tools/verity/cli/verity_cli/run.py) reads the verifier's outcome
   and the entry results in its transcript. Inspect `record/verdicts.jsonl` under the run's state directory
   for the overall `verdict`, per-entry `components` and `reason`.
4. [`Properties.Remote.Joined.RemoteHolds`](../security/Properties/Remote/Joined.lean) ties all three entries
   to the same registration record. The policy record's `previous` digest must equal the window digest Pearl+ names.
   The [proof](../security/Proofs/Properties/Remote/Joined.lean) assumes `Properties.Remote.CallerCheckSound`.
   The [lock](../security/Properties/lean-audit.json) lists this claim as `unstated`. The deployed
   `Verity.remote_soundness_of_subprotocols` concerns the older composition used by
   [the served configuration](../benchmarks/runs/remote.toml).

## Evaluate a circuit

With NumPy installed, multiply a vector of 64 ones by eight rows of ones using the A100 BF16 semantics.
The eight outputs encode 64.0. The digest identifies the Program and the query locates its output coordinates.

~~~python
from verity.circuits import Program, query_ast
from verity.circuits.codec import program_digest
from verity.circuits.defs import bind
from verity.circuits.evaluation import evaluate
from verity.circuits.ops.gemm import GEMM_AMPERE, Gemm

gemm = bind(Gemm, K=64, N=8, **GEMM_AMPERE)
assert evaluate(gemm, [0x3F80] * 64, [0x3F80] * (8 * 64)) == (0x4280,) * 8
program = Program(gemm)
print(program_digest(program))
assert len(query_ast.evaluate(program, "//GemmCoordinate")) == 8
~~~

## Where to look

| Question | Start here |
| --- | --- |
| How is a computation described? | [Circuits](circuits/README.md) and the [descriptor format](circuits/PROTOCOL.md) |
| How are values committed? | [frame-v3](commitments/frame_v3/PROTOCOL.md) and [hm96](commitments/hm96/PROTOCOL.md) |
| Who chooses the rounds? | Each [spec](protocols/Spec.lean) defines its order. The [runtime](runtime/lean/Runtime/Build.lean) builds each party's algorithm. |
| What does an auditor check? | [Registration](protocols/registration/README.md), [hardware](hardware/lean/README.md), [remote](protocols/remote/README.md) and [onsite](protocols/onsite/README.md) |
| Where are the proofs and policy? | [Flock](protocols/proof/flock/verifier/README.md), [SPOT](protocols/proof/spot/verifier/README.md) and [inference-only](protocols/policy/training_detection/inference_only/README.md) |
| How is work accounted for? | [PoUW](protocols/accounting/compute/pouw/README.md), [PoUS](protocols/accounting/memory/pous/README.md), [PoUB](protocols/accounting/memory/poub/README.md) and [network](protocols/accounting/network/README.md) |

Import from the owning module. See the [import rules](../AGENTS.md) and [package boundaries](../tests/import_order.toml).
