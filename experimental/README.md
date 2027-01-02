# Experimental Verity

Start with [one period](verity/protocols/Verity.lean). The prover sends one message that identifies the declaration. It may disclose the circuit or commit to it privately. The verifier checks the policy, the proof and each resource claim against the same declaration, then combines their decisions into one bit. The [security goals](security/README.md#security-goals) fix what that bit guarantees about the actual computation and what the auditor may learn.

| Directory | What to read |
|---|---|
| [verity/](verity/README.md) | [Programs](verity/README.md#writing-a-program), [projection](verity/Projection.lean) and [execution](verity/runtime/Endpoint.lean) |
| [constructions/](constructions/README.md) | [Read a block and multiply two matrices](constructions/examples/ReadAndMultiply.lean), then [run the same protocols under recursion](constructions/examples/Recursion.lean) |
| [security/](security/README.md) | The [definitions](security/Definitions/README.md), statements about the implementation and general proofs |
| [evidence/](evidence/README.md) | Executable examples, proofs about concrete inputs and integration checks |

To follow one run, start with the [four-party period](evidence/Examples/Rounds/Period.lean) and its [recorded inputs](evidence/Examples/Rounds/Run.lean). The [agreement proof](evidence/Examples/Agreement.lean) traces the verifier's decision back to the messages each check used. The [accounting proof](evidence/Examples/Accounting.lean) locates the replies in the unrolled prover circuit under a matching replay. These examples use transparent openings and supplied measurements.

For [proof of useful space](security/README.md#5-pous) and [proof of useful bandwidth](security/README.md#6-poub), compare the assumptions there with the [timed challenges](verity/protocols/accounting/memory/PoUS.lean) and [bandwidth protocol](verity/protocols/accounting/memory/PoUB.lean).

**Extending training calibration?** Run `python calibration/learning/run.py task` from the repository root with Python 3.12 and Lean 4.34.0. It minimizes total input to communicating copies of one program over 512 datasets. [Vary all four limits](../calibration/learning/README.md#vary-all-four-limits) to compare local and total costs. Run `python calibration/learning/run.py local` with Python alone for an individual trace. [Training calibration](../calibration/learning/README.md) explains the outputs, how to extend each measurement and the separate matrix study.

**Reviewing the argument?** The [period theorem](security/README.md#composition) bounds acceptance outside an enforced set. [Transfer theorems](security/README.md#properties-and-transfer-theorems) use properties of the declaration to bound the actual computation. The security proofs then bound how often the prover can pass and also solve a private task on the same run. The [enwik8 study](security/Proofs/Training/Conjecture.md#which-efficient-learners-does-this-exclude) has its own assumptions about learners.

## Architecture

[Bit programs](verity/README.md#bit-programs) specialize the [hierarchical program](verity/Program.lean). Start with [NAND, branches and scans](security/Proofs/Examples/Scan.lean) for small programs. The [program executor](verity/circuits/Program.lean) records the gates that actually run. [Unrolling](verity/circuits/README.md#executing-and-unrolling-a-program) recovers the same circuit from the decisions at reached tests. A branch-free program needs no advice.

1. [Security goals](security/Definitions/Goals.lean) and [computation](verity/circuits/Description.lean). What must hold for every feasible prover? Which program inputs, messages and prior decisions can affect the circuit?
2. [Circuit composition](verity/circuits/Composition.lean). Which checks can we express as one circuit with known outputs? A commitment circuit can expose commitments to the inputs and outputs of a sampled block.
3. [Protocol composition](verity/protocols/Verity.lean) and [the relations each protocol contributes](security/Definitions/README.md). Composition rewrites references to earlier messages. Each round keeps its own private input request.

**How it runs.** The [runtime](verity/runtime/Runtime.lean) interprets the same graph end to end or at one party at a time. [The four-party example](evidence/Examples/Rounds/Run.lean) exercises both paths. The [security experiment](security/Properties/Execution.lean) interprets the graph with arbitrary prover replies and records the actual deliveries.

**What the verifier result means.** For each [period graph](verity/protocols/Verity.lean) built by Verity, [Lean proves](security/Proofs/Protocols/Composition.lean) that a positive decision requires policy, the proof and every accounting check to approve the same declaration in that run. For a [normalized argument](security/Proofs/Protocols/Normalize.lean), removing unused messages gives an accepting transcript for the original argument. The [period theorem](security/Proofs/Period.lean) combines the [component error bounds](security/README.md#composition) once each is justified in the combined run.

For two-stage SPOT, [start with the conditional bound](security/README.md#what-follows-from-acceptance). [The Lean theorem](security/Proofs/Protocols/SPOTSoundness.lean) takes an abstract base argument and counts the challenge bits the verifier actually sends. [The worked example](security/Proofs/Examples/SPOT.lean) follows one weighted design from the compute check to a tight bound of three acceptances in four runs. It states exactly what the runtime must supply to use this bound in a period.

## The argument

Write $\langle P(z),V(r)\rangle=1$ when the verifier accepts. Only the verdict is returned. The [actual computation](security/README.md#computational-model) $C$ records the executed path of the prover, including work for Verity, with its input values. Evaluating $C$ gives the trace $\tau$. The prover declares a circuit $\hat C$. As the protocols run, they fix values at selected gates of $\hat C$. All the checks refer to one actual computation and the [same declaration message](security/README.md#composition). A claim about private values must specify how the message binds them. [Composition](security/Definitions/Composition.lean) combines their error bounds when every feasible computation satisfying the claims for an allowed message lies in the fixed enforced set $\mathcal E$. Excluding prohibited computations from $\mathcal H\cap\mathcal E$ gives the same bound for prohibited work.

For any resource claim, ask three questions.

* **Materialization** — Which values appeared, where and by when?
* **Causality** — Which inputs were available at that point?
* **Complexity** — How many extra bits and gates suffice to reconstruct those values jointly?

A forced matmul or read defines declared outputs. The [index by grouping and complexity measure](security/README.md#complexity-of-the-declared-function) links to the [Lean examples](security/Proofs/Examples/Transfer/Declared.lean). Compute and bandwidth accounting choose which positions to combine, including how to treat shared prerequisites and repeated reads.

[Sampling](security/Definitions/Protocols/SPOT.lean) bounds the chance of missing errors for any mask meeting a stated condition. [Transfer](security/Proofs/WORK.md) connects the surviving declared values to the actual computation and derives consequences for it. Physical bounds also need a [hardware model](security/Proofs/HARDWARE.md).

Start with the [complexity of the declared function](constructions/README.md#comparing-circuit-costs) $f$. A reference implementation determines relative complexity $\beta$. A gate budget determines the declared fraction $\alpha$. The [joint analysis](security/Proofs/Transfer/README.md) introduces a target function $g$ and studies shareability $\gamma$ and the cost multiplier $\rho$ for a circuit computing both.

[Stacked reads](security/README.md#stacked-reads) give an exact tradeoff between saved bits and gates for one-bit XOR encodings. A single circuit produces every receipt. The tradeoff changes with what is known when the bits are saved.

The [two-period example](security/Proofs/HARDWARE.md#when-can-a-transfer-replace-computation) shows why timing matters. A sender who knows both salts can supply both answers. A sender who commits before either salt arrives leaves the receiver two XORs to compute.

## Where to look

| Question | Entry point |
|---|---|
| What do we claim, and under what assumptions? | [Definitions](security/Definitions/README.md) |
| Which statements mention the code that runs? | [Properties](security/Properties) |
| Which implications has Lean checked? | [Composition proof](security/Proofs/Composition.lean) · [Protocol proofs](security/Proofs/Protocols) |
| What do the parties actually compute? | [Core](verity/README.md) · [Circuit language](verity/circuits/README.md) |
| How do we test the models? | [Training](security/README.md#what-counts-as-training) · [Inference](../benchmarks/serving/README.md) · [CPU checks](evidence/README.md) |

[The period theorem](security/Proofs/Period.lean) uses one target for all declarations. It bounds positive verdicts outside the target by counting missing replays and component errors on the declaration the verifier checked. The [security guide](security/README.md#composition) states the assumptions. The [worked example](security/Proofs/ENFORCEMENT.md) still needs the local checks and physical observations justified for a deployed system. The reference examples disclose private values. Production soundness, privacy and the empirical training conjecture remain open.

## Reproduce

Run `verity check --quick` from the repository root before pushing and on the proposed merge. This checks the sources and review records of both Lean packages and runs the duplicate, name and vocabulary checks. The full experimental check and construction builds run it automatically. For an occasional review of similar proof families use `python3 experimental/constructions/duplicates.py --review`. Similarity alone does not fail the check.

Use Bash and Lean 4.34.0 from `experimental/`. Each command treats warnings as errors and audits theorem dependencies.

| Command | Scope |
|---|---|
| `bash check.sh --core` | Core in isolation, including kernel replay |
| `bash check.sh --rounds` | Core plus compiled direct and recursive four-party periods |
| `bash check.sh --definitions` | Mathematical definitions and models |
| `bash check.sh --review` | Core and its security statements and lemmas. Needs only `verity/`, `security/` and `check.sh`. |
| `bash check.sh --security` | All general security proofs, including accounting and learning, with the same three paths |
| `bash check.sh --accounting` | Resource accounting including space and bandwidth, with reference examples |
| `bash check.sh --proofs` | All active proofs including the concrete examples |
| `bash check.sh` | Full active audit, fixed memory checks and compiled Core periods via `leanc` |
| `bash check.sh --legacy` | Archived [Exchange](evidence/legacy/README.md) proofs and reference periods |

Lake builds the same sources. From `experimental/`, `lake build +verity +security` checks Core and the standalone security proofs. Use `lake build +security.Proofs.Examples.Transfer.Declared` for the read and matrix complexity proofs alone. Build an individual construction with `lake build PearlPlus`, for example. The [experimental audit](lean-audit.json) imports those libraries together.

Flock and the evidence library also use deployed verifiers. Run `lake build +constructions.Flock +constructions.Flock.Prover.Sized +evidence` from `security/Proofs/`, which [audits these imports](../security/Proofs/lean-audit.json). The executable in `evidence/Examples/Rounds/Main.lean` runs via `bash check.sh --rounds`.

Run `bash constructions/check.sh Flock` to build and audit the earlier verifier and remaining prover modules. For the current endpoints, `bash evidence/flock/lincheck.sh --channel` checks interrupted transfers. Use `--plain` or `--masked` for the corresponding session.

Run `bash constructions/check.sh` separately to build and audit the construction libraries. The [recursion example](constructions/examples/Recursion.lean) checks how the verifier handles malformed messages and replies of different lengths.

Two checks use the surrounding repository. From `experimental/`, with the [plain Flock fixture](evidence/README.md) and the verifier built, run

```sh
bash evidence/flock/argument.sh
bash evidence/flock/normalize.sh
(cd ../security/Proofs && lake build pearl-prove && .lake/build/bin/pearl-prove 256 1 graph record wrong)
```

The first two replay Flock and check refusals, including SPOT under transparent recursion. The last generates a Pearl+ ticket and openings, checks the graph verdict and tries incorrect products. These are separate runs.

The optional `TRAINING_PAGE=1 bash check.sh` checks the [finite prediction calculator](security/Proofs/Training/Training.html) using Node.js and Python 3.10+. The [enwik8 calculator](evidence/enwik8.html) is a separate parameter explorer.
