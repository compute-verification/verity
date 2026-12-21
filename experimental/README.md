# Experimental Verity

**Start with the two layers under review.** Run `bash check.sh --review` with Bash and Lean 4.34.0. The check works with the entire `evidence/` directory removed.

1. [Security goals](security/Definitions/Goals.lean) and [computation](security/Definitions/Computation.lean). What must hold for every feasible prover? Which program inputs, messages and prior decisions can affect the circuit?
2. [Protocol composition](verity/README.md) and [the relations each protocol contributes](security/Definitions/README.md). The [runtime](verity/Exchange/Runtime.lean) executes one schedule. [Security at a period boundary](security/Properties/Period.lean) pairs the verifier’s decision with the circuit reconstructed up to that same point.

The [concrete constructions and workloads](evidence/README.md) exercise these interfaces. They are optional for this review.

## The argument

A prover program receives inputs and messages. Unrolling it on those inputs gives the actual circuit $C$ and trace $\tau$. The verifier checks a declaration $(\hat C,\hat\tau)$. Each protocol constrains the same computation and explanation. [Composition](security/Definitions/Composition.lean) combines their error bounds once the feasible computations satisfying every claim exclude the prohibited set.

For any resource claim, ask three questions.

* **Materialization** — Which values appeared, where and by when?
* **Causality** — Which inputs were available at that point?
* **Complexity** — How many extra bits and gates suffice to reconstruct those values jointly?

The [two-period example](security/Proofs/HARDWARE.md#when-can-a-transfer-replace-computation) shows why timing matters. A sender who knows both salts can supply both answers. A sender who commits before either salt arrives leaves the receiver two XORs to compute.

## Where to look

| Question | Entry point |
|---|---|
| What do we claim, and under what assumptions? | [Definitions](security/Definitions/README.md) |
| Which statements mention the code that runs? | [Properties](security/Properties) |
| Which implications has Lean checked? | [Composition proof](security/Proofs/Composition.lean) · [Protocol proofs](security/Proofs/Protocols) |
| What do the parties actually compute? | [Protocol](verity/README.md) · [Circuit language](verity/Circuit/README.md) |
| How do we test the models? | [Training](security/README.md#what-counts-as-training) · [Inference](../benchmarks/serving/README.md) · [CPU checks](evidence/README.md) |

[The period theorem](security/Proofs/Period.lean) bounds positive verdicts on prohibited computation by adding the component errors and the number of positive verdicts without a matching replay. The [security guide](security/README.md#one-period) lists the assumptions. The [worked example](security/Proofs/ENFORCEMENT.md) still needs the local checks and physical observations justified for a deployed system. The reference examples disclose private values. Production soundness, privacy and the empirical training conjecture remain open.

## Reproduce

Use `bash check.sh --definitions` for the statements alone. Each check treats warnings as errors and audits theorem dependencies.

Run `bash check.sh` with `leanc` for the larger accounting proofs, workload examples and compiled periods. The [integration checks](evidence/README.md) also use the surrounding repository.

The optional `TRAINING_PAGE=1 bash check.sh` also compares the calculator and training examples with Lean using Node.js and Python 3.10+.
