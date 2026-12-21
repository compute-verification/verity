# Experimental Verity

**Start with the [security definitions](security/Definitions/README.md).** They state what we want a verifier verdict to guarantee about the computation the prover actually ran. The [argument](security/README.md) explains each protocol's contribution and identifies the assumptions.

This directory is the standalone refactor. [verity/](verity/README.md) contains the implementation, [security/](security/README.md) contains the mathematical argument, and [evidence/](evidence/README.md) contains runnable examples and integration checks.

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
| Which implications has Lean checked? | [Composition proof](security/Proofs/Composition.lean) · [Worked period](security/Proofs/ENFORCEMENT.md) |
| What do the parties actually compute? | [Circuit language](verity/Circuit/README.md) · [Protocol](verity/README.md) · [Executable period](evidence/Examples/Matrix/Period.lean) |
| How do we test the models? | [Training](security/README.md#what-counts-as-training) · [Inference](../benchmarks/serving/README.md) · [CPU checks](evidence/README.md) |

The reference protocols disclose private values. Production soundness and privacy, the physical assumptions and the empirical training conjecture remain open. The mathematical schedule in [Semantics](verity/Semantics) supports proofs about reference checks. A general correspondence with the [runtime](verity/Exchange/Runtime.lean) remains to be proved.

## Reproduce

From this directory with Bash and Lean 4.34.0, run `bash check.sh --definitions` to check just the statements. Use `bash check.sh --review` for the reference period and its core claims. Use `bash check.sh` with `leanc` for all standalone proofs and compiled examples. Each check treats warnings as errors and audits theorem dependencies.

The optional `TRAINING_PAGE=1 bash check.sh` also compares the calculator and training examples with Lean using Node.js and Python 3.10+.
