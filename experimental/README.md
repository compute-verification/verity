# Experimental Verity

Work inside `experimental/` on `research/experimental`. This directory has its own [implementation](verity/README.md), [security argument](security/README.md) and Lean toolchain. Paths below are relative to this directory. The repository also contains separate top-level `verity/` and `security/` trees.

For [proof of useful space (PoUS)](security/README.md#5-pous) and [proof of useful bandwidth (PoUB)](security/README.md#6-poub), start with the security argument. Compare it with the [timed challenges](verity/protocols/accounting/memory/PoUS.lean) and [bandwidth protocol](verity/protocols/accounting/memory/PoUB.lean). Run `bash check.sh --accounting` here with Lean 4.34.0. Keep `evidence/` in the checkout. The accounting proofs import the reference examples.

**Reviewing the overall claim?** [Study.sound](security/Proofs/Training/Enwik8.lean) gives a **conditional** end-to-end bound for [one training target](security/README.md#which-efficient-learners-does-this-exclude). Check the training conjecture, numerical inequality, feasibility, component errors and `transfer` premise. It takes the component claims as arguments. Deriving transfer from the actual protocols, including memory accounting, remains open.

## Architecture

1. [Security goals](security/Definitions/Goals.lean) and [computation](security/Definitions/Computation.lean). What must hold for every feasible prover? Which program inputs, messages and prior decisions can affect the circuit?
2. [Circuit composition](verity/circuits/Composition.lean). Which checks can we express as one circuit with known outputs? In [two-stage SPOT](evidence/Examples/SPOT.lean), the outputs are commitments to the inputs and outputs of a sampled block.
3. [Protocol composition](verity/protocols/Verity.lean) and [the relations each protocol contributes](security/Definitions/README.md). The [runtime](verity/runtime/Runtime.lean) executes one schedule. [Security at a period boundary](security/Properties/Period.lean) pairs the verifier’s decision with the circuit reconstructed up to that same point.

The [concrete constructions and workloads](evidence/README.md) exercise these interfaces. The definitions and architecture checks run independently of them.

## The argument

A prover program receives inputs and messages. Unrolling it on those inputs gives the actual circuit $C_P$ and trace $\tau$. The prover declares a circuit $\hat C$. As the protocols run, they fix values at selected gates of $\hat C$. Each protocol constrains the same computation and explanation. [Composition](security/Definitions/Composition.lean) combines their error bounds once the feasible computations satisfying every claim exclude the prohibited set.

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
| What do the parties actually compute? | [Core](verity/README.md) · [Circuit language](verity/circuits/README.md) |
| How do we test the models? | [Training](security/README.md#what-counts-as-training) · [Inference](../benchmarks/serving/README.md) · [CPU checks](evidence/README.md) |

[The period theorem](security/Proofs/Period.lean) bounds positive verdicts on prohibited computation by adding the component errors and the number of positive verdicts without a matching replay. The [security guide](security/README.md#one-period) lists the assumptions. The [worked example](security/Proofs/ENFORCEMENT.md) still needs the local checks and physical observations justified for a deployed system. The reference examples disclose private values. Production soundness, privacy and the empirical training conjecture remain open.

## Reproduce

Use Bash and Lean 4.34.0 from `experimental/`. Each command treats warnings as errors and audits theorem dependencies.

| Command | Scope |
|---|---|
| `bash check.sh --definitions` | Mathematical definitions and models |
| `bash check.sh --review` | Architecture and core lemmas. Works without `evidence/`. Skips the main memory derivations and training exclusion proof. |
| `bash check.sh --accounting` | Resource accounting including space and bandwidth, with reference examples |
| `bash check.sh --proofs` | Full proof audit including accounting, training exclusion and counterexamples |
| `bash check.sh` | Also compiles and runs reference periods using `leanc` |

[Integration checks](evidence/README.md) use the surrounding repository. The optional `TRAINING_PAGE=1 bash check.sh` checks the [finite prediction calculator](security/Proofs/Training/Training.html) using Node.js and Python 3.10+. The [enwik8 calculator](evidence/enwik8.html) is a separate parameter explorer.
