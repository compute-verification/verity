# Verity Core

**Resource accounting proves properties of the computation the prover actually ran.** We ask three questions about that computation.

1. **Materialization.** Which values had to appear, where and by when?
2. **Causality.** Which inputs could those values and transfers depend on?
3. **Complexity.** Given those constraints, how much computation and communication were necessary?

In the [two-period example](security/Proofs/HARDWARE.md#when-can-a-transfer-replace-computation), a chip must produce two salted results. A sender who knows both salts can supply both results directly. If the transfers were fixed before the salts arrived, even unlimited traffic leaves the chip two XORs to compute.

[Security](security/README.md) · [Program and inputs](security/Proofs/PROGRAM.md) · [Hardware](security/Proofs/HARDWARE.md) · [PoUW](security/Proofs/WORK.md) · [One complete period](security/Proofs/ENFORCEMENT.md) · [Reference protocol](PROTOCOL.md) · [vLLM replay](#vllm-replay-on-cpu) · [Joint CPU run](#one-computation-over-two-periods) · [Checks](#reproduce)

## How a protocol runs

A construction is a pure function. Given its dependencies and public parameters,
it returns a [schedule and pure functions](Semantics/Protocol.lean). A list suffices for a
sequence. The schedule also records which branches are independent, who receives
each message and where fresh challenges enter. The same interpreter runs in
memory or through [one party’s transport](Exchange/Runtime.lean).

The standalone build uses [one circuit description](CIRCUIT.md) and has no
dependency on the repository verifier packages. The optional Flock runs still
use Flock’s own program and partition files inside its verifier. The joint run
pins those files to a fixed workload. It does not compile arbitrary Core
descriptions into Flock statements. The production CLI still uses its existing runtime.

## The argument

Fix the experiment and the sets of feasible, permitted and prohibited computations before interaction. In run ω, unroll the prover program P on the inputs it actually receives to get C and evaluate its gate values τ. When needed, place each gate on a device at a tick. Let X denote these facts about the actual computation. The growing declared circuit Ĉ has claimed trace τ̂. The common evidence e includes both and the choices relevant to the checks. The verifier never has to reconstruct C.

1. **Establish the relations.** A claim Rᵢ(X,e) may concern X alone, Ĉ alone or their correspondence. All claims use the same X and the same e. A conditional claim such as “if these declared blocks are correct, these actual gates carry their values” is useful only where the premise holds.
2. **Intersect before forgetting the evidence.** The enforced set is 𝓔 = { X ∣ ∃ e, ∀ i, Rᵢ(X,e) }. A different Ĉ for each claim would change the set. In the [matrix construction](security/Proofs/Accounting/Enforced.lean), one request derived from the verifier's transcript witnesses every field of `Requirements`.
3. **Apply the chosen prohibition.** Prove 𝓗 ∩ 𝓔 ∩ 𝒞₋ = ∅ or bound the remaining overlap. [Composition](security/Definitions/Composition.lean) expresses this step for any prohibited set. Training supplies one possible 𝒞₋. No accounting theorem needs a definition of learning.

For the finite experiment, [Security.joint, sound and compose](security/Definitions/Composition.lean) give

```text
# { ⟨P,V⟩ = 1 and X ∈ 𝒞₋ }
  ≤ ∑ᵢ # { ⟨P,V⟩ = 1 and Rᵢ(X,e) fails }
     + # { ⟨P,V⟩ = 1 and all Rᵢ(X,e) hold and X ∈ 𝒞₋ }.
```

Each term counts a subset of the original trials. Divide by the same number of trials to get probabilities. There is no independence assumption. A claim across inputs must specify the whole family and what is fixed there. A per-run witness cannot supply uniform wiring across that family.

## What each check buys

| Check | What follows under its stated assumptions | Where to look |
|---|---|---|
| Registration and policy | Exempt inputs match fixed entries of θ. Advice can vary which entries they reference. Grouping limits apply to Ĉ. | [Declared blocks](security/Proofs/Accounting/Declared.lean) |
| SPOT and the child proof | The sampled blocks satisfy their equations on one assignment. A separate sampling argument bounds missed incorrect blocks M. | [SPOT](Semantics/SPOT.lean) and [the period](security/Proofs/Accounting/Enforced.lean) |
| PoUW | Given identified actual inputs, recover the required tuple. Fixed computed sources across inputs and distinguishable functions justify counting distinct gates. | [Value relations](security/Definitions/Protocols/PoUW.lean) and [joint cost](security/Proofs/Accounting/Compute/Block.lean) |
| PoUS and PoUB | The actual readout determines the requested bytes. Turning success into storage or bandwidth bounds depends on the challenges, cache and deadlines. | [Fixed replies](security/Proofs/Accounting/Fixed.lean) and [fresh probes](security/Proofs/Accounting/Memory.lean) |
| Network | The named port carries the observed traffic. With complete coverage of ingress, it determines what entered the selected devices. | [Port and receiver](security/Proofs/Accounting/Network.lean) |

**What counts as work?** In the transparent reference, [the measured frames](security/Proofs/Accounting/Enforced.lean) locate every one of the 128 declared value bits at an actual source gate. [All 128 can be primary inputs](security/Proofs/Examples/Realized.lean). In a different example, [eight product positions across two periods](security/Proofs/Examples/SharedWork.lean) cost exactly two Boolean operations together. The first example separates presence from production. The second explains why we count the joint computation once.

The reference protocols run on a CPU and disclose private values. The production Pearl+ correspondence, concrete device assumptions and calibrated learning bounds remain open.

## Reading the Lean

Start with [the security argument](security/README.md). [Matrix.products_sound](security/Proofs/Examples/Security.lean) applies it to four products. The probability of missing an incorrect tile is at most one half under the stated sampler. Relating the declaration to the actual computation and ruling out the chosen prohibited set are separate premises.

* [Program.Realizes](security/Definitions/Computation.lean) and [Matrix.program_enforces](security/Proofs/Accounting/Program.lean) connect a program's messages to its own unrolled trace. [Accounting.by_tick](security/Proofs/Accounting/Local.lean) handles changing circuits given a common rule and all extra inputs.
* [Blocks](security/Definitions/Models/Hardware.lean) select gates by device and tick. A [pebbling](security/Definitions/Models/Hardware.lean) says which values are retained or moved, how often and when. [One shared bit](security/Proofs/Examples/Blocks.lean) can be external to a chip and internal to a server.
* [Matrix.receiver_limit and joint_bound](security/Proofs/Accounting/Receiver.lean) bound the same actual block in two settings. Each bounds the number of possible assignments to the block’s gates and identifies five bytes recoverable from them. The second requires an additional correspondence for credited operations. [Learning.joint and rule_out](security/Proofs/Training/Joint.lean) consume those two facts.
* [Training](security/Proofs/Training/TRAINING.md) defines a prohibited class. See the [finite task](security/Proofs/Training/PREDICTION.md), [empirical hypothesis](security/Proofs/Training/FRONTIER.md), [calculator](security/Proofs/Training/Training.html) and [circuit example](CIRCUIT.md).

## Reproduce

Use Lean 4.34.0 with `leanc` and Bash on Linux. The standalone model needs no Verity checkout. Set `TMPDIR` to storage that permits running compiled binaries. From `experimental/` run

```bash
bash check.sh --security
bash check.sh --accounting
bash check.sh --proofs
bash check.sh
```

With Node.js and Python 3.10+ available, `TRAINING_PAGE=1 bash check.sh` also tests the calculator, regenerates the circuit example and compares its gate values and joint weight costs with an independent implementation.

The security build includes only the security layer and its Core dependencies. The accounting build checks the specialized proofs with the matrix example and without the workload models or Training. The full run adds those modules, verifies theorem dependencies, checks fixed memory and two periods and runs the compiled matrix protocols. See [optional interoperability checks](PROTOCOL.md#optional-comparisons) for Flock. Every build treats warnings as errors and permits only `propext`, `Quot.sound` and `Classical.choice` in theorem dependencies.

### vLLM replay on CPU

From `experimental/`, with Lean 4.34.0 and the repository's Python test
environment including CPU PyTorch, run

```sh
bash evidence/vllm/run.sh
```

The [example](evidence/vllm/epoch.py) uses the [integration's simulated
engine](../tests/adapters/vllm/test_e2e.py) with the real recorder, compiler
and replay. Python exports the toy workload's rotation, cache write and
attention subcircuits in the [Core format](CIRCUIT.md). [Lean](evidence/vllm/Run.lean)
decodes the tree with [CircuitCodec](CircuitCodec.lean) and derives requests
from the root paths. Python maps those requests to
epoch blocks and returns the replayed values.

Lean derives the requests again before checking the replies. For each
48-word input it checks every wire. The query and key must come from
different halves of the same rotation. The second attention call must
read both cache writes in order, even if the values happen to coincide.

The test prepares both blocks up front and exercises all four challenge
pairs. SPOT selects one block, the prover commits to both calls in it,
and SPOT selects one call to open. Changing the blind or committing to
an incorrect sum must fail. Changing an unrequested opening must leave
the verdict unchanged. This runs with HM96 and transparent commitments.

This example supports only the toy model's direct root calls. It checks
the selected opening by re-executing a 16-bit sum. It does not authenticate
the declaration against a running engine, verify real attention or use
Flock. The Flock example below checks a different workload.

### SPOT with the plain Flock verifier

[The replay](evidence/flock/Run.lean) runs one SPOT level using the recorded
plain-tree session. SPOT derives the statement from the public files,
commitment and challenge before reading the session. [Connect.pinned and
Connect.verified](evidence/flock/Connect.lean) tie a positive verdict to that
sample, the decoded proof frames and a successful repository verifier call.

The fixture supplies the earlier Flock interaction. Only the final two proof
frames run through the child protocol. The challenge is a fixed test vector.
This checks the interface. The soundness argument still needs to extract one
assignment opening the original commitments and satisfying the selected blocks.

Run separately from the standalone build with Lean 4.34.0. The first argument
is a checkout with the [Flock verifier dependencies](Constructions/Flock/Plain.lean)
and the reference sampler for comparison already built.
The second is the fetched `tests/verity/protocols/proof/flock/prover/fixtures/plain-tree`
directory, which defaults to that location under the first argument.

```sh
bash evidence/flock/replay.sh "$VERITY_CHECKOUT" "$PLAIN_TREE"
```

**What is committed.** In this one-level construction SPOT checks the
SHA-512 digest of the public file before using the challenge. Each block has
three salted HM96 commitments in that file. Flock packs selected blocks into
its table. [Rows.sampled](evidence/flock/Rows.lean) transfers openings from the
table back to the original block and port, conditional on the checked row
mapping and the block equations on one assignment. Flock's internal commitments
to its proof remain private to the construction.

The replay checks the 48 selected positions without reading private data.
To also check the row commitment function, pass a fresh 32-block CPU stage as
the third argument. Generate it with the reference prover environment using
`python tests/verity/protocols/proof/flock/prover/plain_hidden.py --out "$STAGE"`.
Keep the stage private. Only the optional comparison reads its openings.
This is a second population and supplies no witness for the recorded proof.

### Generate a fresh proof locally

Use the same private stage and built verifier checkout, plus a CPU build of
`flock-circuit` from Flock commit `b684b1258e4b1f202bec24afd660ace851b09e5e`
with Verity's Flock patches and live crate. Build the patched workspace with
`cargo build --release -p flock-live --features sha512,glue --bin flock-circuit`.

```sh
bash evidence/flock/replay.sh "$VERITY_CHECKOUT" --fresh "$FLOCK_CIRCUIT" "$STAGE"
```

Lean saves the public commitment and its fresh challenge, then gives the Rust
verifier the selected 16 blocks. The Rust prover reads the private openings
and proves over loopback. Lean derives the sample again from its saved inputs
and checks the resulting session and both proof frames. The Rust verifier
generates Flock's internal challenges locally. This tests a plain proof on one
machine without an independent challenger or a zero-knowledge guarantee.

### Accounting protocols on CPU

The [concrete constructions](Constructions/Accounting) reuse the standalone
protocols. The repository verifier packages are dependencies of this optional
build only. The examples run independently with deterministic inputs.

| Construction | Public information and interaction | Limit of this check |
|---|---|---|
| [Pearl+](Constructions/Accounting/Compute.lean) | Given the salt and three HM96 roots, the prover opens both operand rows and the arithmetic transcript. Lean derives the noise and checks the tile. | One 1 × 1024 by 1024 × 1 product with singleton trees. No salt ceremony, sampling, served output or work credit. |
| [PoUS and PoUB](Constructions/Accounting/Memory.lean) | Lean decodes eight P2 blocks against the original commitment. One storage challenge and both bandwidth positions use that same authentication root. The prover commits its pass receipts before the attester requests a position. | Opening checks only. No clock measurements, capacity or throughput claims. |
| [Network](Constructions/Accounting/Network.lean) | The verifier derives the expected certificate message from the declared slots. The attester reports the observed message over an authenticated channel. | One egress window. Authentic delivery is assumed. No signature or clock synchronization check. |

Two details matter for composition. Delaying a frame can preserve the frame
root while changing the occupancy counts in the certificate message. Comparing
only roots would miss the delay. And a reference to a registered value only
earns a policy exemption once the parent has checked the value against setup.
The [matrix example](Examples/Matrix/Run.lean) illustrates that second step.
The joint run below checks both connections on one declaration.

Run from `experimental/` with Lean 4.34.0, Python and the reference checkout's
PoUS Python dependencies. Build the reference modules imported by the three
constructions and [memory example](evidence/accounting/Run.lean) first.
The script compiles Core in a temporary directory and generates its own store.

```sh
bash evidence/accounting/run.sh "$VERITY_CHECKOUT"
```

### One computation over two periods

[Projection](Examples/Projection.lean) connects 32 RoPE heads to two 1,024-term
dot products. Each product consumes 16 consecutive output rows. Both read
the same registered right operand, the first 16 coefficient rows. Lean composes
the two products with the rotation circuit, derives the opening order
from their input wires and checks source identity before opening values.
Both examples use [CircuitDescription.query](Circuit.lean) to resolve
paths and preserve repeated uses. The joint example groups the resulting wires into rows
and limits each block to 64 operations and 1,024 distinct charged sources.

Run from `experimental/` with the fresh plain stage and CPU prover above,
the accounting dependencies, and the built Lean objects for `Evaluate.Act`.
The stage must match the [pinned layout](evidence/joint/layout.sha512).
Use a private test stage. This example discloses values and uses test blinds.

```sh
bash evidence/joint/run.sh "$VERITY_CHECKOUT" "$FLOCK_CIRCUIT" "$STAGE"
```

1. [Open the shared rows](evidence/joint/Products.lean) against their HM96
   commitments. Widen each BF16 word to FP32 and bind the registered vector
   to the same P2 store used by both memory checks.
2. Bind the prior digest, fresh work salt, registration, public file and
   ordered Pearl+ roots before sampling. [SPOT](evidence/joint/Audit.lean)
   selects 24 heads, fixes a digest of their published rows and selects 16
   from those 24. The second sample uses original head addresses. This
   exercises nested sampling on one table. It adds no hidden interior rows.
3. The [plain Flock verifier](Constructions/Flock/Plain.lean) checks the
   fresh session and both proof frames. The CPU prover and local Rust
   verifier handle the internal interaction. Lean checks the recording.
4. Check both Pearl+ tiles against the ordered operands, one storage probe,
   one bandwidth position and the outgoing declaration digest on a simulated
   link. The second period reuses the registration and extends the first
   digest. [One composed protocol](PROTOCOL.md#how-parties-compose)
   determines the verdict. The memory attester receives a derived seed by
   an explicit message. The test selects the bandwidth position by period
   parity. It makes no claim of independent sampling or measured bandwidth.
5. **Trivial proof system — testing only.** [Re-execution](evidence/joint/Trivial.lean)
   reads the same commitment table and sample, opens the selected values
   and recomputes the rotations. It runs after the verdict and cannot
   substitute for Flock.

The [driver](evidence/joint/Run.lean) also checks refusals for a tighter policy,
altered openings, a different registered operand, swapped valid products,
changed history, changed intermediate digest and delayed traffic. The example
does not establish privacy, hardware timing, authenticated delivery or
recursive verification.
