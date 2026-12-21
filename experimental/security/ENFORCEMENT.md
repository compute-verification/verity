# What does a successful period rule out?

The verifier checks a declaration. The theorem concerns a receiver in the actual circuit. **Keep the properties enforced by Verity separate from the task used to define 𝒞₋.** Here is one case where the distinction matters. All the numbers below refer to the standalone 2 × 2 byte matrix protocol.

## One run

Fix the actual circuit C, its placement, a receiver and a 32-tick period. Evaluate C to obtain the trace τ. Use one schedule of copies for storage and communication.

[Matrix.enforces](Accounting/Enforced.lean) proves the following for arbitrary prover messages. If ⟨P,V⟩ = 1, a single request derived by the verifier witnesses all of these properties.

* The declared matrix has four nominated tiles. Each policy block has at most four computed byte outputs and two external unregistered input bytes.
* The four B entries and their padding match registration. The two sampled tiles have correct formed products and results on the same assignment. Both use the salt in that request.
* The actual block supplies the five distinct checked memory bytes. One of the six reads repeats a byte.
* Exactly 256 bits entered the selected devices. Their ordering, timing and values match the sixteen frames of this same declaration. This includes the unchecked outputs and the blinding bytes.

[Requirements.memory and Requirements.materialized](Accounting/Enforced.lean) read out both memory obligations and the 128 declared bits from the same evidence. The ordered source addresses come from the delivery schedule. Keeping that schedule fixed across runs yields [functional correspondence](WORK.md). Those bits can be primary inputs, as [the explicit port](Examples/Realized.lean) demonstrates.

The existential version [Matrix.constrained](Accounting/Receiver.lean) forgets the transcript. An example of a pointwise exclusion is a receiver with more than 256 incoming bits in this window. A new task can use these facts without changing the verifier.

**Conditions.** The proof supplied to SPOT must establish the requested relation. Both transparent children do so. Reports must be authentic, the clock and observed port must match the actual circuit, and every route into these devices must cross that directed port. The memory replies must come from a fixed readout of this block. This is an ingress theorem. A report about traffic leaving a server cannot justify it for that server.

## What can change across runs?

[Matrix.word_bound and stream_bound](Accounting/Payload.lean) give a lossless description of every possible verified delivery history.

| Part | Bits retained |
|---|---:|
| The eight operand bytes, including the four registered bytes that can vary between trials | 64 |
| The four output bytes for the two unchecked tiles | 32 |
| Work salt and start of the sampled pair | 10 |
| Twelve unpinned blinding bytes | 96 |
| **Total** | **202** |

The two checked equations determine the four omitted bytes. This charges both sample bits even when chosen adaptively. It uses no assertion about a missed tile, no independence of the checks and no fixed matching between declared and physical operations. The bound counts distinguishable histories. The link still delivers all 256 bits.

[Matrix.receiver_limit](Accounting/Receiver.lean) gives three descriptions of the same vector of computed gate values. Take the shortest. For a fixed circuit with G one-bit operations in the block, s bits initially resident and h bits for other inputs and layout, the number of possible vectors is at most 2^B where

    B = min(G, 106 + U, s + 202 + h).

U counts actual operations whose value can vary between runs having identical sixteen incoming value bytes. The definition compares all runs, including refusals. [Accounting.residual_bound](Accounting/Residual.lean) proves the second term by recording those U bits explicitly, one per gate. There is no assumption that U is small. Without a separate bound on U the network term can still suffice. Only a legal copy schedule with all address, timing and local input variation fixed or charged justifies the last term.

## A prohibited class fixed independently

Use the [binary prediction task](Training/TRAINING.md) with 184-bit answers. The store has eight independent uniform bytes and is independent of the two uniform training label strings. For this example the receiver has 256 identity operations, no prior state, no bypass and no other input. Its sender may spend unlimited computation. Vary the encoding and decoder.

Define [prohibitedAtPort](Examples/Realized.lean) by the physical limits and the ability to achieve **over 75% prediction accuracy on at least half the trials**. Nothing in this definition asks what the verifier did.

* **Control.** [without_tiles](Examples/Separation.lean) reserves the four registered frames and byte 1 for the memory readout. The same link has 184 positions left, enough to transmit the exact answer. [perfect and possible](Examples/Realized.lean) prove perfect prediction and membership in the prohibited class. This is a construction satisfying the reduced constraints, with no claim about issuing a valid proof.
* **With the equations.** [with_tiles](Examples/Separation.lean) allows any sender encoding and any fixed decoder, including one given the whole store. The receiver has at most 202 bits of distinguishable state. It must also reproduce five independent store bytes. One predictor beating 75% identifies the 184-bit answer. Counting jointly gives a fraction at most 2^(202 − 40 − 184) = **2⁻²²** for ⟨P,V⟩ = 1 and successful learning. This is a bound over the original trial population, before conditioning on the verdict.
* **Exclusion.** If at most a quarter of trials refuse, the learning fraction is at most 1/4 + 2⁻²², strictly below half. [impossible](Examples/Realized.lean) then rules out membership in 𝒞₋. Separately, [realizable](Examples/Realized.lean) constructs a receiver satisfying all the enforced properties for every store, salt and sample. The executable checks exercise both honest proof implementations on a smaller test grid.

The general application theorem [Learning.from_verdict](Training/Separation.lean) exposes the threshold, refusal budget, side information, bypass and task size. It derives the constraints from verifier messages and applies [Learning.excludes](Training/Separation.lean), which has no verifier argument. Without a bound on refusals, retain the joint bound. One successful run alone cannot exclude a circuit family defined by its success rate across datasets.

## Scope and next question

The worked separation uses the measured link. It does not establish a floor on GPU work by proving correct arithmetic. In particular the sender could already know every answer. The bound concerns what the receiver can obtain during this period. A deployed case needs evidence for the physical cut, its side information, the cryptographic proof, and the task's demand. These format-specific counts would change under hiding commitments or compression.

The next compute question is whether a proposed construction bounds U, or provides a different lossless description of actual gate values, when the developer can fuse, reuse or recompute work. [The earlier conditional argument](Training/Joint.lean) remains available when a fixed list of sources can be justified independently. A percentage of credited operations by itself does not imply such a bound.

Run `TRAINING_PAGE=1 bash check.sh` with Lean 4.34.0 and Node. The calculator tests cover the separate conditional model in TRAINING.md.
