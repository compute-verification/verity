# The reference protocol

[Security argument](README.md) · [Matrix period](#one-matrix-multiplication-through-a-complete-period) · [Composition](#how-parties-compose) · [Flock](#flock-and-the-workload)

## One matrix multiplication through a complete period

Start at [Matrix.system](Constructions/Run.lean), then [the executable example](Examples/Integrated.lean). It uses a 2 × 2 matrix product. B is registered in this example. The arithmetic works for either operand without registration. The policy counts two row groups, each with four computed outputs and two unregistered input bytes. The sample may cross those groups.

1. Setup fixes eight bytes for the memory attester. The verifier keeps the four encoded B entries. It sends an eight-bit work salt.
2. The prover publishes one table of sixteen transparent commitments. Eight name operand entries. Each tile contributes its formed product and its peeled output. [Pearl.peel](Constructions/Pearl.lean) proves the cancellation identity for arbitrary byte operands and factors modulo 256.
3. Two fresh bits select a starting tile. SPOT requests that tile and its cyclic successor. Twelve ordered reads can include the same address twice. [Rows.check](Constructions/Rows.lean) checks the commitment at every read and equality at repeated addresses. [Matrix.selected](Constructions/Batch.lean) proves the two local checks imply the actual gate equations in the [circuit description](Constructions/Matrix.lean) under one assignment fixed before sampling. In the same file, `Matrix.product` takes a tile outside M to the usual inner product on its four input bytes.
4. [One child relation](Constructions/Argument.lean) runs directly on the Flock round scheduler or through the recursion transformation. Both paths disclose the witness. Either can be replaced by a construction establishing the same relation at the derived request.
5. In parallel with the proof, the memory attester checks two reads, then a seeded receipt and an opening of one four-byte group. A second attester observes sixteen declaration frames on one directed link over 32 ticks. [Matrix.measured](Constructions/Measured.lean) combines the sampled equations, registration, [memory checks](Constructions/Memory.lean) and [released frame grid](Constructions/Link.lean) for arbitrary prover messages, assuming authentic reports.

[Matrix.two_of_four](Constructions/Experiment.lean) counts every sample after each history, including failures. For arbitrary sending functions fixed before sampling and four equally weighted continuations, the probability of ⟨P,V⟩ = 1 with at least one incorrect tile in the declaration is at most 1/2. Later observations and proof challenges may vary with the sample. This is one sample of a pair. The separate two-stage example below chooses a group, receives interior commitments and selects a member.

For example, tiles 0 and 1 ask for addresses `[0,1,4,5,8,12]` and `[0,1,6,7,9,13]`. Both read the same A entries at 0 and 1. Changing the salt from 0 to 173 changes the four formed products from `[33,43,59,77]` to `[81,99,88,108]`. The declared peeled values stay `[17,23,39,53]`. Tile 2 can be incorrect without affecting this particular pair.

The [two fixed memory checks](HARDWARE.md#what-the-executable-reference-measures) together require only five distinct bytes through the final opening. The [fresh challenge analysis](HARDWARE.md#storage-and-memory-bandwidth) distinguishes stored data from a remote answer computed on demand.

The [compiled checks](evidence/accounting.log) cover two salts, four starting positions and both values of the proof coin on each proof path. Each change to one formed or peeled value went undetected on exactly two starts, with network observations matched to that declaration. Keeping stale frames instead failed even when the changed tile was outside the sample. A change to byte 1 failed the storage check, a change to byte 5 failed the bandwidth check, and a change to byte 2 outside both samples passed. The prover kept its computation inputs fixed while varying the resident bytes in those three runs. These checks show exactly why a sampled memory response alone cannot identify every byte the arithmetic used.

**Where the argument stops.** The reference encoding reveals every byte. A hiding commitment needs a binding argument for the set M of incorrect tiles before sampling. The reference proofs exercise the Flock schedule and recursion with a transparent witness. The optional Flock checks below concern a different Boolean example. This build gives no production Flock proof for the byte arithmetic. The salt selects small factors directly, with unit scales. FP8, GPU cost, provision of registered storage, and physical link and clock assumptions remain outside the example. The network report constrains declaration traffic. The [hardware argument](HARDWARE.md#network) explains when it also fixes all incoming bits at a receiver. [Accounting.pair_sound](Constructions/Errors.lean) spells out what a bound on prohibited work would additionally require and charges timing or binding, child proof and physical failures separately.

## What was fixed before a challenge?

Consider the two-stage SPOT example. The verifier sends a work salt. The prover announces commitments for all four products. The verifier samples a group. The prover supplies commitments inside that group. The verifier samples a member, and the prover supplies the proof. For example, the second commitment can depend on the group.

Use one test across the constructions. Let H describe the information available to the prover just before a challenge is released. For any two runs u and v,

```text
FixedBy(H, X)   iff   H(u) = H(v)  implies  X(u) = X(v).
```

Equivalently X is a function of H on reachable histories. This is ordinary non-anticipation. [The definition and proofs](Causality.lean) apply to mathematical quantities as well as messages. There is no requirement to compute X efficiently, record H or send H to the verifier.

**Choose H in the security experiment.** Include the prover's private state, coins used so far, prior periods, side information and messages already delivered through any concurrent interaction. Hold those fixed and vary the fresh challenge. Measure release at the earliest channel the prover can observe. A simultaneous send requires the same protection. A verifier can implement this by receiving the entire required commitment before releasing the challenge. Abort or missing input must be handled by the experiment, never silently dropped from a probability calculation.

**Apply the test at the right point.** The ordinary protocol functions retain their scoped message histories. For arbitrary developer code use all information the prover can actually learn. To apply a theorem about the abstract schedule to a deployment, justify that the relevant messages satisfy this dependency with the specified information. A verifier looking at a completed transcript cannot establish the release order by inspection.

| Construction | Quantity determined at the indicated point |
|---|---|
| SPOT, before group selection | Earlier history including the work salt determines the declaration. For the four-product bound, the declaration and history must determine the set M of incorrect products. |
| SPOT, before member selection | The selected group can now affect the interior commitments. The member cannot. |
| Flock | Each prover reply before a fresh public challenge can depend on earlier challenges. A child proof can use the SPOT sample. |
| PoUB | The seed may affect the receipt. Fix the receipt before the attester reveals the opening index. |
| Growing circuit | With fixed wiring, delivered input values determine computed values on the earlier gates. |

**Keep three proof obligations explicit.** First show that the earlier message is fixed. Then justify what it binds, such as M. Finally establish the distribution of the challenge conditional on the history. The schedule supports the first step. A computational binding argument may incur error and must justify the relevant property for this protocol. A separate measurement assumption is needed for elapsed-time limits.

The finite sampling theorem lists the same fresh coin choices after each history. If every fixed nonempty M is missed on at most k of the n choices and a positive verdict requires missing M, then at most k out of n continuations per history can have both a positive verdict and a nonempty M. Conditional sampling rules can still vary with the history. This statement assumes the local proof implication holds. A concrete construction must account for failures of that implication.

[Checked applications](Examples/Before.lean) include a generic sampling bound applied to the composed four-product verifier. With direct disclosure and equal weight for every sample at each history, the event ⟨P,V⟩ = 1 and M nonempty has probability at most 3/4. This permits arbitrary sending functions fixed for that history. The two negative examples show why the hypotheses matter. A late choice of the incorrect block always avoids the selected block. A simultaneous sender given a copy of the challenge as an observation can always match it. No claim of network isolation, deployed randomness quality, full Flock soundness or physical timing follows from these examples.

[The prefix theorem](Growth.lean) gives equal earlier values for equal earlier inputs under circuit growth. Enforcing the input delivery schedule and justifying fresh randomness are separate assumptions. [The two-period example](Examples/SharedWork.lean) carries one bit x, computes x XOR salt₁, then receives salt₂ and computes x XOR salt₂. [The verifier experiment](evidence/unroll.txt) plays all 128 trials. [The theorem](Examples/Parity.lean) bounds the number with both ⟨P,V⟩ = 1 and a successful first-output prediction of salt₁ XOR salt₂ by 64. This is a toy prediction task.

## What SPOT asks a proof to establish

[SPOT](SPOT.lean) derives the request from the declaration, the commitments and the challenges. For the selected blocks S, the proof must establish

```text
∃ τ, ∀ b ∈ S, the boundary of b in τ opens the expected commitments
              and the declared operations of b are correct under τ.
```

The quantifier order matters. Imagine two products with the same left input x. Both right inputs are one, and the two reported outputs are zero and one. Each product alone admits an x. No single x explains both. Lean checks this [counterexample](Examples/WiringChecks.lean) and proves [how binding the shared inputs suffices](Examples/Wiring.lean) when combining separate proofs. [Opening.trace_iff](Opening.lean) gives the exact agreement condition, including repeated uses within one block.

The trace is a mathematical witness. It adds no message. Only sampled equations are required. The claim depends on the selected blocks, while sampling probabilities and proof encoding may depend on their order and multiplicity. A proof of this claim for one sample does **not** establish that a trace was fixed before the challenge. [RoPE.fixed](Examples/Rotation.lean) gives the additional step for a trace whose port values are already bound. The security argument must justify that binding and the timing.

**Read the code in three steps.** [SPOT.sampled](SPOT.lean) gives the proposition. [RoPE.claim](Examples/Rotation.lean) fixes its meaning using the declared gates. [Rotation.toSPOT and Connect.establishes_sample](reference/flock/Selected.lean) show what a Flock construction must prove to supply it. The first two files build without Flock. The [compiled C comparison](evidence/runtime.txt) found byte-for-byte identical output for all eight protocol, opening, recursion and framing modules checked against the prior scaffold.

## What the verifier checks

Period t covers the whole circuit through t. Each period contributes its original messages. In the example, SPOT samples one of four new products per period. Checking an old record again gives no new sample. The verifier exempts gate zero, the registered input, from the policy’s input budget.

```python
def verify(initial_root, links, records, partition, limits):
    # Links in chronological order, one fewer than the number of periods.
    circuit = join(links)
    if not policy(circuit, {0}, partition, limits):
        return False
    root = initial_root
    for i in range(len(links) + 1):
        if not period.verify(root, records[i]):
            return False
        if i < len(links):
            root = records[i].output_commitment(links[i])
    return True
```

[Link](Examples/Link.lean) composes ordinary protocols. [History](Examples/History.lean) proves the same verdict as this chronological formula, including on incorrect messages of the scheduled shape. Lean stores the newest link first. Every scheduled transcript visible to the verifier gives exactly one chronological list of period records.

### What carries over

The verifier may reuse one earlier decision at any cut. `verify_append` proves equivalence to checking the full history. Keep the same registration, prior records, wiring, construction and limits.

* **Same partition of earlier operations.** Block names may change and new blocks may appear. [Policy](Policy.lean) proves that only the grouping matters. Recheck each block that gains operations, including its earlier operations. Finding those operations can still require reading the whole circuit.
* **Different partition of earlier operations.** Check the policy again. The old evidence can still be reused separately under `evidence_append`.

Which old commitments matter depends on the next period. If it will use output 2, retain that output commitment. If it may use any output, keep access to all candidates. [The example](evidence/periods.sh) exhibits 16 first periods that all give one. With identical later messages, the four possible choices distinguish all 16 histories. The verdict alone loses that information. This compares four possible extensions. The link for each one is public when the verifier checks it.

[Laws](Laws.lean) characterizes the general case. On the same later messages, two prefixes are interchangeable for **every** verifier continuation iff their decisions agree and, on success, their verifier results agree. A particular continuation may need less. A fresh verifier needs the records or a proof binding the reused facts to them. The scaffold implements the first option.

## How parties compose

[Protocol](Protocol.lean) consists of an order, pure functions for sending and returning local results, and a verifier decision. A construction selects the functions and fixes the order and message widths. At a send the party sees its own input, the earlier messages delivered to it and a local observation. The verifier and prover see public challenges. `play` produces the messages. `run` applies the verifier decision to its projection of that play. Each parallel branch starts with separate inputs. A parent explicitly passes the result of a finished branch to the next one.

For a concrete [composed period](evidence/joint/Audit.lean), read the following as an expression made of pure functions. “Then” connects local results. “Alongside” gives the children separate histories.

    publish declaration
      then sample group, publish selected digest, sample member
      then (prove selected statement alongside (forward seed then check storage then check bandwidth))

    Alongside that branch, check two product openings and the link report.

The parent derives the memory seed from the second challenge and declaration root. The verifier sends it to the memory attester. The proof gets only the selected statement. This construction explicitly shares randomness. Its sampling law would need a separate argument wherever a theorem assumes fresh independent memory coins. The independent branches in [Period](Period.lean) serve the matrix example and its own theorem.

The [CPU driver](evidence/Drive.lean) invokes a sender at each send and requests randomness at each challenge. Both Joint and the vLLM example compare its messages and verdict with pure evaluation on fixed inputs. The comparison can see all test messages. Each verifier receives only its own projection.

A sender returns a fixed-width `Message n`. Build the payload once and return `Thunk.pure` of its bit lookup function. The receiver reads `Bits n`. The thunk shares the function, so any expensive preparation belongs outside the bit lookup itself.

The schedule determines the type of the messages each party sees. For example, the [plain Flock verifier](PlainFlock.lean) checks its original statement against a pair of proof replies. The pair fixes the order and widths. [Decoding](Frames.lean) still checks the stream identifiers, lengths and padding. A parent connects child protocols with `andThen` or combines independent branches with `parallel`.

For example, the [bandwidth check](Devices.lean) has five sends. The following Python sketch names the sender and recipient. Each expression runs at its sender.

```python
seed    = send(attester, prover,   seed_from(request))
root    = send(prover,   attester, commit(store, seed))
index   = send(attester, prover,   choose_position(request, seed, root))
opening = send(prover,   attester, reveal(store, seed, index))
report  = send(attester, verifier, check(request, clocks, seed, root, index, opening))
```

[Period](Period.lean) obtains a declaration. Its three branches run the sampled audit, the sequential storage and bandwidth checks, and the network report. The network verifier compares the declaration with frames from the link attester. The schedule fixes the frame widths and order. [Traffic](Traffic.lean) counts each period and slot once, even when payloads repeat.

The workload starts with a commitment. The memory attester starts with registered contents. The two can be independent. When the workload should use one registered value, setup supplies its commitment as the initial root. [Attested](Examples/Attested.lean) proves the following for the transparent encoding, any number of periods and arbitrary prover messages. Assume the two attesters follow their functions and the child proof establishes its stated relation. If ⟨P,V⟩ = 1, there is **one common trace for this run** whose first gate has that registered value, whose early bits reproduce each announcement and whose sampled products satisfy their gate equations. The same run satisfies the global policy, the observed frames match the announcements and the measured responses pass the [device checks](Examples/Measurements.lean).

This result allows multiple assignments to unseen gates. The verifier still needs authentic delivery, accurate observations and separate evidence connecting physical work to the declaration.

## What each construction owns

[CircuitDescription](Circuit.lean) describes gates over an operation family. In the Boolean examples, a trace τ assigns one bit per gate. Wires reference earlier gates. A query chooses a subcircuit. External input uses follow gate and port order, with repeats preserved. [Repeat](Repeat.lean) describes independent operations with `map` and a sequence that can read earlier results with `scan`. The operation and its ports may depend on the public index. [Wiring](Examples/Wiring.lean) checks both shapes. Its [examples](Examples/WiringChecks.lean) include the last operation in a trillion-step description. A query on a large selected group can still be quadratic. The reference policy enumerates gates.

[Growth](Growth.lean) connects new inputs to existing gates. A shared value has one identity even if its producer computed it incorrectly. [Policy](Policy.lean) counts computed gates and distinct incoming sources per block, with a designated set of registered inputs exempt. The policy partition, SPOT groups and [PoUW nominations](PoUW.lean) are independent. The construction chooses eligible product paths. The [salted example](Examples/Salted.lean) proves that four valid nominations cover the four raw products once each.

[Growing](Examples/Growing.lean) joins two 19-gate circuits at one shared value. With limits of 13 operations and five inputs per block, two blocks are impossible. Ten fresh inputs take all ten slots. Avoiding every cross-block wire then forces fourteen operations into one block. Three blocks suffice. Two suffice if the second can import the earlier result as a sixth input.

[SPOT](SPOT.lean) can sample one level or choose a group, receive commitments and sample a member. The construction supplies the circuit addresses and the meaning of each commitment. The prover projects its own data. [Parties.proved](Parties.lean) uses a child proof at exactly the derived request. A failed derivation forces zero.

```text
establishes(verify, Q, request, transcript) means
    ∀ s, request = some s and verify(s, transcript) = 1  ⇒  Q(s)
```

A predicate Q can express the sample claim directly. For a Boolean witness test R, use `hasWitness R`, meaning ∃ v, R(s, v) = 1. [Direct disclosure](Opening.lean), an [interactive proof](Examples/Interactive.lean) and a [recursive example](Examples/Nested.lean) each establish this form. For a randomized proof, failures of the implication require separate accounting. The implication gives no extraction procedure.

[Recursion](Recursion.lean) replaces eligible prover replies with commitments and keeps public challenges at their original steps. The outer proof must establish the existence of compatible replies and openings that yield a positive inner verdict. The [reference prover](RecursiveProof.lean) recomputes earlier replies from its input, coins and received challenges. A developer can retain them instead. Directed verifier messages and live attester exchanges stay outside this transformation.

## Sampling and inherited errors

One period of the [salted example](Examples/Product.lean) shares x and the work salt across four right operands y. Its Boolean equations are

```python
noisy = x ^ salt
raw = noisy & y
mask = salt & y
result = raw ^ mask
```

The initial commitment fixes x. The prover sends thirteen commitments after the salt and before sampling. They cover four right operands, the noisy operand, four raw products and four results. Two mask commitments follow group selection. [Sampling](Examples/Sampling.lean) defines M using only the early bits. Opening the selected product forces its late mask and excludes that product from M. [Prefix](Examples/Prefix.lean) proves the four gate equations at their actual positions in the growing circuit.

[Trials](Examples/Trials.lean) varies one of four equally weighted sample choices per period while holding the parties' pure functions fixed. Each new salt may depend on the past. Later proof coins and device observations may vary with the current sample. Where every declaration fixes its early bits and the child establishes the local implication, the fraction of paths where some prefix passes its evidence checks with at least d periods containing a local error is at most (3/4)ᵈ. Adding a policy check can only decrease the count. This counts paths in the original experiment. It gives no conditional probability after seeing the verdict.

[The three-period comparison](evidence/periods.txt) enumerates all 64 paths. With one, two or three periods containing a local error, respectively 48, 36 or 27 paths give one. The first incorrect value propagates all the way through in each experiment. Propagation alone earns no further sampling factor.

[Influence](Examples/Influence.lean) traces each changed output to a missed multiplication on its own path. Every later multiplication on that path passes the discrepancy through. A zero operand can erase it. Excluding a single shared source can remove all four final outputs from the credit calculation. Excluding an unused source removes none.

There is a stronger statement about time. For the transparent commitments and any sound child in this example, `Chain.visible_outputs` bounds the fraction of paths for which **at some period**, all evidence through that period passes and at least one reported result differs from the product of the initial bit and the announced right operands on its path. The bound is 3/4 over all periods and all results together, for any fixed finite horizon. The [count](Examples/Audits.lean) includes every possible stopping point. The check can fail later. In the three-error case above, 48 paths already passed with an incorrect first result. Of those, 21 failed before the end.

These are bounds on declarations. If the prover chooses a different operand and consistently computes on it, the comparison uses the newly announced operand. Connecting it to the physical computation needs further evidence. And the sampling law matters. [Fanout](Examples/Fanout.lean) gives an adaptive two-period case with a sharper count of 11/16, reached with all three example proofs.

## What still needs a security argument

[Goals](security/Goals.lean) fixes 𝒞₊ and 𝒞₋ before interaction. A set may constrain both functionality and resource use. Soundness bounds the joint event of ⟨P,V⟩ = 1 and an actual computation in 𝒞₋ for every in-scope prover. One feasible prover family has to satisfy both usefulness and privacy. Usefulness requires both a positive decision and a computation in 𝒞₊, up to the permitted error. For each auditor, one simulator must work across all valid requests using only the authorized disclosure.

[Disclosure](Examples/Disclosure.lean) proves usefulness for two requests and both salts at a fixed sample. It also shows that for a fixed salt, the first network bit reveals an operand. Verdict-only disclosure cannot simulate it. Full security remains open.

### Accounting for shared work

For any finite list of runs, [Protection](Examples/Protection.lean) and [Bound](Accounting/Compute/Bound.lean) give a conditional task bound. Count each outcome in the original list.

```text
# { ⟨P,V⟩ = 1 and task succeeds }
  ≤ # { ⟨P,V⟩ = 1 and some period lacks support }
    + # { all samples miss M and no preselected exclusion covers M }
    + Σ_F η(F)
```

* Support needs the early commitments to fix the supplied bits and the proof to establish its relation. The model quantifies over all openings. Applying computational binding requires a separate argument.
* Each F excludes a fixed set of blocks identified by period and position. A candidate value loses credit if it depends on an excluded block. [Coverage](Examples/Coverage.lean) bounds the second term under the sampling law when the chosen exclusions cover every history with fewer than d affected periods.
* For each F the work argument must identify fixed computed sources on the relevant runs. Each credited pair must differ on some such run. [Reconstruction](Accounting/Compute/Replay.lean) gives a [comparison circuit](Accounting/Compute/Conditional.lean) with the original inputs, zero and those values supplied. Each distinct source saved removes one gate from its budget. η(F) must bound task success for each such circuit over the whole experiment. [Changing](Examples/Changing.lean) shows why picking the source separately for each input can overstate the guarantee.

Two XOR gates can supply [eight raw product positions](Examples/SharedWork.lean). The [parity example](Examples/Parity.lean) proves a bound of 64 joint successes across eight inputs and sixteen sample pairs apiece. All 128 verifier decisions give one, and the task succeeds exactly 64 times. This accounts for the two-gate trace alone. It excludes serving, commitments and proof generation. A training lower bound would need a separate work and task argument.

[Device accounting](Examples/DeviceBounds.lean) takes a maximum over storage snapshots and sums reads across ordered, disjoint observation windows. Overlapping time allowances can count the same read twice. Physical costs, attribution of work and distinct network releases remain assumptions.

## Flock and the workload

The [RoPE example](Examples/RoPE.lean) describes 32 heads in one 6,144-gate circuit. Here a gate carries a BF16 word. Each head has 128 input words, read twice, and 64 outputs. The circuit groups heads by port. The proof fixture groups ports by head. Lean proves the input and output addresses for every head and proves the projected rows refuse another head's gates. [RoPE.claim_iff](Examples/Rotation.lean) proves that the single trace claim is equivalent to separate opening and evaluation witnesses here. The heads have disjoint addresses. They can be packed two per table group without changing the target.

### From a real Flock table to that claim

[Connect.pinned and Connect.verified](evidence/flock/Connect.lean) tie the two proof frames to the statement selected from the committed population. The verifier builds the table from that statement. [Rows.sampled](evidence/flock/Rows.lean) transfers the openings to the sampled blocks under the row mapping and assignment hypotheses.

| Obligation | Meaning |
|---|---|
| Statement translation | The 16 selected positions name the original public commitments. The fixed blocks and wiring agree. The Boolean net implements the specified operation. |
| Proof soundness | Outside the soundness error, the verified table has one assignment satisfying the relevant equations and opening the public digests with the same bits. |
| Sampling | To bound the chance of overlooking incorrect blocks, justify which values were fixed when each challenge arrived and the challenge distribution. |

The [CPU run](README.md#generate-a-fresh-proof-locally) checks a fresh plain proof using a sample chosen in Lean before the Flock session starts. The [recorded comparison](README.md#spot-with-the-plain-flock-verifier) uses a fixed challenge. Both check the 48 selected positions. Neither establishes that the Boolean circuit implements the intended arithmetic for every input.

### Other comparisons

The earlier [CPU comparison](reference/Plain.lean) uses the same SPOT sample to derive the real Flock statement at the verifier and project three rows per head at the prover. Lean checks two separate facts.

* `Probe.order_fixed` proves that the original Flock order follows the same sequence for every message history once the parameters, statement and source of randomness are fixed. This covers both fresh challenges and the device version. The contents of a reply can still depend on previous messages.
* `Probe.static` proves that inserting a SPOT sample into a fixed setup preserves the recorded positions and the order built for the comparison. A different sample count can require a different setup. The last two messages have maximum lengths.

| Input | What ran | What remains open |
|---|---|---|
| Recorded program and [fresh plain leaves](evidence/selection.txt) | The independent parser agreed on the gate and private word offset at all 10,240 uses, including repeated reads. Four selections checked 108 openings. Samples [1,28] and [0,1] both gave 846 messages. Substituting only the sample coins failed against the fixed target. | The proof bodies are placeholders. The 16 recorded positions selected 48 newly staged openings. |
| Recorded device setup | HM96 public files required their own profile. All 848 message positions matched. One nonce precedes 190 directed replies. The order calls for a root and key followed by 189 openings for individual requests. Recursion declines this order. | Static schedule comparison. Device replies were not generated. |
| [Recorded proof suffix](evidence/replay.txt) | Both padded frames matched byte for byte. The replay yielded two 559,778-byte proof payloads. The original verifier returned one with the expected program identity. | Only the two final sends exercised the recursive transformation. The test digest provides no hiding guarantee. |
| [HM96 v2](evidence/hm96.txt) in two periods | For each of 16 sample pairs, outputs 0, 1 and 3 carried the same bit. Only link 3 gave one. Fresh openings and stale observations failed. Replacing the unpinned root and opening together worked. | A concrete interoperability check. No claim of computational binding follows. |

## Optional comparisons

The optional [interactive diagram](Blocks.html) includes an independent Lean check of all six selections. Its display uses the gate lists in that check. The following optional comparison logs come from the prior scaffold. The [Flock theorem log](evidence/public.txt) covers the optional proof through `Connect.committed`. The [CPU replay](evidence/flock.txt) includes these checks and the symbolic comparison. An [earlier run](evidence/replay-first.txt) reached the end of the verifier checks, then a concurrent edit interrupted the shell script. The [separate symbolic check](evidence/symbolic.txt) records that last step. To check the optional proof and replay, use a built checkout with the [pinned inputs](reference/flock/reference.txt), Lean libraries, link response files and Python staging dependencies. Use executable temporary storage.

```bash
export REF=/absolute/path/to/built/verity
bash reference/flock/check.sh     # add --lean-only to skip the CPU replay
```

To reproduce [the comparison of generated C](evidence/runtime.txt), use the standalone source directories from this package and Verity-Core-descent.zip. In each directory run

```bash
out=$(mktemp -d)
for m in Protocol Parties Words Opening SPOT Recursion PlainFlock Frames; do
  LEAN_PATH="$out" lean -j1 -DwarningAsError=true -o "$out/$m.olean" -c "$out/$m.c" "$m.lean"
  sha256sum "$out/$m.c"
done
```

The [regrouping trial](evidence/regroup.txt) reassociates the protocol steps in SPOT and Period. In a disposable second copy, run `patch -p1 < evidence/regroup.txt` then `bash check.sh`. Both builds produced identical theorem audit output. Hashes for the original source files apply before patching.

The following comparisons and their logs are retained from the earlier standalone scaffold. They need other inputs. The three archive comparisons use Python 3 and check the archive digest before reading it.

| Run with Bash | Required input and scope |
|---|---|
| [evidence/prefix.sh](evidence/prefix.sh) | Pass the path to Verity-Core-prefix.zip. Compare traffic, local equations and store changes. [Recover the earlier bounds and reuse rules](evidence/prefix.txt). |
| [evidence/compare.sh](evidence/compare.sh) | Pass Verity-Core-boundary.zip. Compare SPOT, device protocols and the network projection. The [three compilation errors](evidence/compare.txt) are deliberate checks of access to messages. |
| [evidence/nominations.sh](evidence/nominations.sh) | Pass Verity-Core-simple.zip. [Compare the work check](evidence/nominations.txt) for all nomination lists on this example. |
| [reference/check.sh](reference/check.sh), [reference/replay.sh](reference/replay.sh), [reference/commit.sh](reference/commit.sh) | Set `REF` to the absolute path of a built Verity checkout with the Flock binaries, plain-tree fixture, matching Lean libraries and Python dependencies. Run each separately. |

The optional Flock comparisons used a local checkout at `deb9699bba99c6c99dd9986227089e8e3c20f118`. The nine [listed source files](evidence/reference.txt) matched that revision. The seven plain-tree fixture files are separate data. From the extracted directory you can check these inputs with

```bash
(cd "$REF" && sha256sum --quiet -c -) < evidence/reference.txt
```

See [local memory observations](evidence/cost.txt). The comparison does not establish the revision of every local file or built dependency. Current main, GPU behavior, node CI and the repository security build remain unverified.
