# Concrete constructions and CPU checks

[Core](../verity/README.md) and [security](../security/README.md) use the graph directly. The [numbered interpreter](Reference/Schedule.lean) is confined to evidence. The fixed matrix fixture uses positions to identify particular messages, and the pinned Flock comparison imports the earlier format. [Comparison lemmas](Proofs/Reference) check those fixtures separately. Start new proofs with [graph execution](../security/Properties/Execution.lean).

Run `bash check.sh --rounds` from `experimental/` to exercise [Verity Core](../verity/README.md). Start with the [input declarations and proof frames](Examples/Rounds/Matrix.lean) and [one period](Examples/Rounds/Period.lean). The graph runs directly and with [a separate task per party](Examples/Rounds/Parties.lean). The direct example also has a 37-round reference transcript for the agreement proof. The same [recorded input provider](Examples/Rounds/Run.lean) serves both direct and recursive SPOT. The [composition checks](Examples/Rounds/Composition.lean) cover interleaving, disclosure, aborts, missing inputs and distinct responses to repeated requests.

In [the Core matrix example](Examples/Rounds/Matrix.lean), SPOT and [compute accounting](../verity/protocols/accounting/compute/Compute.lean) read the same commitments to the operands and results. Each of four tiles contributes one candidate bit. SPOT selects a tile and one of its two multiply-adds. The product check selects a tile separately, after the salt and the commitment to the formed products. The [period checks](Examples/Rounds/Run.lean) include a changed dependency map and a pair of incorrect outputs that attains the [sampling bound](../security/README.md#compute-accounting-with-spot).

The [recursion checks](Proofs/Examples/Recursion.lean) cover both challenge distributions over eight SPOT sample pairs. The second challenge remains uniform after any reply based on the first sample. A copied bit has the correct frequency overall and fails the conditional test. The matrix verifier can return one only on input widths of 192, 2, 16, 1, 256 and 256 bits in order. That gives 723 bits before the verdict. It leaves the work bound and the cost of processing malformed inputs open.

The [agreement proof](Examples/Agreement.lean) follows a positive decision through the direct four-party period for arbitrary prover replies. Registration, sampled arithmetic, memory reads, the bandwidth receipt and the link report refer to one table of commitments. The verifier compares all operand commitments even when both memory samples succeed.

[What follows for the actual circuit?](Examples/Accounting.lean) If one program reproduces the replies, `accounting` locates their bits at outputs of its unrolled circuit. Given two successful continuations with the same earlier inputs and send schedule, `bothSteps` recovers a whole tile and `bothPositions` recovers the sketch table. Each theorem needs both choices of its own challenge. The [four-salt example](../security/Proofs/WORK.md#one-tile-across-four-salts) shows when output bits imply a gate count. Commitments here expose their values. Clock and link observations are supplied by the experiment. Run `bash check.sh --accounting` to check these proofs.

## One graph for a variable number of arguments

[The batch test](Examples/Rounds/Batch.lean) uses the second SPOT sample to choose one or two statements. One needs one step and the other needs two. The fixed schedule reserves two steps for each. Across 20 cases the test also places the argument beside a network attester. It checks that the attester receives no sampling decisions, the live graph makes the same requests as the isolated argument, and the normalized argument retains its fixed challenges. Run `bash check.sh --rounds` to compare direct execution, normalization and transparent recursion. It accepts a valid empty group and refuses an oversized selection. It also checks changed responses, a forged padding bit and two designs whose weights predict 6/8 and 2/8 positive outcomes. The transparent outer proof publishes each opening for testing. The composition rejects a verifier that reads a private opening directly or through a local expression. An abort stops the next challenge and leaves an independent report available.

The weighted test builds both checks with [`computeWithSpot`](../verity/protocols/accounting/compute/Compute.lean). The first table reverses the challenge bit. Changing only the second table changes how often the incorrect child is checked. The test compares live SPOT and a normalized period on every pair. The work check only compares the nomination list. This isolates sampling from the product check.

[Three small counterexamples](Proofs/Examples/Recursion.lean) explain the [conditions on padding](../security/README.md#families-of-inner-protocols). `padding_matters` shows why an unused challenge still needs randomness. `malformed_selector` gives a live abort and an explicit padded rejection. `independent_abort` gives a live acceptance and no padded verdict. Run `bash check.sh --proofs` to check them.

[The Flock test](flock/Normalize.lean) uses the same [`spot`](../verity/protocols/proof/SPOT.lean) as the batch test. It groups 32 instances in pairs. The first challenge omits one pair. A [subset sampler](Constructions/Subset.lean) reads a 352-byte second challenge and selects 16 of the 30 remaining instances without replacement. Each statement identifies one instance in one byte. SPOT packs all 16 bytes into one statement for the plain Flock verifier. The test runs the live graph, the normalized graph and [transparent recursion](Examples/Rounds/Disclosure.lean). The recursive graph also runs on separate prover and verifier tasks. The normalized graph returns the transcript for comparison with the recording. The recursive test uses the reply itself as the commitment and publishes every opening. It exercises the wiring and the Flock decision without providing privacy. It changes the stage-two commitment, sample and proof frame separately. A second challenge of 352 zero bytes selects a different valid subset. With 352 bytes of `0xff`, every candidate for the first of the 30 positions is rejected. The sampler runs out of bits, and the protocol refuses. This rules out perfect completeness for this particular fixed-width sampler under uniform random bits.

**What does the recording establish?** It checks the wiring of the protocol and the recorded verdicts. [The general theorem](../security/README.md#what-follows-from-acceptance) gives a sampling term of $13/261$ for four or more incorrect pairs if the omitted pair is uniform and every possible 16-element subset has equal weight. Applying it here still requires the byte distribution proof, agreement on the committed inputs and outputs, and a soundness bound for the packed Flock statement.

**How likely is exhaustion?** Assume independent uniform bits. There are 39 complete 72-bit words. At each attempt the population is between 15 and 30, so fewer than 30 of the $2^{72}$ words cause rejection. Even given the previous attempts, the rejection probability is below $2^{-67}$. Exhaustion requires at least 24 rejections. A union bound over fewer than $2^{39}$ choices of 24 positions gives a probability below $2^{-1569}$. This hand calculation concerns exhaustion only. The test checks the refusal itself.

```sh
bash evidence/flock/normalize.sh "$VERITY_CHECKOUT"
```

Run from `experimental/` with Lean 4.34.0. The argument points to a checkout with the built plain Flock verifier and the fetched `tests/verity/protocols/proof/flock/prover/fixtures/plain-tree` fixture. The [script](flock/normalize.sh) builds the session and verifier adapter from the current checkout, then replays the recorded messages through SPOT and recursion.

The public parameters fix the turns, challenge widths and proof frame bounds. Other replies have a 12 KiB limit and a one-bit delimiter followed by zeros. The recording supplies Flock replies and challenges. The two SPOT commitments are test digests of public rows. The test checks execution on this recording. A coverage claim for this sampler still requires a proof about the subset distribution and refusal probability.

On this recording the 191 intermediate prover replies total 118,112 bytes. With one common ceiling their encoded length is $191(12\cdot 1024\cdot 8 + 1)$ bits. Including the two existing 655,360-byte proof frames, the encoded Flock replies contain **2.56 times** as many bits as the originals. This ratio excludes challenges, SPOT messages and the outer proof. It measures the choice of padding in this example.

This checks one recorded batch. It leaves open whether all honest replies fit the ceiling, how tight a public bound each turn admits and how to prove that both stages use the same committed inputs and outputs.

## One schedule for different declarations

The [two-stage SPOT example](Examples/Rounds/Declaration.lean) reserves rounds for two repetitions. The prover declares four chains of copy gates and their outputs. Each chain starts at zero. The test target is at least three locally correct chains, with sampling error at most 7/8. The example reveals the values so the sampling calculation can be checked directly.

The reference function `inner d` selects a list with two or four challenges. The padded list always requests 2, 3, 2 and 3 bits. [`padded_iff`](Proofs/Examples/Declaration.lean) compares the actual round loop on both lists for every declaration, arbitrary intermediate replies (including missing ones) and all challenges of those widths. The padded verdict is one exactly when the selected member returns one and any inactive reply is present and equal to seven zero bits.

The executable also compiles the same source graph with `recurse` and a transparent outer proof. It compares the three versions on changed outputs for every challenge pair in each row below. The test covers routing and replay. The [separate privacy example](#private-declarations) uses an ideal checker.

**Uniform sampling.** Each repetition selects a chain uniformly, fixes its intermediate values, then selects one of its real gates uniformly. An incorrect chain of length $n$ has a change somewhere. At least $8/n$ of the 32 challenge pairs detect that change. Two incorrect chains are hardest to detect when they are the longest two.

| Chain lengths | Positive pairs out of 32 in the hardest case | Required checks | Positive outcomes out of 1,024 |
|---|---:|---|---:|
| 4, 4, 4, 4 | 28 | One repetition and a checked filler | 896 |
| 2, 2, 4, 8 | 29 | Two fresh repetitions | 841 |
| 2, 2, 8, 8 | 30 | Policy refuses the layout | 0 |

The first row counts $28\cdot32$. In the second row, reusing the first challenges would give $29\cdot32=928$ instead of $29^2$. In the third, even $30^2=900$ exceeds the limit of 896.

**What changes with the design?** Each chain has length 1, 2, 4 or 8. The [compiled example](Examples/Rounds/Declaration.lean) enumerates the 256 ordered layouts. Each design must work for all 11 ways of assigning at least two incorrect outputs. A weighted selection assigns four equally likely slots to the four chains with repetition. There are 35 such allocations up to slot order. A chain chosen twice still contributes at most one survivor.

| Sampling design | Layouts meeting the target |
|---|---:|
| One uniform selection | 113 |
| One weighted selection | 161 |
| Two fresh uniform selections | 189 |
| Uniform then weighted | 243 |
| Two fresh selections with a separate weight allocation for each | 251 |
| One uniform selection checking two adjacent children of the same chain | 256 |

**Why the same outputs matter.** For $(2,2,8,8)$, choose uniformly first, then use the four slots for chains 3, 3, 4, 4. If the two long chains are incorrect, at most $30\cdot28=840$ pairs of samples pass. One short and one long give $27\cdot30=810$. Two short give $24\cdot32=768$. Taking the worst case separately would give $30\cdot32=960$ by changing which outputs were incorrect between checks. The prover committed to those outputs once. [Lean proves](Proofs/Examples/Declaration.lean) the product bound for those same outputs even when the next intermediate reply depends on the previous sample.

**Where weighting stops helping.** In the four-slot search, the best pair of allocations leaves 899 positive outcomes out of 1,024 for each permutation of $(4,8,8,8)$ and 900 for $(8,8,8,8)$. All five exceed 896. The search considers a fixed allocation per repetition, chosen from the lengths before seeing the samples.

**Why adjacent children help.** Check the selected gate and its cyclic successor against the same intermediate values. A singleton is checked once. Any incorrect chain is detected on at least two second challenges. Two incorrect chains therefore rule out at least four of 32 pairs. This design does more comparisons per sample and uses one intermediate reply. It makes no claim about the cost of proving two children.

**Where timing matters.** For $(8,8,8,8)$ with the last two outputs incorrect, [`adjacent_requires_reuse`](Proofs/Examples/Declaration.lean) gives 28 positive pairs when both comparisons read one fixed reply. Allow two different replies, and a change at gate 0 in the first and gate 1 in the second makes both comparisons detect the same challenge. That leaves 30 positive pairs. Allow the reply after the challenge, and the prover can move the change beyond both selected gates, leaving all 32.

**What if the partition is private?** With two uniform selections, knowing there are twenty gates leaves both $(8,4,4,4)$ and $(8,8,2,2)$ possible. The former gives $29^2=841$, the latter $30^2=900$. The verifier needs evidence tying the bound to the partition and sampler actually used. Here the lengths are public. Padding can still reveal which replies are filler.

`bash check.sh --rounds` checks the weighted counts by enumeration and runs the uniform and adjacent protocols. The [proofs](Proofs/Examples/Declaration.lean) cover the child comparison for arbitrary intermediate replies, the adjacent guarantee for every layout and a conditional bound for the padded schedule. The [prefix lemma](Proofs/Reference/Matrix.lean) preserves earlier replies for the same response function. These checks concern the declaration. Privacy and resource claims about the actual computation remain separate.

## A verifier that chooses its challenges

In the [one-bit example](Proofs/Examples/Privacy.lean), the first inner reply reveals the entire secret. The source requests one challenge for zero and two for one. Normalization reserves both turns and pads the unused reply with zero. Independent XOR masks conceal the replies. The auditor sees the first commitment before deciding whether to answer, then receives its first answer and the next commitment together. It can send any string or refuse on either turn.

`private_prefix` proves exact simulation of the prefix, including the statement when complete. Refusing the first challenge skips the second turn. Either refusal skips the outer verifier. With both answers present the prover reports whether both lengths were one. `private_bit` applies [the general theorem](../security/README.md#privacy-through-recursion) to the composed graph for every adaptive auditor. One simulator works for both secrets, with efficiency a separate premise. XOR provides no binding and the prover reports its own verdict, so the example tests privacy alone.

Withhold the private input at the second reply while keeping the padding coins available. `distinguish` proves for every pair of masks that an auditor answering with one bit receives the second challenge turn exactly when the secret is zero. After dropping the last outer observation, a test of the full view counts four deliveries versus none. By the triangle inequality, even an unbounded simulator must have error at least one half on one secret. Lean proves this in `missing_input_lower_bound`.

Does any private failure leak? In `same_batch`, a malformed challenge causes the first of two replies to fail for zero and the second to fail for one. The verifier receives neither part of this final batch in either case. The statement is missing with zero skipped challenges. `partial_batch` applies the [stopping-point theorem](../security/Proofs/Protocols/Stopping.lean) to prove equality of the actual prefix laws under every adaptive auditor. This separates total replies from the privacy condition.

## Private declarations

The [private example](Examples/Rounds/Private.lean) uses four chains. The verifier wants three locally correct chains with sampling error at most $7/8$. Each chain starts at zero. The prover privately supplies the four lengths, four output bits and a rule assigning the copies in each chain to four groups. It can group consecutive pairs or put copies four places apart. Each group contains at most two copies.

| When | Ideal checker | Verifier |
|---|---|---|
| Before the first challenge | Stores the declaration | Receives an empty receipt and sends two fresh bits selecting a chain |
| Before the second challenge | Stores seven intermediate bits for the chosen chain, including any padding | Receives a second empty receipt and sends two fresh bits selecting a group |
| After both challenges | Checks the message lengths and every copy in the chosen group against the stored values | Receives the bit and uses it as its verdict |

The checker can read the private messages. Its storage fixes their contents. An empty receipt alone is compatible with any contents. Implementing these checks privately with commitments and proofs is open.

[Lean proves](Proofs/Examples/Private.lean) that for any fixed declaration and any intermediate reply depending on the first challenge, at most 14 of 16 pairs yield a positive verdict when the declaration is malformed or fewer than three chains are correct. The [coverage calculation](../security/README.md#compute-accounting-with-spot) applies to every grouping. This bound is tight. If just two chains claim output one and all intermediate bits are zero, only the last copy of each incorrect chain fails. Exactly two pairs select one of those copies.

For supported declarations (13 bits with four zero outputs), the simulator samples the two challenges and constructs the six messages visible to the verifier, including its verdict. It receives no input specific to the run. [Lean checks](Proofs/Examples/Private.lean) exact equality of these distributions and takes simulator efficiency as a premise. This covers the fixed verifier with the ideal checker. The checker itself sees private messages.

`bash check.sh --rounds` compares the honest verifier view on all 16 pairs for all 512 choices of lengths and grouping rule. It also exercises the following cases.

| Change | Observation |
|---|---|
| Choose which two chains are incorrect after seeing the first challenge | Either fixed declaration gives 14 positive pairs. Choosing late gives 16. |
| Check only the first copy in each selected group | Two incorrect final copies are never checked. All 16 pairs give a positive verdict. |
| Rotate the second challenge by zero or two places | All 16 rules based on the first challenge give 14 positive pairs. Choosing after the second challenge gives 16. |
| Move one incorrect output from chain zero to chain one | Both give 15 positive pairs. The first challenge selects chain zero and the verdict is zero on one pair in the first case and none in the second. |

The last row explains why the privacy theorem specifies its request class. The verdict has the same distribution in both cases. The joint distributions of challenges and verdicts differ. One simulator for that auditor cannot reproduce both.

## Exchange examples and integration checks

The remaining examples on this page use [Exchange](legacy/README.md) or standalone components. The [two-frame Flock protocol](legacy/Constructions/Flock/Protocol.lean), its [properties](legacy/Constructions/Flock/Properties.lean) and [proofs](legacy/Constructions/Flock/Proofs.lean) are one concrete choice.

Run `bash check.sh --legacy` from `experimental/` for the [standalone matrix example](legacy/Examples/Matrix/Period.lean) and [message routing checks](legacy/Examples/Exchange.lean). The [security definitions](../security/Definitions/README.md) need only Lean.

The [two-stage SPOT example](legacy/Examples/SPOT.lean) commits to two computations of a double negation. The first challenge chooses one computation. The second chooses one negation. All 16 combinations of the challenges, test randomness and a changed or unchanged intermediate bit run through the party loop. Under recursion the [test argument](legacy/Constructions/Recursion.lean) discloses the replies. The verifier checks both correct and altered openings against the original commitments. It tests wiring and message order. It gives no privacy guarantee.

[Sharing commitments](legacy/Examples/Shared.lean) runs two-stage SPOT, a Pearl+ opening and a timed memory pass in one schedule. Read [the schedule](legacy/README.md#sharing-a-commitment) first. The example uses transparent openings, a small arithmetic model and supplied clock readings. It checks all 16 combinations of four binary selections at one work salt and one memory seed. It also checks which changes to a product can escape sampling, a disagreement about the registered operand, a late receipt and a check that refers to a message the attester never received. These are tests of composition. They establish no privacy, sampling error rate or physical resource bound.

## Sharing messages in Exchange

The [matrix example](legacy/Examples/Composition.lean) runs two Exchange protocols in parallel. Each starts by committing to the entries of A, B and Y = AB. SPOT samples a dot product, obtains a commitment to its intermediate value, then samples one of its two blocks. The product check sends a salt, obtains commitments to the formed products and samples one to open.

[`share`](legacy/Sharing.lean) removes one 192-bit message, leaving nine messages in five rounds. The example also runs after an earlier checkpoint. Changing the operand order keeps both messages. Aborting the sampled argument leaves the independent product opening intact. Under recursion, both pairs of simultaneous challenges and both pairs of simultaneous replies keep their rounds. The test checks 64 combinations of sampling choices and salts.

The [sharing proofs](legacy/SharingProofs.lean) relate each original message to its new address. With matching inputs, prior messages and fresh bits, the sender emits the same contents. For any shared verifier history, restoring the retained packet at both addresses gives the same checkpoint decisions with the same prior decisions and fault status. The restoration uses only packets available by each cut. Losing a shared packet affects both readers. These results concern the verifier's observations. A reduction for a resource-bounded prover must also account for the additional transmission.

In the example, `sameOutput` proves agreement when both checks open the same result with the transparent encoding. Cryptographic binding, privacy and physical work require separate arguments.

---

The optional checks below also use the full Verity checkout. Run them from its `experimental/` directory.

## vLLM's scheduler as one program

[One program](serving/README.md) computes vLLM's schedule and token loop. Its unrolled circuit is compared with five recorded CPU runs. This needs no other part of the checkout. Run `bash evidence/serving/run.sh`.

## vLLM replay on CPU

From `experimental/`, with Lean 4.34.0 and the repository's Python test
environment including CPU PyTorch, run

```sh
bash evidence/vllm/run.sh
```

The [example](vllm/epoch.py) uses the [integration's simulated
engine](../../tests/adapters/vllm/test_e2e.py) with the real recorder, compiler
and replay. Python exports the toy workload's rotation, cache write and
attention subcircuits in the [Core format](../verity/circuits/README.md). [Lean](vllm/Run.lean)
decodes the tree with [CircuitCodec](../verity/circuits/Codec.lean) and derives requests
from the root paths. Python maps those requests to
epoch blocks and returns the replayed values.

Lean derives the requests again before checking the replies. For each
48-word input it checks every wire. The query and key must come from
different halves of the same rotation. The second attention call must
read both cache writes in order, even if the values happen to coincide.

The test prepares both stage-one blocks up front and exercises all four
challenge pairs. Stage one selects a block and the prover commits to its
two calls. Each call is a stage-two block. Stage two selects one to open.
Changing the blind or committing to an incorrect sum must fail. Changing
an unrequested opening must leave the verdict unchanged. This runs with
HM96 and transparent commitments.

This example supports only the toy model's direct root calls. It checks
the selected opening by re-executing a 16-bit sum. It does not authenticate
the declaration against a running engine, verify real attention or use
Flock. The Flock example below checks a different workload.

## SPOT with the plain Flock verifier

[The replay](flock/Run.lean) runs one SPOT stage using the recorded
plain-tree session. SPOT derives the statement from the public files,
commitment and challenge before reading the session. [Connect.pinned and
Connect.verified](flock/Connect.lean) tie a positive verdict to that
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

**What is committed.** In this single-stage construction SPOT checks the
SHA-512 digest of the public file before using the challenge. Each block has
three salted HM96 commitments in that file. Flock packs selected blocks into
its table. [Rows.sampled](flock/Rows.lean) transfers openings from the
table back to the original block and port, conditional on the checked row
mapping and the block equations on one assignment. Flock's internal commitments
to its proof remain private to the construction.

The replay checks the 48 selected positions without reading private data.
To also check the row commitment function, pass a fresh 32-block CPU stage as
the third argument. Generate it with the reference prover environment using
`python tests/verity/protocols/proof/flock/prover/plain_hidden.py --out "$STAGE"`.
Keep the stage private. Only the optional comparison reads its openings.
This is a second population and supplies no witness for the recorded proof.

## Generate a fresh proof locally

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

## The masked profile at Core's graph

[Masked.lean](../constructions/Flock/Masked.lean) runs the deployed `--zk` verifier through
the turns, record and frames of the plain profile. The circuit file is the
plain one, which already has a mask range. With the same private stage and
prover:

```sh
bash evidence/flock/argument.sh --zk "$STAGE" "$FLOCK_CIRCUIT"
```

The script makes two masked sessions and a plain one for one sample, runs the
honest session, and checks that each changed message, other coins, another
sample and a proof of the other profile give a verdict of zero with the
verifier's reason. It then runs two-stage SPOT with four masked proofs of
children. It tests the verifier. It does not show that a run hides its witness.

The coins of a run are independent draws. The graph's actions check no opening of
the coin tree, so the root and key at position 1 bind no later coin.

## Accounting protocols on CPU

The [concrete constructions](Constructions/Accounting) reuse the standalone
protocols. The repository verifier packages are dependencies of this optional
build only. The examples run independently with deterministic inputs.

| Construction | Public information and interaction | Limit of this check |
|---|---|---|
| [Pearl+](Constructions/Accounting/Compute.lean) | Given the salt and three HM96 roots, the prover opens both operand rows and the arithmetic transcript. Lean derives the noise and checks the tile. | One 1 × 1024 by 1024 × 1 product with singleton trees. No salt ceremony, sampling, served output or work credit. |
| [PoUS and PoUB](Constructions/Accounting/Memory.lean) | Lean decodes eight P2 blocks against the original commitment. PoUS checks one address challenge. PoUB checks both opening positions against the same pass commitment. Both protocols authenticate the data against the same store root. | Opening checks only. No clock measurements, capacity or throughput claims. |
| [Network accounting](Constructions/Accounting/Network.lean) | The verifier derives the expected certificate message from the declared slots. The attester reports the observed message over an authenticated channel. | One egress window. Authentic delivery is assumed. No signature or clock synchronization check. |

The [Pearl+ run proof](Constructions/Accounting/PearlPlus.lean) follows
the reference loader and sampling plan. A call with an eligible cell must
commit to its served output. The [materialization proof](Constructions/Accounting/PearlPlusMaterialization.lean)
follows the run commitment through the masked tile opening to the segment
hash inputs. See [the assumptions](../security/Proofs/WORK.md#from-the-run-commitment-to-actual-inputs)
for the timing and device claims. The [CPU check](accounting/PearlPlus.lean)
uses the reference test instance with zero work credit. It checks matching and changed
coin records, a missing output root, an absent opening and a one-bit change under a new valid root. A
separate layout check exercises a partial chunk and a partial hash segment.

From `experimental/` in a full checkout, build the reference proof once.
The [script](accounting/pearl.sh) builds the experimental modules in a
temporary directory, replays both reference proofs and the three experimental
modules through the kernel and runs the CPU check.

```bash
(cd ../security/Proofs && lake build Proofs.Properties.Pouw.PearlPlus.{Verdict,Open})
LEAN_PATH="$(cd ../security/Proofs && lake env printenv LEAN_PATH)" bash evidence/accounting/pearl.sh
```

Two details matter for composition. Delaying a frame can preserve the frame
root while changing the occupancy counts in the certificate message. Comparing
only roots would miss the delay. And a reference to a registered value only
earns a policy exemption once the parent has checked the value against setup.
The [matrix example](Examples/Matrix/Run.lean) illustrates that second step.
The joint run below checks both connections on one declaration.

Run from `experimental/` with Lean 4.34.0, Python and the reference checkout's
PoUS Python dependencies. Build the reference modules imported by the three
constructions and [memory example](accounting/Run.lean) first.
The script compiles Core in a temporary directory and generates its own store.

```sh
bash evidence/accounting/run.sh "$VERITY_CHECKOUT"
```

## One computation over two periods

[Projection](Examples/Projection.lean) connects 32 RoPE heads to two 1,024-term
dot products. Each product consumes 16 consecutive output rows. Both read
the same registered right operand, the first 16 coefficient rows. Lean composes
the two products with the rotation circuit, derives the opening order
from their input wires and checks source identity before opening values.
Both examples use [CircuitDescription.query](../verity/circuits/Query.lean) to resolve
paths and preserve repeated uses. The joint example groups the resulting wires into rows
and limits each block to 64 operations and 1,024 distinct charged sources.

Run from `experimental/` with the fresh plain stage and CPU prover above,
the accounting dependencies, and the built Lean objects for `Evaluate.Act`.
The stage must match the [pinned layout](joint/layout.sha512).
Use a private test stage. This example discloses values and uses test blinds.

```sh
bash evidence/joint/run.sh "$VERITY_CHECKOUT" "$FLOCK_CIRCUIT" "$STAGE"
```

1. [Open the shared rows](joint/Products.lean) against their HM96
   commitments. Widen each BF16 word to FP32 and bind the registered vector
   to the same P2 store used by both memory checks.
2. Bind the prior digest, fresh work salt, registration, public file and
   ordered Pearl+ roots before sampling. In [SPOT](joint/Audit.lean),
   stage one selects 24 heads and the prover commits to their published rows.
   Stage two selects 16 of those 24 heads using the original head addresses. This
   exercises nested sampling on one table. It adds no hidden interior rows.
3. The [plain Flock verifier](Constructions/Flock/Plain.lean) checks the
   fresh session and both proof frames. The CPU prover and local Rust
   verifier handle the internal interaction. Lean checks the recording.
4. Check both Pearl+ tiles against the ordered operands, one storage probe,
   one bandwidth position and the outgoing declaration digest on a simulated
   link. The second period reuses the registration and extends the first
   digest. [One composed protocol](joint/Audit.lean)
   determines the verdict. The memory attester receives a derived seed by
   an explicit message. The test selects the bandwidth position by period
   parity. It makes no claim of independent sampling or measured bandwidth.
5. **Trivial proof system — testing only.** [Re-execution](joint/Trivial.lean)
   reads the same commitment table and sample, opens the selected values
   and recomputes the rotations. It runs after the verdict and cannot
   substitute for Flock.

The [driver](joint/Run.lean) also checks refusals for a tighter policy,
altered openings, a different registered operand, swapped valid products,
changed history, changed intermediate digest and delayed traffic. The example
does not establish privacy, hardware timing, authenticated delivery or
recursive verification.
