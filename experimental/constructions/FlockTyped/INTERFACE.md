# Flock prover and verifier messages

The [public request](Request.lean) specifies the order of challenges and
replies in each mode. Both parties start with the same
public statement, mode, constraints `S` and cryptographic parameters. Let
`m = S.blocksLog + S.kLog`, `k = S.kLog`, and `N = 2 + 2 × S.regions.length`.
Use the [plain schedule](OpeningSchedule.lean) for m = 22…35 and the
[masked schedule](Hidden.lean) for m = 25…35. The smaller masked example is a test.
These are the typed schedules. The [masked opening](OpeningHidden.lean) does
not cover deployed wide-leaf statements with different level-0 lanes at m = 32…35.

## Core endpoints

| Mode | Prover | Verifier |
|---|---|---|
| Plain | [`compiledProver`](../../../security/Proofs/Constructions/FlockTyped/BitHonest.lean) | [`tapeVerifier`](../../../security/Proofs/Constructions/FlockTyped/RawTape.lean) |
| Masked | [`maskedBits`](../../../security/Proofs/Constructions/FlockTyped/SessionPrivacy.lean) | [`maskedTapeVerifier`](../../../security/Proofs/Constructions/FlockTyped/RawTape.lean) |

Fix the commitment circuit, statement and size setting. For plain replay,
use the public limit `Frame.budget 128 512 1536 S`. For masked replay,
use the same public per-reply limit as the live verifier.
The verifier takes a private random bit string of the public length. It
releases one bit at each challenge send. Save that string and the sequence
of prover bits actually received. For a family of verifiers `v` indexed by the public
statement `x`, [Core](../../verity/runtime/Transmission.lean) records this pair
with `Endpoint.recordTape verifier prover v p tape x` and replays it with
`Endpoint.verifyTape prover (v x)`. For both modes, replay gives the same
verdict, counting an unfinished interaction as a failure. Replay needs
no extra message boundaries or completion flag.

The [plain](../../../security/Proofs/Constructions/FlockTyped/TapeSecurity.lean)
and [masked](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
theorems use Core’s `Complete` and `KnowledgeSound` with uniform verifier
bits. Their frame budgets, size conditions and error terms differ.
For [masked privacy](../../../security/Proofs/Constructions/FlockTyped/AdaptivePrivacy.lean),
`masked_simulated` takes public candidate tapes. [`probe_simulated`](../../../security/Proofs/Constructions/FlockTyped/LearnChallenges.lean)
learns a prefix instead. Both use Core’s `Simulated`. For each verifier,
one simulator works for every supported opening. Its cost and error
bounds are hypotheses.

## Reusing an existing proof

Start with [Core’s transfer theorems](../../../security/Proofs/Core/Interaction.lean).
The main obligations for each execution are different.

| Goal | Existing result | What must agree |
|---|---|---|
| Completeness | `Complete.atStatement` | Supported statement and witness, honest tapes, verifier draws and verdict. Use `Complete.execution`. |
| Knowledge | [`Claims.Flock.Bits.replay`](../../../security/Proofs/Constructions/FlockTyped/ClaimTransfer.lean) | Fix one model across resets. Live acceptance implies record acceptance. Recover the record decision on every rerun and the columns when the record passes. Translate the witness with `KnowledgeSound.map`. |
| Privacy | `ZKmalR.observations` | One malicious verifier per auditor. Its prior state and message transcript determine the observation, including any partial delivery and stop. Bound the average fork error and the simulator cost. |

A file verifier agreeing on completed inputs does not establish either interactive condition.
In particular, the old masked verifier opens previously committed challenges.
The [typed message proof](../../../security/Proofs/Constructions/FlockTyped/ChallengeFields.lean)
already uses that simulator. Applying it to bits requires the correspondence for
each adaptive peer, including refusals and malformed openings.

The old [plain](../../../security/Proofs/Flock/Claims/KS/PlainLeafKS.lean) and
[masked](../../../security/Proofs/Flock/Claims/KS/ZkTauSlot.lean) knowledge proofs
use [repeated extraction](../../../security/Proofs/Flock/Claims/ERep.lean).
It reads only the decisions and accepted openings. `firstWait_congr` preserves
both the witness and the rerun count. The initial replay gates the work on acceptance. `extractWaits_bad` removes that replay
without changing the joint failure event. `ERepCost.extractWaits` retains the mean
cost with this gate. `extractWaits_reruns_le` bounds unconditional work by the number
of waits times the cap. Core's `Extractor` already permits adaptive stopping.
`QueriesSeed` specifies the stricter behavior of querying every entry in order.

[Single-table replay](../../../security/Proofs/Constructions/FlockTyped/RecordReplay.lean)
starts from the old verifier’s parsed constraints. Its setup needs a pin in a
non-mask range, which rules out the range-free `stmtOut` used in file tests.
For either mode, `recordProver` gives a writer the challenge blocks issued
so far and exactly the bits delivered before the next challenge. It keeps
both extra zerocheck challenges for the record and omits them from the live
tape. `readRecord_iff` characterizes acceptance by the typed file verdict
and the old checks on the public statement, challenges and earlier messages.

`record_knowledge_sound` requires a writer that produces an accepting
record whenever the live verifier passes. It may do anything on rejection.
On every reset, [`Extractor.mapQueries`](../../security/Proofs/Argument.lean)
keeps the chosen challenge blocks locally and queries only the live tape.
[`recover_incoming`](../../security/Proofs/Endpoint/View.lean) recovers the
received bits at each earlier send. Thus `readRecord` reconstructs the record
verifier’s entire view, including decisions on malformed inputs. The number
of resets is unchanged. Local reconstruction still costs work.

For the old records, [the parameter bounds](../../../security/Proofs/Flock/Claims/NumbersDeploy.lean)
give λ ≥ 201.98 at one table and λ ≥ 195.98 at up to 64 tables under `PlainIn` or `ZkIn`.
The plain verifier's [accepting scope](../../../security/Proofs/Flock/Claims/KS/PlainLeafKS.lean)
is narrower. It has one table.
[The bits theorem](../../../security/Proofs/Flock/Claims/Bits.lean) bounds the bad
event by t · 2⁻λ given at most t combined hash calls per run and `StrictBirthday`
for the associated finder. The live endpoint bounds below remain separate until
the writer, witness relation and resource accounting agree.
[Challenge sampling](../../../security/Proofs/Constructions/FlockTyped/ChallengeUniform.lean)
proves that the transmitted bits have exactly the uniform distribution in
both modes given enough blocks and the specified round count. For m ≤ 35,
each draw fits precisely when N ≤ 65,536. This is a property of the old
block sampler. The bit endpoints have no such block capacity.

## Framing

Each `P(…)` is one prover reply, each `V(…)` one verifier challenge. Read left to
right, including consecutive messages by the same party. Each message is a
separate list of bits. Parentheses group fields by concatenation. The whole-message channel
preserves boundaries. On the bit channel the verifier can issue one challenge
as several field sends. [Core’s `fragment`](../../verity/runtime/Transmission.lean)
retains the ordered challenge bits and the boundary of every prover reply.
[Both front ends](../../../security/Proofs/Constructions/FlockTyped/FrontEndpoint.lean)
agree with the reference at this level on fitting challenges. Neither channel
specifies a socket header, byte alignment or padding.

Both modes use their whole-message formats on the wire. Send the bits of
each reply consecutively. The verifier consumes the shortest prefix that parses
as a complete reply. Remaining bits belong to the next transfer. A zero-width
challenge needs no transfer. A failed rendezvous or a reply incomplete at the
limit stops the check. Once the final reply is complete the verifier returns
without waiting for disconnect.

For knowledge soundness, [both prover strategies](../../../security/Proofs/Constructions/FlockTyped/RequestFrames.lean)
run Core’s `messagePeer` with the verifier’s public request and reply
readers. At each position, `repliesTo` takes just the delivered challenge
bits. [The proof](../../../security/Proofs/Constructions/FlockTyped/BitChannel.lean)
shows that the same strategy represents the peer on every fitting run,
including refusals and malformed replies.

For privacy, [Core’s buffering peer](../../security/Proofs/Endpoint/Framing.lean)
follows the live request and receives each complete reply before showing it
to the auditor. The auditor can choose each challenge from the bits seen so
far. A partial challenge never triggers another reply.

[Both reply parsers](../../../security/Proofs/Constructions/FlockTyped/ReplyFormats.lean)
recover the original response and leave any trailing messages untouched.
This requires number and digest codecs that round-trip at the given widths,
and the two openings must have the public dimensions. The proof composes
the formats directly. [Plain commitment timing](../../../security/Proofs/Constructions/FlockTyped/ProjectedOracle.lean)
follows from the request and its framed reads. The extraction proofs still use
[`sessionPhase`](Conversation.lean) and [`maskedSessionPhase`](MaskedConversation.lean).
For a fixed public statement and starting state, one prover can supply
a family of replies across the supported streams exactly when equal
challenge prefixes give equal replies at that position, including absence.
This [characterization](../../../security/Proofs/Constructions/FlockTyped/Turns.lean)
is existential. A reply is indexed by its position and prior challenges.
The endpoint alone determines how much of it is delivered.

Both bit receivers replay delivered inputs through Core's `Endpoint.fromInputs`.
[`fromInputs_prefix`](../../security/Proofs/Endpoint/Input.lean) shows that
once a buffer yields a result, no strict prefix or extension can yield one
for the same endpoint. This holds even when the sender chose arbitrary bits.

Both modes use one salt tape for the main table commitments. If the
first level needs $a$ bits and the remaining levels need $b$ in total,
the exact minimum for $r > 0$ repetitions is $a + rb$. The first
commitment is shared. [`salted_iff`](../../../security/Proofs/Constructions/FlockTyped/Completeness.lean)
counts the required bits. Their distribution is a separate premise.
The mask pads and blinds use additional randomness.

## Plain verifier guarantees

[Completeness](../../../security/Proofs/Constructions/FlockTyped/DirectRun.lean)
holds with the original 2⁻¹²² error bound at any limit at least
`Frame.budget 128 512 1536 S` under the deployed size hypotheses.
Compute this maximum from the public shape before drawing challenges.
For any fixed peer and fitted challenges, a run that passes at some
limit passes exactly at limits covering this budget. This describes
the final verdict. A smaller limit can interrupt a different prefix.

[Knowledge soundness](../../../security/Proofs/Constructions/FlockTyped/TapeSecurity.lean)
holds for the same verifier on the delivered prover bitstream and the
verifier’s challenges, with no additional record of reply boundaries or refusal.
Reruns use the same starting peer. The extractor can recover the frames by
running the public receiver on this input. Its running time remains unbounded.
The standalone check rejects trailing bits in a supplied buffer. Sends after
the live verifier returns were never delivered and do not belong in that buffer.

[Interruption privacy](../../../security/Proofs/Core/Game/EndpointPrivacy.lean)
concerns every cut of the same execution. The unrestricted delivery log and the
verifier’s prior state determine its pending offers and local result at each cut.
A verifier that stops after one bit need never see the rest of the message.
A proof about plain Flock still needs a simulator for its delivered bits.

## Message formats

| Symbol | Bits in order, with [the deployed codecs](../../../security/Proofs/Constructions/FlockTyped/MessageCodecs.lean) |
|---|---|
| F | One F128, 128 bits, low limb then high limb, least significant bit first in each |
| D | One 64-byte digest, 512 bits, byte order preserved and least significant bit first within each byte |
| W | Two F values, c0 then c1 |
| B | One raw 128-bit codeword entry in index order |
| M | Two W values, polynomial at zero then leading coefficient (see [Said](Values.lean)) |
| T[n] | Exactly n consecutive values of T in increasing index order, no prefix |
| L(T) | n one bits followed by one zero bit, then T[n]. Each nested list has its own prefix |

A list retains its prefix even when the verifier knows its required length.
For example, an empty list is the single bit `0`. An empty fixed vector uses zero
bits. [`Format.read`](Turns.lean) consumes a prefix. `Format.codec` requires the
entire reply to be consumed.

## Session order

1. `P(L(D))` sends the common level-0 cap. `V(F[24+m−k], F[24+m−k])` **in point order**
   means two consecutive points of 24+m−k fields each, in one message.
2. Execute repetition 0, then repetition 1, each with its own challenges.
3. `P(openings₀) P(openings₁)` supplies the two deferred answers in separate messages.
   Neither answer is sent until the second repetition's last challenge.

### One repetition

In masked mode first send `P(D)`, the root of this repetition's pad columns.
Use the covered values for the [masked front](MaskedFront.lean). Both modes have
the following [front schedule](Request.lean).

| Phase | Ordered messages |
|---|---|
| Zerocheck | `V(F[m−13]) P(F[64], F[64]) V(F)` for the outer point, rows AB and C, then z. Repeat `P(F,F) V(F)` m−6 times. End with `P(F,F)` for a and b. |
| Lincheck | `V(F) V(F)` for α and β. Repeat `P(F,F) V(F)` k−6 times. End with `P(F[64]) V(F)`. |
| Ring switch | Repeat `P(F[128]) V(F[7])` for each of the N claims. Then `V(F[N])` supplies all batch weights. |

The two round values are the evaluations at 1 and infinity. [Claim order](Front.lean)
is ab, c, then each [region](Link.lean) at point 0 followed by point 1.

### Opening

Start with `V(F[m−7]) P(F) V(F) P(M)` for the point, value, batch challenge and
first message. Traverse [the levels](Request.lean) in order. At each level
let b = `lv.lanes`, q = `lv.queries`, a = ⌊log₂(q−1)⌋+1. In masked mode take q
from `hiddenSchedule` even at level 0.

1. Receive `V(W)`, then repeat `P(M) V(W)` b−1 times.
2. Send the close for this level as specified below.
3. At each **nonfinal** level, repeat `V(F[next.cols+4]) P(F,M) V(F)` twice.
   Then exchange `V(F[q]) V(F[a]) P(M) V(F)`.
4. At the **final** level, skip step 3 and receive `V(F[q]) V(F[a]) V(F)`.

With earlier challenges and prover randomness fixed, changing the last
query in either repetition preserves the honest reply if the ordered row
addresses agree. [Plain Flock](Compile.lean) proves this for any tree
implementation. [Masked Flock](MaskedIOP.lean) also lets the pad challenges
vary if their ordered column addresses agree, including when the prover
refuses. [The live prover](../../../security/Proofs/Constructions/FlockTyped/MaskedBitHonest.lean)
then offers the same next reply or refuses at the same position for each
prior reply history, provided both challenge vectors fit the format.
The challenges still cross the wire and can affect the verdict.

| Level | Close, immediately after the lanes |
|---|---|
| Ordinary nonfinal | `P(L(M), L(D))` with one remaining round and the next cap |
| Masked level 0 | `P(W,W) V(W) V(W)` for the pair sums and two challenges. Then `P(L(M), W, L(W), M, L(D))` with **empty** rounds, blinded claim, 2q padding values, next message and next cap |
| Final | `P(L(M), L(F))` with one remaining round and a word of 2^(lv.cols+1) fields |

See the [plain](Opening.lean) and [masked](OpeningHidden.lean) shape checks.

### Inner argument, masked only

After the opening, exchange the following [four pairs](MaskedConversation.lean).

| Prover | Next verifier challenge |
|---|---|
| `P(F)` repeated masked c | `V(F)` sacrifice |
| `P(F,F)` ρ and σ | `V(F[10])` batch |
| `P(D)` commitment to τ | `V(F)` β |
| `P(L(F))` Y | `V(F[168])` column challenges |

Y contains `padCount S + 192` fields. Use [`padCount`](Pads.lean) and
[`innerDepth`](Inner.lean) for the dimensions. Take each column address from
the low `innerDepth (padCount S)` bits of its challenge, preserving repetitions.

## Deferred answers

Plain sends `L(Query)` for each repetition, one Query per level in order.
A Query is `(L(L(B)), L(L(bit)), L(L(D)))` in **column order** across all q
queries. First write all rows as 128-bit words, then all salts, then all
paths. A row contains 2^b words plus four extra words only at masked level 0.
Each salt contains 1,536 bits for HM96. The cap has 2^lv.cap digests.
Each [path](OpeningPaths.lean) contains `lv.d − lv.cap` siblings, leaf first.

Use [`positions`](Opening.lean) in challenge order. For every stratum c in
`lv.strata`, enumerate s from 0 to 2^c−1. Consume one challenge per slot.
The address has s as its high c bits and the challenge's low `lv.d − c` bits
as its suffix. Keep duplicates.

Masked sends the same table answer followed **in the same reply** by
`F, L(bit), L((F,F)), L(L(bit)), L(L(D))` for τ, its salt, the 168 pad
column pairs, their salts and their paths. Each inner path has `innerDepth
(padCount S)` siblings. See [`Format.maskedOpenings`](MaskedConversation.lean).

For example, at m = 25 and k = 14 the link challenge is 70 fields. Plain
level 0 has 218 queries and a 128-digest cap. Masked level 0 has 277 queries,
a 256-digest cap and 68 words per row. Each masked repetition has 282 pads,
474 fields in Y and 12 siblings per pad path.

## Stopping and acceptance

Use only challenges already delivered. A peer may stop at any bit.
The first failed rendezvous blocks later deliveries. The verifier parses the
scheduled replies it received. Missing replies, malformed encodings and
trailing bits inside a reply fail. Sends after the final scheduled reply
are ignored. Parsing alone does not check the equations or commitments.

The [masked honest prover](MaskedConversation.lean) withholds its next reply
if an outer coordinate is one, the [mask rank](MaskedSession.lean) test fails
at the last lincheck challenge, the pair is dependent after its second
challenge, or the inner β is zero. Rank includes all repetitions so far.
A stop preserves the preceding transcript.

Read the concatenated challenge bits with `Draws.session` or
`Draws.maskedSession`. Both consume the draws in the order sent.
The prover fills a missing suffix from the public request, even if the
last field element is incomplete. Excess bits fail. Keep the replies
separate and use `Format.session` or `Format.maskedSession` to parse them.
The [channel regression](../../evidence/Constructions/FlockTyped/Channel.lean)
uses small test codecs to exercise missing and malformed replies.

## File replay is a separate interface

The [plain](../../../security/Proofs/Constructions/FlockTyped/Verify.lean)
and [masked](../../../security/Proofs/Constructions/FlockTyped/MaskedVerify.lean)
single-table file verifiers require the public setup, a verifier session
record and two proof files. The [plain](../../../verity/protocols/proof/flock/verifier/Flock/Proof.lean)
and [masked](../../../verity/protocols/proof/flock/verifier/Flock/ZkProof.lean)
bincode containers have their own field order and lengths. Replay checks
[framed challenges](../../../verity/protocols/proof/flock/verifier/Flock/Transcript.lean),
file hashes and the shared cap. Masked replay also checks keyed challenges.
Concatenating live messages does not produce these files.
[Plain](../../../security/Proofs/Constructions/FlockTyped/VerifyEqual.lean)
and [masked](../../../security/Proofs/Constructions/FlockTyped/MaskedVerifyEqual.lean)
decision equivalence holds under the stated setup hypotheses. These theorems
do not supply a file encoder.

## What the verifier guarantees

[The two executable decisions](../../../security/Proofs/Constructions/FlockTyped/Verifier.lean)
take the public statement, the verifier's challenge bits and one bit list per
reply. [Agreement](../../../security/Proofs/Constructions/FlockTyped/PathProgram.lean)
holds for every input, including malformed ones.

Every list, including each row, salt and authentication path, uses the same
[prefix circuit](Frame.lean). Its input is a buffer with a zero wire, a mask
marking delivered positions, and the data. The verifier derives the initial
mask from the message length. Padding is zero. A scan of the data computes
prefix ANDs, marking exactly the leading ones.

The circuit reads the count from high bit to low bit. When the mask
has a one at position $2^k-1$, at least $2^k$ leading ones remain.
It emits a one and shifts both mask and message by $2^k$. Otherwise it
emits a zero and keeps both in place. The delivery mask moves with the
message. A one-bit field read consumes the delimiter. For example, when
the message is `11` and the buffer is `1100`, the first zero is padding.
The field read fails because its position was never delivered.

For example, input `11001` gives mask `11000`. The circuit returns a clear
failure flag, count `010` and suffix `01000`. Only the first two suffix bits
are data. The other three are padding. The branch choices reveal the count,
which the verifier can already read from the delivered message.

`Frame.withLength p` runs the next circuit `p` on the remaining buffer.
`Frame.withLength_read` proves the decoded result equals reading the count
and running `p` on the exact suffix. Missing delimiters invalidate the
result even though the circuit can still evaluate `p`. This is a statement
about outputs. It does not equate traces or timing. For example,

```lean
Frame.withLength (Frame.withLength (Frame.field n w))
```

reads two successive lengths and a field of width `w` in one program.
[The channel tests](../../evidence/Constructions/FlockTyped/Channel.lean)
serialize, execute and unroll that composition. In the generic list reader,
the continuation returns the buffer to Lean, which iterates over the
indicated elements. `Format.frame_read` proves equality with the reference
reader on every input. The native implementation stops at the first zero
by `Format.readLength_eq`, avoiding a scan of later fields.

`Frame.field` checks the last required position and advances the mask and
data together. Width zero always succeeds without consuming anything.
The output buffer can feed the next read directly. For example, a 127-bit
message in a 128-bit buffer fails a 128-bit read even if the last wire is
zero. A delivered 128-bit all-zero field passes this length check.

`Frame.field_eq` proves the complete output buffer for any capacity that
fits the message. `Format.fixed_read` also accounts for rejection by the
field codec. Native execution uses a single list split by `Format.fixed_eq`.

For lists of fixed-width elements, `Frame.withFields w p` uses the count
inside the circuit. It keeps the original buffer starting at the delimiter
and advances a copy by $c w$ bits, using one conditional shift per count
digit. A one-bit read then checks delivery and passes the suffix to `p`.
For an empty payload this checks the delimiter itself. For a nonempty
payload it checks the last required bit. Either way missing bits reject.

`Frame.withFields_read` proves agreement with reading the count, taking
the requested payload and running the next circuit. The count delimits
the payload within the retained buffer. Converting that view to a list
and interpreting the field values still happen in Lean.

Both modes use this circuit for rows of 128-bit words, salts, Merkle
paths, caps and the final field list. The masked inner argument also
uses it for Y and its paths and salts. Rows, salts and paths can each have
different lengths within a single message.

The condition `Format.Width r w` means that a reader rejects short input
and otherwise decodes only the first w bits, leaving the suffix alone.
The decoder may reject any pattern. Widths add under sequential reads
and multiply under repetition. By `Format.fields_eq`, checking the whole
span before decoding gives exactly the same format as reading one item
at a time, even for zero-width items and rejected encodings.

Native code uses the equivalent tail-recursive traversal to avoid copying
the payload. Salts use a single split after the header by
`Format.splitBits_eq`. For a list of rows, salts or paths,
[the outer scan](Nested.lean) uses one enable bit per leading one in
the header. Each enabled step passes the remaining buffer to the next
child reader. A missing delimiter or incomplete child prevents all
later child calls. Disabled steps preserve the buffer and failure bit.

`Frame.Advances.seq` passes the first suffix to the next reader on
success and skips that reader on failure. `Frame.Advances.loop` repeats
the same rule under a list header. Together they prove the boundary
calculation for [all query levels](Conversation.lean) in both modes.
Each level reads rows, salts and paths in order. The resulting suffix
must be empty in plain mode. In masked mode it starts the inner opening.

The circuit can locate a complete field whose value the codec rejects.
`Format.Tracks` therefore requires agreement on the suffix whenever
typed decoding succeeds. `Format.framed_eq` proves exact agreement,
including rejection, for the combined reader. `Format.queries_eq`
applies it to the table opening. Native code uses one typed traversal
by `Format.native_framed`. Interpretation of field values, the masked
inner opening and assembly of separate messages still involve Lean.

The security theorems for [plain](../../../security/Proofs/Constructions/FlockTyped/TapeSecurity.lean)
and [masked](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
Flock use the statement relation and the delivered bits. Each guarantee
has its own hypotheses.

| Claim | Scope |
|---|---|
| Plain completeness | At most 2⁻¹²² of the uniform draws fail under the statement size and layout hypotheses. |
| Masked completeness | At most 2⁻¹²² + 4m·2⁻¹²⁸ fail. The masks need enough words and the supplied tapes must satisfy the width and shape checks. |
| Plain knowledge soundness | For any bit prover, the extractor reads the challenge tape and delivered prover bits on its reruns. Missing deliveries reject. The [four-term bound](../../../security/Proofs/Constructions/FlockTyped/SoundBounds.lean) retains the algebraic error, two collision counts and a loss that depends on the number of reruns. |
| Masked knowledge soundness | The same access restriction holds. The bound includes the costs of recovering pads and rows and counts conflicting openings. |
| Masked privacy | For K candidate challenge tapes and n trials, the error is at most (1 − 1/K)ⁿ + η + Kε. Here ε is the larger of the fixed-tape prefix and full-log errors. η bounds the chance that the tape selected from the delivered challenges fails to extend them. |

With no supplied tapes, n dummy probes give error at most
Eₜ[min(1/(n+1), b(t)ⁿ) + nρ(t)] + α + ε. For verifier state t, b(t) is
the probability a dummy session stops short of the maximum challenge length
attainable at t. Two independent dummy sessions from t disagree on a bit
both delivered with probability ρ(t). Take the expectation over the prior.
The prefix error is α.

The algebraic term 2⁻²⁰⁰ is only one part of the knowledge error.
The total cost of extraction remains open.
Privacy assumes HM96 hiding for the deployed leaf. The verifier may adapt
its challenges after each bit. All possible tapes give η = 0, but K can be
exponential and the bound can exceed one. Efficient simulation for the
unmodified protocol remains open. Timing and transport metadata are omitted.

### Committed challenges

[Core](../../verity/protocols/proof/Challenges.lean) sends one frame of
commitments before the first request. `commitChallenges` opens each bit
at the verifier's original send. `checkCommittedChallenges` reads the
frame, checks each opening and releases the bit to the prover. A failed
decode stops the exchange. An unexpected direction or bad opening stops
it too.

Both privacy proofs include prior state and interruptions during the
initial frame. [The same identity](../../../security/Proofs/Constructions/FlockTyped/LearnChallenges.lean)
accounts for the delivered prefix. Only a successful decode needs a
simulation of the continuation, starting from the residual verifier.

* [With resets](../../../security/Proofs/Constructions/FlockTyped/BoundedPrivacy.lean),
  the simulator learns challenges by restarting the same verifier state.
  For L possible stopping lengths, it uses at most 1 + 2kL dummy sessions
  and fixed-path trials in expectation. The finite cutoff adds at most
  2⁻ᵏ error. The full error also includes a retry term, leaf hiding and the
  probability of two valid openings to different bits. Individual calls
  and replay still need cost bounds. [Two stopping lengths](../../../security/Proofs/Core/Game/BoundedRetry.lean)
  suffice to force error ≥ 1/(2(N+1)) for this sampler with N attempts.
* [Without resets](../../../security/Proofs/Constructions/FlockTyped/StraightLinePrivacy.lean),
  the simulator samples parameters with a private key that predicts every
  valid opening. It runs the fixed-path simulator once. For each allowed
  observer the error is at most ε plus the advantage of `setupTest` in
  distinguishing real from simulated parameters. The reduction uses the
  real prover with a witness. The simulator is the same for every witness.
  This requires an efficient dual-mode commitment and budgets for both
  algorithms. A concrete instantiation remains open.

[Completeness](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
requires a fixed header width, correct decoding and valid openings.
Knowledge soundness allows any encoding of the receipts and any bit
endpoint, including one that stops partway through the header. The
reduction uses perfect hiding under real parameters and replays the
same encoded receipts from the beginning on every rerun. Its sampler
and extractor have no proved running time. Extraction of **challenge bits**
under simulated parameters is separate from extraction of a **witness**
from a prover.

### What the dishonest prover can do

A [strategy](../../security/Proofs/Protocols/Strategy.lean) maps the
history of deliveries to a reply or a refusal. Each delivery is the
list of arguments wired to that turn. In [this graph](Turns.lean)
each turn reads every prior message. An arbitrary bit string is a
possible reply. Parsing and verification decide whether to reject it.

The quantifier ranges over all such functions. For a randomized prover
one may fix its private tape and reason about that strategy. Reruns
use the same strategy, including on histories reached more than once.
There is no limit on the prover's memory or computation in the algebraic
counts. A small numerical bound on collision events would require
additional assumptions about the hash and the resources of the parties
producing those collisions. The counts alone give no such bound.

Core gives the strategy the arguments of reached turns. It omits
separate branch and skip events. A protocol that exposes these events
to its prover needs to account for them when using this model.

For example, choose the same challenges up to a cap and two different
queries afterward. The delivered histories through the cap coincide,
so the strategy sends the same cap on both runs. Its answers to the
queries can differ. This comparison works even if a strategy is too
expensive to implement.

### Extractor queries

[KnowledgeSound](../../security/Definitions/Argument.lean) requires one
extractor for all prover strategies. Both modes fix the decoder with
`UsesDecoder`. The plain theorem uses [`recoverTape`](../../../security/Proofs/Constructions/FlockTyped/TapeSecurity.lean)
and the masked theorem uses [`recoverMaskedTape`](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean).
Both use [`recover`](Extractor.lean) to select the first satisfying table.
For each statement and list of challenges, the extractor reruns the same
starting prover once per entry, in order, including repetitions. It then
computes its answer from the resulting list of transcripts. The empty
list makes zero calls. Changing a reply outside the list has no effect.

The [Core proofs](../../security/Proofs/Argument.lean) separate three claims.

* `KnowledgeSound.usesDecoder_iff` states exactly which event is bounded.
  The verifier succeeds and this decoder fails to produce a valid opening.
* `UsesDecoder.queriesSeed` implies the query restriction. `QueriesSeed.count` gives the exact number of calls.
* `KnowledgeSound.queriesSeed_iff_sound` gives the limit of that guarantee.
  If the error budget allows the empty event, existence of such an extractor
  is equivalent to bounding acceptance on false statements. An unrestricted
  decoder can ignore every reply and choose a witness from the statement
  whenever one exists.

The [plain decoder](../../../security/Proofs/Constructions/FlockTyped/DeployedDecoder.lean)
lists exactly the tables within the deployed radius. It reads padded columns,
runs Guruswami–Sudan, unpacks each candidate and rechecks the original rows.
Rechecking matters because padding can hide missing or excess lanes.
`decodeRows_complexity` bounds field operations of the decoding step by
`flockPoly` in the column bits. This excludes filling the word, rechecking,
deduplication and final witness checks.
The [masked decoder](../../../security/Proofs/Constructions/FlockTyped/MaskedDecoder.lean)
includes the two extra lanes of the selected repetition and uses its padded
rate. For 25 ≤ m ≤ 35 the resulting set equals the padded list in the
security proof. The extractor can choose either repetition. The decoder
bound uses `zkPoly` and has the same exclusions. Both modes use
[the same column agreement proof](../../../security/Proofs/Constructions/FlockTyped/DecodeColumns.lean).

### Independent extraction with committed challenges

[The committed endpoint](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
sends receipts before the first challenge. Perfect hiding permits a change of
randomness that keeps each receipt fixed as the challenges vary.
`checkedMasked_knowledge_sound` uses this coupling across the live run and
its reruns. `independentMasked_knowledge_sound` uses fresh randomness for
the live run and for each of $k$ independent batches. Within a batch the
$n$ reruns keep the same receipt vector. The decoder stops at the first
valid opening and makes at most $kn$ queries.

For $25 \le m \le 35$ and at most 1,024 regions, the resulting error is at most
$$
2^{-96} + \operatorname{missingRate}
+ \mathbb E_r\!\left[\sum_i \operatorname{collisionRate}_i(r)\right]
+ \frac{1}{ek}.
$$

[The general argument](../../../security/Proofs/Constructions/Reruns.lean)
uses one extra batch paired with the live run only in the proof. If that
batch fails too, the original bound applies. Otherwise it was the only
successful batch among $k+1$, an event of probability $p(1-p)^k$ for a
batch success probability $p$. The decoder always checks its answer.
A small total error still requires bounds on the collision experiments,
sufficiently many reruns, and a large enough $k$. Perfect hiding supplies
no cost bound for sampling the coupled openings.

### Reducing a masked repetition

[The repetition proof](../../../security/Proofs/Constructions/FlockTyped/MaskedRepetitionSound.lean)
starts with arbitrary messages that pass the masked verifier. Given pads
that satisfy the product relation and every inner row, removing the masks
recovers the plain front checks and the hidden opening at the same claim.
The cap, challenges and authentication paths are unchanged.

[The combined theorem](../../../security/Proofs/Constructions/FlockTyped/InnerBound.lean)
fixes the pad root and the reruns before choosing h. This single h works
for every later choice of rows, challenges drawn from q distinct values,
and prover responses respecting the message order. If the product or a
row fails at h, the probability of passing without a missing opening or
a returned collision is at most

$$
\frac{N+3}{q} + \left(\frac{a}{N}\right)^{168}.
$$

Here N is the number of columns and a bounds the number of matching
positions of a word outside the decoding radius δ. One can take
$a = \lfloor (1-\delta)N\rfloor$. The theorem uses exact integer counts.

[The inner tests](../../../security/Proofs/Constructions/FlockTyped/InnerSound.lean)
use independent uniform challenges from a set of size q.

* Fix the pads before ε. The openings may depend on ε. Fix the rows before
  drawing the batch coefficients. A false product or row can survive the
  two tests with probability at most 2/q. This includes ε = 0.
* Fix the batch, pad vectors h and μ, and sealed value τ before β.
  If the batch fails at h, at most one β allows a passing dot product
  with response prefix h + βμ.
* From a fixed pad root, [rerun the prover](../../../security/Proofs/Constructions/FlockTyped/InnerReruns.lean)
  n times independently. Save the first verifying opening at each of N
  positions and fill unseen columns with zero. The chance that a fresh
  run opens any position missed by every rerun is at most N/(e·n).
* Fix Y and d positions where the saved table disagrees with its encoding.
  With 168 independent uniform positions among N, the chance of passing
  with no missing opening and no returned hash collision is at most
  (1 − d/N)¹⁶⁸. [The proof](../../../security/Proofs/Constructions/FlockTyped/InnerColumns.lean)
  allows the prover to choose its openings after seeing every query.
  It requires injective field encoding and uniform low bits. The
  [shared Merkle reduction](../../../security/Proofs/Constructions/MerkleBinding.lean)
  returns either the two conflicting leaf inputs or a pair of node inputs.

[Pad recovery](../../../security/Proofs/Constructions/FlockTyped/InnerRecovery.lean)
connects the two arguments. At a radius δ within the Reed–Solomon unique
decoding radius, any saved table determines a choice of h before ε.
Except on at most N/q of the β draws, a response Y within δ of the
combined table must start with h + βμ for a fixed μ. Thus a close response
can pass with a false product or row on at most (N+3)/q of the draws.
For a response farther away, the sampling bound above applies with d > δN.

The prover sends only a digest of τ before β. [Rerun from that digest](../../../security/Proofs/Constructions/FlockTyped/InnerSeal.lean)
and keep the first verifying opening. A fresh opening with none in n
reruns costs at most 1/(e·n). A different valid opening gives the two
inputs of a hash collision. [The close case](../../../security/Proofs/Constructions/FlockTyped/InnerCheckSound.lean)
uses this saved τ in the actual verifier. It allows even adversarial
column selection because closeness is already assumed in this case.

[Challenge order](../../../security/Proofs/Constructions/FlockTyped/MaskedStrategy.lean)
holds for any prover in the raw conversation. For either repetition, fix
the earlier challenges. The covered messages and repeated value are fixed
before ε, the two scalars before the batching challenges, the digest before
β and the response before the column queries. Final openings can depend
on all queries. To reason about all draws together, `Phase.sent` fills
missing or malformed replies with a fixed well-shaped default.
`masked_sent_reads` proves agreement whenever the real parser succeeds.
This proof device leaves the verifier's rejection behavior unchanged.

[The bound for either live repetition](../../../security/Proofs/Constructions/FlockTyped/MaskedInnerBound.lean)
fixes the link points, the other repetition's challenges and the column
reruns. One recovered pad vector works across all front challenges. For
each fixed front, among the uniform inner draws, the fraction on which
the masked check passes but the recovered pads fail the product or
row equations is at most

    (N + 3)/q + (a/N)^168

outside the missing-opening and collision events. Here q is the number
of distinct field challenges and a bounds the number of matches of a
far word. The count uses `everyInner` from completeness. The final
openings can depend on every challenge.

[The knowledge bound](#knowledge-error-on-recorded-messages) averages
over live sessions and reruns with the deployed code parameters.
It counts each collision experiment separately.

[Blinding at level zero](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenSound.lean)
adds two random multiples of committed words. With the pads fixed, the
lane claim and the two sums the prover reports are fixed before the two
multipliers. For any fixed candidate words, the claimed and correct
blinded sums are affine functions of the pair. A false lane claim makes
their constant terms different. On a square of Q distinct challenges per
coordinate they agree on at most Q pairs, even if the prover chooses the
blinded sum and padding afterwards. This is per candidate, before any
conditioning on the independence check.

[The first fold](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenFold.lean)
combines that count with the ordinary lane bound. The masked prover
sends no message after the last lane challenge. It still computes
exactly the ordinary final lane claim. For one fixed candidate front
and two fixed masking words, the chance that an incorrect starting sum
becomes correct after n lanes and blinding is at most (2n + 1)/Q.
The [first batch estimate](../../../security/Proofs/Constructions/FlockTyped/MaskedEarlyError.lean)
accounts for the list of candidates. Subsequent queries are counted separately.

[The query count](../../../security/Proofs/Constructions/FlockTyped/OpeningQueryCount.lean)
depends only on a row width and a value fixed at each position before
sampling. A malformed row counts as a mismatch. Both modes now use
this lemma. [Masked queries](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenQueries.lean)
check the width including all four extra words. Their value is the
fold of the ordinary lanes plus the selected pair and the padding
correction. For any fixed padding sent by the prover, the same count
bounds agreement with a distant codeword.

[Nearby codewords](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenDecode.lean)
are handled separately. At the deployed field, the corrected value
equals the padded column in the Reed–Solomon proof on every correctly
sized row. Any codeword within the stated radius therefore comes from
a candidate on a list determined by the table, repetition and schedule,
outside two exceptional events in the lane and extra-lane challenges.
The theorem fixes the padding length to the schedule and allows the
prover to choose every coefficient. It uses the earlier mathematical
decoding lemma.

[The two decoding exceptions](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenMisses.lean)
together cost at most (2ⁿ + 1)·a/Q for n positive lane rounds. Here a
is the bound on exceptional multipliers for a single pair of words in
the padded code and Q is the number of distinct challenges. There are
2ⁿ − 1 internal nodes in the fold and two extra lanes. The same file
bounds the list by the padded code's list bound.

[The combined first-fold theorem](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenBound.lean)
starts with a claim wrong for **every** candidate on that list. Write L
for the list bound. The chance that the hand-over holds and the blinded
sum is correct for **some** nearby next table is at most

    ((2ⁿ + 1)·a + L·(2n + 1)) / Q.

Only the second term pays for the list. Decoding fails on a set of
challenges determined by the committed rows, shared by all candidates.
The prover can choose a different next table and different padding for
each draw. [The equality of inner products](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenCandidate.lean)
only uses entries in the level. The first-fold bound assumes fixed rows,
fixed pads and the masked phase's order.

[Including the first sample](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenStart.lean)
adds at most L / |F| for a uniform batching challenge in the base field F.
Fix any opening point of the prescribed length. The phase order fixes the
unmasked value before batching. For each candidate that fails the original
claim, equality after batching is an affine equation with nonzero constant
term, so at most one challenge works. The same estimate holds for every
point.

[The session count](../../../security/Proofs/Constructions/FlockTyped/MaskedStartCount.lean)
uses this estimate in either repetition. Fix the link points and the
other repetition's challenges. Choose one assignment of pads for that
choice and recover the first word as a function of the root. The same
assignment must work throughout the remaining draws. The prover can
adapt to every earlier challenge. The proof groups the batch, first
lanes and blinding pair together by permuting the actual draw list,
including multiplicities. It fills stopped runs only to establish
message order. The counted event requires a parsed reply.

### From the blinded claim to the next level

Fix a list of candidate tables before drawing the two sample points.
Assume every listed table on the blinded claim disagrees with the
corrected rows at more positions than the decoding radius allows.

1. [Two samples](../../../security/Proofs/Constructions/FlockTyped/OpeningSamplePrefix.lean)
   give two facts outside the sampling error. A listed table on the new
   claim was already on the old claim. Any two such tables agree on
   every entry read by the verifier. The prover may choose the second
   answer after seeing the first batching challenge.
2. [The verifier](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenBatch.lean)
   adds the blind contribution before those samples and the ordinary
   row contribution afterwards. Moving the first addition past the
   samples combines the contributions under one query challenge.
3. [The query count](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenBatch.lean)
   charges the unique remaining table for escaping the row tests.
   Each other table can match at most one batching challenge.

[The combined bound](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenStep.lean)
counts both stages on the product of the actual draw lists. It assumes
fixed rows and a fixed list. [The order proof](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenOrder.lean)
starts from the live strategy. For repetition zero, future challenges in
repetition one can vary freely. For repetition one, hold the first
repetition's challenges fixed. In either case, hold the earlier draws
through the blinding pair fixed. The next cap, blinded claim and padding
are fixed before both samples. At points z₀ and z₁, the values have
the form Y₀(z₀) and Y₁(z₀, β₀, z₁), where β₀ is the first batch.
`hidden_level_order` uses these same functions for the claim actually
computed by the verifier across all continuations. This uses the
prescribed point length, since a missing coordinate would
read the fallback batch.

[Row order and width](../../../security/Proofs/Constructions/FlockTyped/OpeningCarried.lean)
follow from the path checks in both modes. Given the checked layout,
`checked_rows_iff` equates agreement at each authenticated entry with
reading the words at exactly the requested positions, in order and
at the prescribed width. This includes repeated positions and the
last query. No honest encoding or deployment size bound is needed.
Agreement with the recovered words still requires a separate argument
about reruns and hash collisions.

[Challenge order](../../../security/Proofs/Constructions/FlockTyped/OpeningLanesSum.lean)
uses `level_fixed` for the plain verifier. With a fixed recovery rule,
two passing openings that agree with the recovered words and share
the required challenge prefix have the same carried state, weight and
word at that level. The probability bounds use this fact separately
for the lane rounds, the out-of-domain sample and the row queries.

[Recovering a word](../../../security/Proofs/Constructions/FlockTyped/OpeningRecovery.lean)
uses the first verified answer at each position in a pool of reruns.
Every candidate path is checked under the fixed cap and width. The
fresh answer plays no part in choosing the word. For a fixed cap,
n positive independent reruns and one fresh run from the same draw
list, the fraction of trials where the fresh run opens any previously
unseen position is at most 2ᵈ / (e·n). Here d is the log₂ row count.
If both paths verify but the rows differ, `rowBreak` returns the actual
leaf or node collision. Outside these events, `rowsOn_recovered` proves
agreement for every entry. Applying the bound across levels requires
fixing each cap before drawing its corresponding continuations.

[The opening](Opening.lean) determines which rows to read. The ideal
IOP, the Merkle compiler and both extractors use `IOP.requests`.
For each repetition, `checkedLevels` pairs level zero with the shared
initial cap and every later level with the preceding fold’s cap.
The terminal query still runs when the folds end early.
`checkFrom_levels` proves this description for arbitrary inputs and
arbitrary implementations of the arithmetic. It makes no claim that
a malformed opening passes.

[The layout proof](../../../security/Proofs/Constructions/FlockTyped/OpeningLayout.lean)
shows that with the prescribed lengths, the verifier authenticates
exactly the requested sequence of rows. [The address circuit](../../../security/Proofs/Constructions/FlockTyped/LevelChallenges.lean)
selects those same rows in both modes. [Authentication](Read.lean)
needs only the schedule, caps, challenges and openings. The algebra
is still required to decide whether the session passes.

[The masked verifier](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenRows.lean)
therefore reads exactly the recovered rows, in query order, whenever
its checks pass and no queried position is missing or gives a collision
(`hidden_rows_recovered`). This statement is conditional on the supplied
rerun pools. It does not assume that the prover used an honest encoding.

[The exact agreement test](../../../security/Proofs/Constructions/FlockTyped/OpeningAgreement.lean)
uses the same disagreement event as the probability bound. Once the
paths verify, every row agrees with the recovered word if and only if
each queried position was saved and no row yields a collision. Positive
row width matters because an unsaved position defaults to an empty
list. All Flock widths are positive, including at the last query.

[Each parsed entry at level zero](../../../security/Proofs/Constructions/FlockTyped/MaskedPool.lean)
refers to the same root in both repetitions. A refusal or failed parse
contributes no rows. [The counting argument](../../../security/Proofs/Constructions/FlockTyped/MaskedAllRows.lean)
uses one pool for both repetitions and charges each missed position once.
It needs only a common root across parsed runs and the lengths of both
openings. [The protocol proof](../../../security/Proofs/Constructions/FlockTyped/MaskedTrials.lean)
supplies those facts even when the link points differ.

[For later words](../../../security/Proofs/Constructions/FlockTyped/MaskedLaterRows.lean),
fix one repetition and the challenges through the preceding fold’s lane
rounds. These include the blinding pair and, for the second repetition,
the entire first repetition. [This fixes the cap](../../../security/Proofs/Constructions/FlockTyped/MaskedCap.lean)
before either sample point. Draw the fresh session and n reruns independently
from any common list with that prefix. The chance of missing any verified
position at this level is again at most 2ᵈ / (e·n). This bound is per
level and repetition.

[Fixing a word](../../../security/Proofs/Constructions/FlockTyped/OpeningFixedPool.lean)
for the algebraic proof does not require the extractor to search for
good reruns. For each nonempty prefix class, average over the rerun
lists. At least one list gives a word whose disagreement rate on fresh
continuations is at most

    2ᵈ / (e·n) + Pr[the fresh run and independent reruns yield a collision].

The proof minimizes the combined error. The collision probability on
the right still uses independent draws. This argument is for the later
words only. The extractor needs actual sampled reruns for the first
word. For a product of prefixes and continuations, `fix_by_prefix`
chooses consistently on repeated prefixes and sums with the original
multiplicities. It incurs no factor for the number of possible prefixes
in the error probability.

[The opening draws](../../../security/Proofs/Constructions/FlockTyped/OpeningCapDraws.lean)
split exactly at the cap, preserving their order. For
[the full masked session](../../../security/Proofs/Constructions/FlockTyped/MaskedCapDraws.lean),
move the independently drawn blinding pair into the prefix. This
permutes the enumeration while preserving multiplicities. In the first
repetition the second repetition belongs to the continuation. In the
second repetition the first belongs to the prefix. Reading the prefix
back from a session gives the original prefix. Two sessions give the
same prefix if and only if their challenges through the cap agree.

[The live bound](../../../security/Proofs/Constructions/FlockTyped/MaskedPrefixRows.lean)
applies to any prover on a nonempty challenge list of this form. The
split is chosen before the prover. For each later level and repetition,
the comparison pool may depend on the prover and the prefix. It is
fixed across all continuations. The bound above now counts disagreement
on the original session draws.

[The collision finder](../../../security/Proofs/Constructions/FlockTyped/OpeningPrefixRows.lean)
uses independent reruns with the same prefix. It checks fresh entries
at the specified level and returns a pair of distinct inputs with equal
leaf or node hashes if two verified rows disagree. It has no access to
the comparison pool chosen in the proof. This gives an explicit event
to charge. A small bound on that event still needs a security assumption
and a cost analysis.

[All later words](../../../security/Proofs/Constructions/FlockTyped/MaskedRowBound.lean)
are covered simultaneously by `masked_later_bound`. Index the later
caps of both repetitions by i. Write Dᵢ for the number of possible
positions under that cap and nᵢ for its positive rerun count. Then

    Pr[any later verified row disagrees] ≤ ∑ᵢ (Dᵢ / (e·nᵢ) + δᵢ).

Here δᵢ is exactly the fraction of fresh sessions and nᵢ independent
continuations for which `findRowCollision` returns a collision at i.
The comparison pools may differ across caps. The proof needs no
independence between the disagreement events. The shared first word
has its own bound because the extractor actually uses it.

[Adding the shared root](../../../security/Proofs/Constructions/FlockTyped/MaskedAllRows.lean)
takes that later-word bound as input. Sample the fresh session and the
extractor’s n₀ independent full reruns. Pool verified entries from both
repetitions at the root. The chance of any disagreement anywhere in the
session increases by at most D₀ / (e·n₀) plus the probability of finding
a collision against this pool. This charges the first word once. Outside
the combined event, `hidden_rows_recovered` applies to both repetitions
whenever their masked opening checks pass.

### Intermediate levels

[The masked conversation](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixOrder.lean)
uses the ordinary folds at their original indices after the first query
batch. Fixing all earlier challenges and the current lane challenges
fixes the next cap before either sample point is drawn. This uses only
the lane challenge count, even for malformed replies.

[The lane bound](../../../security/Proofs/Constructions/FlockTyped/OpeningLanePrefix.lean)
counts a challenge sequence once if any continuation can put a nearby
table on the claim or fail the fold condition. Replies need agree only
on reached histories with the same challenge prefix. We fill missing
prefixes arbitrarily for the count. This preserves all reached claims
with enough messages and makes no assumption that a prover always replies.
[At the last level](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixLanes.lean)
the prover can use every lane challenge to choose the final word. It must
choose that word before seeing the queries.

[The same count](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffix.lean)
applies in either mode after the first level. Fix the two consecutive
words and the lane challenges. Suppose the fold satisfies the proximity
bound and the claim excludes every fold of a nearby table. Two samples
leave at most one nearby next table on the claim except for the stated
sampling error. That table was already on the claim, so it cannot be
a fold of a nearby table. The query bound therefore applies to it.
Only the next word needs a list size bound in this step. The count
allows the second answer to depend on the first sample and its batch.

[The verifier equation](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixClaim.lean)
shows where those answer functions come from. Across all continuations
of a fixed lane prefix with the prescribed lengths, the first value
depends only on the first point. The second depends only on that point,
its batch and the second point. Substituting them gives exactly the
claim computed by `level`, for any rows returned later.

[The count for the verifier](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixBound.lean)
fixes the incoming state, weight, two words and lane challenges. It counts
each pair of sample and query draws once if **any** valid continuation
makes a nearby table explain the next claim. The family may be empty.
The bound assumes distinct field elements, uniform low bits for the
queries and the list size bound at the next level.

[After the hand-over](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixState.lean)
the masked verifier uses these same transitions. Suppose no nearby table
explains the claim entering level one, and the checked rows agree with
the recovered rows. [In either passing repetition](../../../security/Proofs/Constructions/FlockTyped/MaskedSuffixLaw.lean),
one of three things must then happen. A lane block loses the fold
condition or admits a nearby explanation, an intermediate sample and
query block admits one, or the final query error occurs.

Why can we hold the inputs to the count fixed? Compare two continuations
before the first lane challenge of level l.

1. The [challenge prefix](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixPrefix.lean)
   fixes the hand-over, all completed folds and the weight.
2. With the same root and [recovery pools](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixRows.lean)
   through l, both runs read the same earlier rows outside the row errors.
   This fixes the state and the current word. Salts and paths can differ.
3. Now fix the lane challenges. The next cap is determined. With the
   same pool at l + 1 the next word is fixed too. The
   [ordinary count](../../../security/Proofs/Constructions/FlockTyped/OpeningSuffixPool.lean)
   therefore applies to all passing continuations together, even when
   later pools differ.

The [lane count](../../../security/Proofs/Constructions/FlockTyped/OpeningLanePool.lean)
uses only the first two steps. The [verifier and conversation](../../../security/Proofs/Constructions/FlockTyped/OpeningMaskedLanes.lean)
supply the message lengths and the order of replies, including at the
last level. The count assumes the list size and fold bounds. It charges a
sequence once if any continuation loses the invariant, even when different
sequences lead to different caps.

### From a fixed history to both repetitions

[Partition the draws](../../../security/Proofs/Constructions/FlockTyped/Counts/Partition.lean)
by fixing all challenges except the block under study. If the block
has D draws and at most b can cause the event for each fixed choice
of the other challenges, at most ⌊N b / D⌋ of the N session draws can
cause it. This is a permutation of lists, so multiplicities count.
The [opening](../../../security/Proofs/Constructions/FlockTyped/OpeningBlocks.lean)
and [session](../../../security/Proofs/Constructions/FlockTyped/MaskedBlocks.lean)
lemmas use exactly the verifier’s draws.

[At each block](../../../security/Proofs/Constructions/FlockTyped/MaskedLevelCount.lean)
retain only the parsed responses in the event. Their earlier messages
come from the same strategy. An empty family costs zero. This transfers
[both conditional counts](../../../security/Proofs/Constructions/FlockTyped/MaskedLevelBound.lean)
to live sessions without requiring the prover to finish on every draw.

At the [hand-over](../../../security/Proofs/Constructions/FlockTyped/OpeningHandover.lean),
the verifier reads the full first rows for blinding and their prefixes
for the ordinary fold. A table explains the blinded claim if its weighted
sum equals that claim and its encoding agrees with the blinded fold
outside at most the allowed number of positions. Wrong row lengths count
as disagreements. This is `HandoverMatches`.

Suppose no such table exists. After fixing the first cap, the
[reply order](../../../security/Proofs/Constructions/FlockTyped/OpeningHandoverOrder.lean)
gives one pair of sample answer functions across all continuations.
[The first block bound](../../../security/Proofs/Constructions/FlockTyped/OpeningHandoverBound.lean)
counts the draws on which a nearby table can nevertheless explain the
claim entering level one. [On live sessions](../../../security/Proofs/Constructions/FlockTyped/MaskedHandover.lean)
only the root pool and the pool for the first cap must agree for this step.

[The combined bound](../../../security/Proofs/Constructions/FlockTyped/MaskedSuffixCount.lean)
counts passing runs with agreeing rows and no table explaining the
blinded claim. For each fixed seed of root reruns, add the first block
term, the lane terms at levels 1 through R, the sample and query terms
at 1 through R − 1, and the final query term. Here R is the last level.
Charge that sum twice for the two repetitions. The events may overlap.

The theorem assumes the list size and folding bounds, a nonempty list
of distinct field elements, uniform low bits and pools fixed by the
appropriate prefixes. Missing or conflicting rows are separate events.
[Returning to the original batch](../../../security/Proofs/Constructions/FlockTyped/MaskedCandidate.lean)
requires pads satisfying the product and row equations. Outside the row,
blinded fold and initial padding errors, the front checks hold after
unmasking and at least one padded candidate satisfies their batched claim.

### From one repetition to a circuit opening

[The extraction theorem](../../../security/Proofs/Constructions/FlockTyped/MaskedExtract.lean)
fixes either repetition. If the verifier passes and the extractor fails
to return a valid circuit opening, at least one of six things happened.

| Error | What went wrong |
|---|---|
| Pads | The recovered pads fail a product or row equation. |
| Rows | An authenticated row is missing from the recovered word or disagrees with it. |
| Blinded fold | No nearby table explains the blinded claim. |
| Initial padding | A nearby table explains the blinded claim but no padded candidate satisfies the original batch. |
| Front | A candidate survives the batch and front checks despite a false product, pin or link claim. |
| Link | A candidate passes the link checks despite a wrong public region. |

[The decoding radius](../../../security/Proofs/Constructions/FlockTyped/MaskedRadius.lean)
at level zero is the smaller of the ordinary radius and the integer
radius allowed by the padded code. Every candidate in this smaller
ball is in the ordinary ball, so the same list size bound applies.
The fold bound holds for any radius within the ordinary limit.
Later levels keep their ordinary radii. These claims use the typed
masked schedule for $25 \le m \le 35$.

The [front bound](../../../security/Proofs/Constructions/FlockTyped/MaskedFrontCount.lean)
charges the ordinary front bound once per candidate. Removing fixed pads
preserves message order. The [link bound](../../../security/Proofs/Constructions/FlockTyped/MaskedLinkCount.lean)
uses the same list for every pair of link points because the prover
sends the root first. Outside these errors a listed table satisfies
every constraint.

[The extractor](../../../security/Proofs/Constructions/FlockTyped/MaskedRecovery.lean)
uses only the challenges and parsed replies of its reruns. It takes
the first parsed root and pools entries from both repetitions. If no
rerun parses, the pool is empty and every row is missing regardless
of the root. It searches the padded list for a satisfying table and
applies the statement decoder. It never receives the pads, the later
row pools or the reference session.

[On the wire](../../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
the extractor reconstructs frames from the prover bits delivered on
each rerun. A partial frame stays partial. The verifier rejects missing,
malformed and trailing input.

### Masked knowledge error

[The knowledge soundness theorem](../../../security/Proofs/Constructions/FlockTyped/RecordedKnowledge.lean)
fixes a circuit statement and either repetition. One extractor works for
every bit prover. It reruns the prover on exactly the supplied list of
verifier challenges and applies the specified decoder (`UsesDecoder`).
[The bound](../../../security/Proofs/Constructions/FlockTyped/RecordedTrials.lean)
counts the joint event of passing and failing extraction. Draw one live session
and $n>0$ independent reruns uniformly, using the same strategy.
For $N>0$ possible session draws, the probability that the executable
verifier passes and the recorded extractor fails to return a valid
circuit opening is at most

$$
\frac{P+B+A}{N} + \epsilon_{\rm later} + \frac{2^{d_0}}{e n}
  + \Pr[\text{root row collision found}].
$$

For $25 \le m \le 35$ and at most 1,024 regions, Lean proves
[$(A+B)/N \le 2^{-96}$](../../../security/Proofs/Constructions/FlockTyped/MaskedError.lean).
The [probability theorem](../../../security/Proofs/Constructions/FlockTyped/RecordedProbability.lean)
adds the costs of missing openings and collisions to this algebraic error.
The estimate applies to either repetition. Squaring it would require a separate argument.

* $P$ bounds passing sessions with [missing or conflicting pad openings](../../../security/Proofs/Constructions/FlockTyped/PadRecovery.lean).
  For $M$ column positions, choose any positive numbers $u,v$ of
  comparison runs. The bound is
  $P/N \le M/(eu) + 1/(ev) + p_{\rm column} + p_{\rm seal}$.
  The [column experiment](../../../security/Proofs/Constructions/FlockTyped/PadColumns.lean)
  fixes the link points and the other repetition, then resamples the chosen
  repetition $u$ times. The [sealed value experiment](../../../security/Proofs/Constructions/FlockTyped/PadSeals.lean)
  fixes everything through the seal and resamples the evaluation challenge
  and column positions $v$ times. The two probabilities count collisions
  found by comparing authenticated openings in the live and resampled sessions.
* $B$ bounds the remaining [invalid pad equations](../../../security/Proofs/Constructions/FlockTyped/PassingPads.lean).
  For $q=2^{128}$ field elements, the inner
  count gives $B/N \le (M+3)/q + (\lfloor 9M/16 \rfloor/M)^{168}$.
  For $m \le 35$, [the resulting bound](../../../security/Proofs/Constructions/FlockTyped/PadError.lean)
  is $B/N \le 2^{-114}$ for either repetition.
  [The code](../../../security/Proofs/Constructions/FlockTyped/PadParameters.lean)
  has rate at most $1/8$, so its unique decoding radius is at least $7/16$.
  [Grouping sessions](../../../security/Proofs/Constructions/FlockTyped/MaskedInnerDraws.lean)
  by all other draws preserves the count even for adaptive replies.
* $A$ is the sum of the [blinded fold bound](../../../security/Proofs/Constructions/FlockTyped/MaskedSuffixCount.lean)
  and [initial padding, front and link bounds](../../../security/Proofs/Constructions/FlockTyped/MaskedCosts.lean).
  For $25 \le m \le 35$, [the levels after level zero](../../../security/Proofs/Constructions/FlockTyped/MaskedSuffixError.lean)
  contribute at most $2^{-98}$ to $A/N$. Including [level zero](../../../security/Proofs/Constructions/FlockTyped/MaskedQueryError.lean)
  brings this to at most $2^{-97}$. With at most 1,024 regions,
  [the initial checks](../../../security/Proofs/Constructions/FlockTyped/MaskedEarlyError.lean)
  contribute at most another $2^{-103}$.
* The first level has $2^{d_0}$ row positions. For the later levels,
  choose any positive number $n_i$ of comparison runs per cap $i$
  across both repetitions. Each comparison keeps the challenges through
  its cap fixed and resamples the rest. With $2^{d_i}$ row positions,
  [the later-row bound](../../../security/Proofs/Constructions/FlockTyped/MaskedRowBound.lean) is

$$
\epsilon_{\rm later}
= \sum_i \left(\frac{2^{d_i}}{e n_i} +
    \Pr[\text{row collision found at cap } i]\right).
$$

[One averaging argument](../../../security/Proofs/Constructions/FlockTyped/Counts/Comparison.lean)
covers rows, columns and sealed values. For each fixed prefix, some choice
of reruns does at least as well as the average over independent suffixes.
Using that choice in the proof costs no factor for the number of prefixes.

The experiments are fixed before choosing the prover endpoint. For each
draw, [`projectedMaskedExchange`](../../../security/Proofs/Constructions/FlockTyped/RecordedKnowledge.lean)
parses the frames delivered by that endpoint. A stopped or malformed run
that fails to parse still counts as a draw and supplies no opening. In
particular, if the prover sends a digest and then stops, the proof can
use the fact that the digest was fixed. It cannot use a default opening
in any collision experiment. Only root reruns go into the extractor.

Lean proves the count before division. [Fixing the reruns](../../../security/Proofs/Constructions/FlockTyped/MaskedCount.lean)
keeps the recovered word fixed for each root. [Averaging](../../../security/Proofs/Constructions/FlockTyped/MaskedTrials.lean)
then charges the shared root once. Neither step assumes independence
between repetitions. The theorem requires a well-shaped default reply,
used to complete partial histories in the proof. A numerical security
claim still needs bounds on collision probabilities
and choices of rerun counts. The list search has no efficiency guarantee.

### The final equation

[One proof](../../../security/Proofs/Constructions/FlockTyped/OpeningLastLevel.lean)
covers any initial claim and any schedule with the required dimensions
and challenge lengths. The verifier computes the final weight from its
public basis sums. The proof shows that weight equals the one obtained
by following each fold, sample and query. If the equations hold, the
claim after the last query is the inner product of that weight and the
last word actually sent. There is no probability loss at this step.

[The masked instance](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenLast.lean)
uses the masked query counts, including the different first level.
It requires neither an honest prover nor an assumption about the hash.
[The suffix count](../../../security/Proofs/Constructions/FlockTyped/MaskedSuffixCount.lean)
connects the blinded first-level claim through the intervening levels to this equation.

[The final query test](../../../security/Proofs/Constructions/FlockTyped/OpeningTerminal.lean)
uses a fixed claim, weight, lane challenges, recovered word and final
word. Its bound assumes the fold condition, exclusion of nearby folds
from the claim, the folded dimensions and weights, and uniform low bits.
[The masked verifier](../../../security/Proofs/Constructions/FlockTyped/OpeningHiddenTerminal.lean)
implies this same test whenever the authenticated rows agree with the
recovery pools. Truncating the first level's extra columns leaves the
last level untouched. The test includes the width of every requested row.

[For a fixed masked prefix](../../../security/Proofs/Constructions/FlockTyped/OpeningTerminalBound.lean),
count a query block once if any continuation passes this test. If there
is a success, use its terminal word. Every other success has the same
word by message order. This avoids assuming that the prover answers
every query. Only the lane counts determine the folded dimensions, so
the extra queries in the first masked level do not change the bound.

[The prefix proof](../../../security/Proofs/Constructions/FlockTyped/OpeningTerminalOrder.lean)
fixes the entire masked opening response before the final queries on
well-shaped runs. With the same batched input and earlier rows, the
weight and claim are then fixed too. Salts and paths can vary.

[The combined bound](../../../security/Proofs/Constructions/FlockTyped/OpeningTerminalPool.lean)
takes any family of successful masked runs sharing that prefix and
one recovery pool per cap. Agreement with those pools forces the earlier
rows to match, because both the earlier positions and their recovered
words match. Thus the final query error is at most
`queriesBound S rad elements.length 1 (lastIndex S.m)` blocks even if
several successful runs share a block. The family can be empty.

### Final queries in a live session

[The session bound](../../../security/Proofs/Constructions/FlockTyped/MaskedTerminalBound.lean)
holds for any prover strategy, for either repetition. Let $N$ be the
number of session draws, $q$ the number of distinct field elements in
the challenge list, $Q$ the number of final query positions and $K$
the number of consistency challenges. Let $B$ be the block bound above.
The number $H$ of session draws with a parsed response and a final
query error satisfies

$$
H q^{Q+K+1} \le N B.
$$

The theorem assumes $22 \le m \le 35$, no duplicate challenge elements,
uniform low bits through the final level's domain size, and a well-shaped
default response for completing partial histories. The root pool is fixed
and each later pool depends only on challenges through its cap.

[The split](../../../security/Proofs/Constructions/FlockTyped/MaskedTerminalDraws.lean)
isolates the final query in the actual draws, preserving multiplicities.
In repetition one this moves the query past the entire second draw
for counting. It does not change what the prover sees. By
[message order](../../../security/Proofs/Constructions/FlockTyped/MaskedTerminalOrder.lean),
the basis, root and pools remain fixed. Later authentication paths can vary.

[Reading backwards from a passing session](../../../security/Proofs/Constructions/FlockTyped/MaskedTerminalLaw.lean),
if row recovery and the fold condition hold, either the final query
error occurs or a nearby table explains the last lane claim. This step
uses the clear equations after the hand-over, so it requires no pad
extraction. The preceding counts cover the earlier levels back to the blinded claim.

[Both repetitions](../../../security/Proofs/Constructions/FlockTyped/MaskedTerminalTrials.lean)
use the same root pool built from the extractor's independent reruns.
Fixing those reruns, applying the bound to each repetition and summing
over reruns gives a rate at most $2B/q^{Q+K+1}$ for nonempty draws.
This does not assume the two repetitions are independent. In particular,
the prover can use everything it learned in the first repetition when
answering the second.
