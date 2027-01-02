# Constructions

| Question | Example |
|---|---|
| What does the local program compute? | [Read a block and multiply](examples/ReadAndMultiply.lean) |
| Which messages does each party see and check? | [Run the two accounting protocols](examples/Accounting.lean) |
| What can we say about other implementations? | [Compare a concrete read circuit with lower bounds](examples/ReadCircuit.lean) |
| Does the protocol still agree under recursion? | [Replay the two protocols](examples/Recursion.lean) |

## Local programs

The [combined example](examples/ReadAndMultiply.lean) connects the decoded block
directly to the right operand of the masked product. For $E=\operatorname{Encode}(\sigma,B)$,
the proof gives the following outputs for the [circuit program](../verity/circuits/README.md).

$$
\left(AB,\ (A+L)(B+R),\ H(s,E)\right).
$$

The caller supplies the masks $L,R$, key $\sigma$, encoding $E$ and challenge $s$.
The proof needs just the equations for the decode and digest programs. In the
worked example $E=\sigma-B$ and $H(s,E)=sE$ for a single row $s$, all modulo $2^{16}$.
This example tests wiring and arithmetic. It assumes no security property of the digest.

| Local computation | What the program proves | Where it meets the protocol |
|---|---|---|
| [Masked product](PearlPlus/Masked.lean) | `product_eq` instantiates `masked_eq` with zero, addition, subtraction and multiplication on 16-bit words. `inner_eq` proves the scan computes each dot product. | `Toy.modular_words` identifies the opened words with the selected tile of both outputs. |
| [Read and rekey](ForcedReads/Respond.lean) | `respond_eq` and `rekey_eq` compose the component equations. `reads_eq` preserves order and repetitions within a snapshot. | `Read.checks_iff` characterizes an opening. In the [XOR example](examples/ReadCircuit.lean), the snapshot theorem identifies each accepted digest with its circuit output when every read is opened. |

Both examples serialize the program, load it with [Core's reader](../verity/circuits/README.md#saving-a-program),
then execute and unroll it. The bit example uses two XOR gates per read (family 1). The modular
example uses family 16 with codes 0 through 3 for zero, addition, subtraction
and multiplication. Tag 0 marks a read, tag 1 a product entry, and tag 2 a read
digest entry.

In the [fixed snapshot](examples/ReadCircuit.lean) with slots `[1,1,0]` the first two
reads share key and encoding wires. Each read has its own challenge. The [shared scan](../verity/circuits/Combinators.lean) holds
one block fixed across a million reads. `buildIndex` locates the last call without
executing the scan. In the [matrix product](Common/MatrixProgram.lean), the same
scan shares the right operand across rows and each row across columns. The
transpose still lists each position of the right operand once.

A program describes one implementation. Counting its word operations or Boolean gates
gives no lower bound on other implementations. Relating either count to memory
traffic requires a hardware model.

## Forced matrix multiplication

[Matrix multiplication](Common/Matmul.lean) takes a dot product and A and B.
[The numerical implementations](../evidence/Constructions/Accounting/Matmul.lean)
derive noise from the challenge and the full operands. A tile selects rows of A and
columns of B together with their original noise factors. It keeps the full inner dimension.

| Calculation | Useful output | Checked values |
|---|---|---|
| D1 | Product after removing low-rank noise | Accumulators at block ends through k |
| NCP, route U | Final accumulator | Accumulators at block ends through 3k |
| Pearl-C FP8 | Checked BF16 word before bias | Noisy product C and corrected word U |
| Pearl-C4 NVFP4 | Application conversion of U with both scales | The same pair C and U |

Choose the arithmetic once and pass both operands explicitly. With
`Constructions.Matmul` open, a Pearl FP8 call reads

    let forcedMatmul := pearlFP8 params instanceId rootB
    let (product, checkpoints) := forcedMatmul challenge A B

The corresponding functions for NVFP4, D1, Route U and the modular example
take their own parameters. Each accepts the challenge, A and B in that order.

    pearlFP4 params instanceId rootB
    d1 params oracle instanceId weightId
    ncp params oracle instanceId weightId
    Toy.modular rootB blind

A is m × k and B is k × n. The caller resolves the operands and IDs. A caller
reading Pearl weights stored by column transposes them here. Two instances can
share B. D1 can use both IDs for weight noise. NCP uses just the weight ID.
The caller must bind the root to B when a claim depends on that commitment.

[The shared graph](../verity/protocols/Composition.lean) places the commitment,
challenge and response. [The typed example](Common/Exchange.lean) runs it with
Core's endpoint runtime. If B is already registered, the prover can commit to A.

    runExchange commit issue (fun c a => forcedMatmul c a B) A coins

`runExchange_eq` gives the three messages and both local results. The prover
keeps the product. Use `mapResponse` inside the calculation to send a digest of the checkpoints.
Sampling and work bounds are separate.

FP8 takes nonempty groups totaling 32 pairs. SM120 NVFP4 takes four blocks of
16 codes with one scale per block. Both use the same calculation after forming
the operands. Output conversion can fail independently of the response.

[The numerical proofs](../../security/Proofs/Constructions/PearlPlus/Matmul.lean)
compare both outputs to the reference models. [Regression cases](../../security/Proofs/Constructions/PearlPlus/MatmulChecks.lean)
exercise hardware-dependent sums, short blocks and failed conversions.
Run `lake build Proofs.Constructions.PearlPlus.MatmulChecks` from `security/Proofs/`.

The [Python reference](../../verity/protocols/accounting/compute/pouw/prover/schemes/__init__.py)
uses the same pair for all five implemented families. Two explain why hashing comes later.
[Pearl-KW](../../verity/protocols/accounting/compute/pouw/prover/schemes/pearl_kw.py) checks
only the noisy product and removes noise for the application.
[Dither](../../verity/protocols/experimental/dither/prover/pouw_scheme.py) checks segment
words and output cells, then commits rows across the call. It has no per-tile digest.

[The standalone example](PearlPlus/MatrixWords.lean) uses arithmetic modulo 2^16.
Its layout takes complete 2 × 2 tiles, omitting any odd final row or column.
Run `bash constructions/check.sh ForcedReads PearlPlus` from `experimental/` to audit
both standalone libraries and exercise direct execution and recursion.

## Reading a construction

Write the computation once. Let the interaction supply each challenge. Prove a local
statement about the values, then show which instances the verifier actually checked.

| Question | [Forced reads](ForcedReads.lean) | [Forced matrix products](PearlPlus.lean) |
|---|---|---|
| What is shared? | The current encoding E of block B | A declared operand and the challenge derived from the first message and roots |
| What changes? | Each read names a block and gets a challenge s | Each call supplies activation rows and selects an operand |
| What does the computation return? | `Scheme.respond` returns the decoded block and H(s, E) | `Scheme.decodedProduct` returns the output and the checked product, or fails |
| What is sent? | The digest, then selected openings | A commitment to digests of the checkpoints, then selected input rows and paths |
| What fixes the order? | `pass_messages_fixed`, including rekeys and pass closes | `ticket_fixed` places the ticket before the sample |
| What follows from acceptance? | `passes_fix_digests` → `Read.Holds.result` | `opened_holds` → `Tile.Holds.result` |

For reads, [the live prover](ForcedReads/Protocol.lean) and [the reference run](ForcedReads/Honest.lean)
use the same event rules. [Completeness](ForcedReads/Complete.lean) has two parts.
Valid widths, samples and addresses ensure the prover finishes and follows the graph.
Every completed honest run passes the verifier. Neither claim prices replay or determines
what an arbitrary prover stored.

Keep sampling outside the calculation. A checked equation applies to the selected item.
A sampling theorem bounds what the selection can miss. A resource theorem needs a model
of the actual computation, including shared work. In particular, verifying a digest alone
does not locate its input on a prover's wires.

### Comparing circuit costs

For each construction, specify the declared function $f$, the [selected outputs, free inputs, timing and agreement domain](../security/README.md#complexity-of-the-declared-function). Bounds apply to any implementation computing those outputs, including one that also computes other values. Import the [declared-function proofs](../security/Proofs/Examples/Transfer/Declared.lean) together or individually.

| Calculation | Declared outputs | What Lean proves |
|---|---|---|
| [Masked reads](../security/Proofs/Examples/Transfer/Reads.lean) | One encoded bit XOR a fresh challenge bit per request | For any fixed selection of $m$ requests covering $n$ distinct bits, passive delivery requires $s+r\ge n$ and $w\ge m$. |
| [Read-only snapshots](../security/README.md#read-only-snapshots) | The chosen addresses and all XOR receipts in one cycle with a shared key | Across uniform snapshots, majority success with $k$ credits requires $k$ saved bits. For one fixed snapshot, the [minimum gate count](../security/README.md#one-fixed-snapshot) depends on its contents and when addresses are chosen. |
| [Logical NAND reads](../security/Proofs/Examples/Transfer/LogicalReads.lean) | One addressed bit NAND its own challenge bit | Exact computation requires one NAND per read even when addresses repeat. |
| [Two masked products](../security/Proofs/Examples/Transfer/TwoMul.lean) | Selected products sharing a masked weight | At fixed operands, each selected product requires two NANDs, one supplying the output. At zero operands both products together cost four NANDs. Two unrestricted bits can supply both after the challenges. |
| [Shared matrix masks](../security/Proofs/Examples/Transfer/RowScale.lean) | Masked checkpoints and the ordinary product | The checkpoint gates alone force at least 95% of the reference gate budget at the stated dimensions. |

The masked read bound assumes one fixed address map and circuit, independent uniform key and challenge bits, and success above one half. The receiver has $s$ retained bits, $r$ delivered bits fixed before the challenges and $w$ one-bit gates. With unit-cost XOR both bounds are tight. Eight reads of one encoded bit can reuse one delivery. Eight distinct bits require eight deliveries with an empty cache. Both cases require eight gates. [Encoding cycles](ForcedReads/Synchronous.lean) determine when the protocol replaces encodings. Counting across cycles requires accounting for carried state.

The two-product bound requires success on at least seven of eight challenges. The large matrix bound fixes the operands and requires agreement on more than a $2^{-64}$ fraction of uniform masks. The gate ratio $\beta$ compares the minimum gate count with a particular implementation of $f$. The [receiver tradeoffs](ForcedReads.lean) retain the separate resource coordinates.

**Connecting the calculation to a run.** The matrix calculation requires fixed wires for the checkpoints. [`Masked.checked`](ForcedReads/Frontier.lean) identifies the full-width XOR response for a valid opening. A short digest gives a different function. The idealized memory theorem counts primitive calls and loaded bits. Converting those calls to gates and certifying physical traffic from synchronous credit remain open.

The [read circuit](../security/Proofs/Examples/Transfer/Reads.lean) and [matrix builder](../security/Proofs/Examples/Transfer/Builder.lean) share the [binary layer](../security/Proofs/Complexity/Layer.lean). The [transfer proofs](../security/Proofs/Transfer/README.md) use properties of these circuits separately.

## Composing with recursion

[Pearl+](PearlPlus/Protocol.lean) uses one [placed graph](../verity/protocols/accounting/compute/Ticket.lean).
The declaration registers B. The first challenge reaches the prover, who chooses
the calls and commits their digests in a ticket. The verifier must receive the
ticket before releasing the sampling challenge.

[Direct execution](PearlPlus/Exchange.lean) projects this graph with two private
verifier inputs. Recursion supplies the same inputs through the verifier's provider.
It removes placement with `expand Placed.body` and assigns widths by reply role.
`projected_eq` identifies the verdict and the full sequence of deliveries, including
where either party stopped, with the graph used in deployed refinement.
[Forced reads](ForcedReads/Protocol.lean) uses `Protocol.live` for direct execution.

[Compare direct, fixed and recursive execution](examples/Recursion.lean) for Pearl+, SPOT and forced reads.
The read example opens one triple per pass. In Pearl+, two samples under the same ticket give valid openings of
4,800 and 5,184 bits. An exact width of 5,184 rejects the shorter one.

Use `expand (implement Protocol.bounded)` to fit variable replies into a fixed slot. A capacity of n bits
takes n + 1 bits on the wire. Prepend zeros, then a one, then the original message.
Decode inside the interaction so later turns and the verifier receive the original bits.
A missing delimiter fails and oversize replies abort. The bounds are public fixture
parameters. Choosing them after seeing a private reply could reveal its length.

The same graph feeds `normalize` and `recurse`. The recursive test supplies a transparent
commitment and an outer verifier that reads every opening. The SPOT tests cover
acceptance, rejection and a missing challenge. For the exact-width Pearl+ graph, the example
derives the native check from Core's `Accepted` and the four messages in the same log.
The bounded runs are executable tests. [Recursion's security conditions](../security/RECURSION.md)
still apply, including alignment for a claim about actual replies. The test provides no privacy.

## The constructions

Each standalone library uses Core and Common. Flock also calls the deployed verifier, so it builds from `security/Proofs`.

Each row: the library, what it implements, its headline, the headline's hypotheses by kind (The entry,
below), and the theorem tying it to the deployed check, in the Mathlib package
(`security/Proofs/Constructions/`). The entry at the top of each `Name.lean` is the place to read; this
table only points. "ONE" is a statement about one execution, "COUNT" a count over executions.

| Library | Implements | Headline | Hypotheses of the headline | Deployed check |
|---|---|---|---|---|
| `Spot` | SPOT, any number of stages, over any base argument | `headline` (COUNT); `stage_calls` (ONE) | the leaf interface `Extracted`, the design's `Coverage`, and checks on the layout (`Refined`, `Ported`, `Tables`); breaks returned, counted by the finders `findBreak` (one run) and `findPairBreak` (pairs of runs) | joined to Flock in `security/Proofs/Constructions/Flock/Spot/` |
| `PearlPlus` | forced matrix products | `headline` (COUNT over both challenges); `point` at 44 draws; `satisfiable` at η = 0 | primitive idealized: the sample, error η (`Within`) | `PearlPlus/Refines.lean` `refines_declared` (any number of passes; break of this run returned), `PearlPlus/RefinesProver.lean` `deployed_sound` and `deployed_count` (any prover of the deployed graph, its runs in scope that return no break) |
| `PoUB` | proof of useful bandwidth | `headline` (COUNT over the attester's coins); `point` with no hypothesis left | primitive idealized: the sampler (`Fair`, proved for the digit sampler and for the deployed one) | `PoUB/RefinesDecoded.lean` `refines_decoded`, `PoUB/RefinesSampler.lean` `samplerFair`, `deployed_headline`; `PoUB/RefinesProver.lean` `bridge`, `PoUB/RefinesPooled.lean` `deployed_point` (any prover of the deployed session), `pooled_count`, `credited_point` |
| `ForcedReads` | forced memory reads with resealing | `headline_rules` (COUNT over every memory and each pass's coins, the verifier crediting from the declared schedule); `point`, `figure_3_05`, `figure_11` its values; `complete` (ONE, completeness at every size); `satisfiable` (its hypotheses hold together) | primitives idealized: the codec (`decodable`) and H, each with its error; hardware bound (`hard`, `work`, `count`); enforced by the protocol: the declared schedule, `expire`; break returned, bounded by the finder's success κ (`findBreak`); no assumption: `writer` | none: a new construction |
| `PoUS` | proof of useful space | `headline_runs` (COUNT over runs of the graph: memories and addresses), through `joins` (ONE) from `headline`, about the devices alone; `point` | primitive idealized: the codec; hardware bound (bits retained, bits obtained before the deadline); break returned, bounded by the finder's success κ (`findBreak`). Not established for the deployed codec: see the entry | `PoUS/Refines.lean` `refines` |
| `Wipe` | the memory attester's wipe | `headline` (COUNT over prior content, secret and coins) | primitives idealized: the labels and the reads' derivation, errors `ε_labels`, `ε_reads`; trust in both attesters (the count read is the device's); hardware bound; break returned: the forgery `findBreak` finds in the run, bounded by the finder's success κ | `Wipe/Refines.lean` `refines` (the uncounted check; converse false) |
| `Network` | network accounting, the period check | `headline` (ONE execution, error 0); `payloads` (a pair of executions); `leak` (COUNT) | trust in the attester (`Attester.Honest`); hardware bound (`Attester.Observes`, `Fits`, `Mediated`); breaks returned by the finders `Attester.findBreak` (a forgery, a rows head signed as a record's digest, or a collision of the rows head) and `HashCollision.between` (the rows' commitment), their success not bounded | `Network/Refines.lean` `refines` (rows form, the rows' commitment any function; converse false), `published_K` |
| `Registration` | the registration log | `head_binds` (ONE pair of logs) | collision returned | `Registration/Refines.lean` `refines_iff` |
| `Policy` | the policy check | `accepts_iff` (ONE); `core` | none (`accepts_iff`); `Security.Registered`, still to be proved (`core`) | `Policy/Refines.lean` `refines_iff` |
| `Flock` | Flock and masked Flock, an argument that one circuit is locally correct against commitments | in `Flock/`: `knowledge_sound_of_setting_play`, `knowledge_sound_of_masked_setting_play` (probability over the verifier's coins, any prover) | checks on the files (`PlanAgrees`, for Flock); break returned: a SHA-512 collision, bounded by the finders' success (`soundError_le_found`, `Masked.knowledgeError_le_found`) | `Flock/Verifier.lean` `plain_decide`; `masked_decide`, in the library |
| `FlockTyped` | Flock and masked Flock again, as ordinary functions on Core's circuit statement | `statement_complete`, `masked_statement_complete` (COUNT over tapes and coins, the honest prover); `Deployed.knowledge_sound_deployed` (COUNT, any prover); `masked_flock_simulation` (PROBABILITY over the prover's tape, an honest verifier); `session_correct`, `masked_session_correct` (ONE) | checks on the table's size, the tape, the statement's ports and the commitment's circuit (`CommitmentCircuit`); the extractor searches every table, so its time is not bounded; primitive idealized, for zero knowledge only: the leaf hash hides its content (`LeafHides`) | `FlockTyped/VerifyEqual.lean` `verifyBytes_iff`; masked, `FlockTyped/MaskedVerifyEqual.lean` `maskedVerifyBytes_iff` |

The following table locates the computation and the resource claim in each library.

| Library | Ordinary computation | Construction and correctness | Response | Handoff |
|---|---|---|---|---|
| `PearlPlus` | `Toy.plain`, the ordinary product | `Scheme.decodedProduct`, exact for the toy scheme (`Toy.denoises`) and bounded on the deployed range (`deployed_within`) | a digest of the checked product, openings of the input rows | `matches_operands` for the input rows, used by `saving_operands`; missing: the product's own words |
| `PoUS` | the payload | `Encoder.memory`; the encoded memory; `Encoder.correct`, where encodings decode | the encoded memory | missing: replies on fixed wires; Core's `Storage.space` reads the replies |
| `PoUB` | none: reads units of the store | `receipts`; one sketch receipt per unit, no useful output | a digest of a sketch, openings of the units' data | missing: the receipt's sketch on the wires before the closing coin |
| `ForcedReads` | a block's data | `Scheme.respond` and `Scheme.rekey`, with their laws on encodings | a digest of the encoding, openings of data, salt and encoding | missing: a right digest puts the encoding on the wires (`Region`) |
| `Network` | none: a check on an attester's report | none | a digest of the link's rows, no opening | not applicable: `payloads` supplies `Pebbling.coverage`'s `payload` |
| `Wipe` | none: a test that memory was erased | the labels | the labels themselves | not applicable: a bound on what survives (`headline`) |
| `Registration` | none: a log and its fold | none | the log itself | not applicable: `RegisteredAtSetup`, given `reads` |
| `Policy` | none: a test of a declared circuit's division | none | the declaration itself | not applicable: the conclusion of `Security.policy`, given `pinned` |
| `Spot` | none: a sampling layer over a base argument | none of its own | commitments, then the base argument | not applicable: the declared trace is locally correct (`Explained.correct`) |
| `Flock` | none: a base argument about a declared circuit | none | a commitment, each round's reply, two proof frames | not applicable: fills SPOT's interface to a base argument (`Instance.argued`) |
| `FlockTyped` | none: a base argument about a declared circuit | none; `session_correct` and `masked_session_correct`, the check accepts the honest session | the table's commitment, each phase's replies, the openings | missing: an efficient extractor. `KnowledgeSoundness` of `flock`, which SPOT's interface to a base argument reads, is proved with an extractor that searches every table (`Deployed.knowledge_sound_deployed`); an efficient list decoder is still to be proved |

Flock and masked Flock are the base arguments; their proofs are in `security/Proofs/Constructions/Flock/`
and their verifier as one dataflow for both is `constructions/Flock/Verifier/`.
`FlockTyped` is the same two arguments written again as ordinary functions on Core's circuit statement, with its
proofs in `security/Proofs/Constructions/FlockTyped/`; it stands beside `Flock` until SPOT reads it, and then
takes its name.

### Flock before and after commitments

[The IOP](FlockTyped/IOP.lean) fixes one codeword before the two
repetitions. At each fold it fixes the next codeword and queries the
previous one. The last query reads the last codeword. The verifier derives
the addresses from its challenges. Only the requested rows enter the
algebra. The prover needs neither a hash function nor a salt tape.

[The Merkle transform](Common/Oracle.lean) works on one table of any row
type. For a table of height `d`, choose a path length `k ≤ d`. Send
the cap of `2^(d-k)` digests and retain the function that answers requests.
The verifier takes an ordered list of addresses and returns the rows or
fails. A repeated address still contributes twice to a weighted sum.

Three equalities explain how the implementations fit together.

| Lean theorem | What stays the same |
| --- | --- |
| `Merkle.query_eq` and [`IOP.accepts_authenticated`](FlockTyped/Compile.lean) | Replacing direct reads by correctly generated openings and the Merkle verifier preserves every IOP decision. A malformed table size or out-of-range address still fails. |
| [`IOP.compile_prove`](FlockTyped/Compile.lean) | For every witness, tape and challenge vector on the default schedule, committing to the prover's tables gives exactly `session`, including the caps, rows, salts and ordered paths. |
| [`TreeProgram.compile_prove`](../../security/Proofs/Constructions/FlockTyped/TreeComplete.lean) | With sufficient salt and the scheduled number of folds, the checked SHA-512 programs finish and give the same response as `IOP.compile`. The challenge values and the number of addresses in each batch may vary. |
| [`IOP.compile_openHidden`](FlockTyped/MaskedCompile.lean) | After blinding, masked openings reuse the plain table computation and compiler. The equality includes the hand-over, caps, salts and paths, even for malformed challenge lengths. |
| [`IOP.compilePads_eq`](FlockTyped/MaskedCompile.lean) | One tree over the pad columns supplies the same root and ordered answers as the masked prover, including repeated queries. |
| [`IOP.compilePads_program`](FlockTyped/MaskedCompile.lean) | Computing both padded rows with one circuit preserves the Merkle root and the entire query function. The program shares its coefficient inputs across evaluation points. |
| [`IOP.compile_proveMasked`](FlockTyped/MaskedIOP.lean) | Compiling the masked prover's private tables gives exactly `maskedSession` for every tape and challenge vector. This covers both repetitions and stops. It makes no claim about the timing of partial messages. |
| [`Plain.flock_eq`](FlockTyped/PlainSession.lean) | Replaying the serialized verifier gives the typed decision for every committed response, including dishonest ones. |

Flock supplies the schedule, salt allocation and wire layout.
[`pathsAt_iff`](FlockTyped/Authentication.lean) reduces its wire check at valid
positions to the generic verifier plus column lengths and row and salt widths.
[`pathsAt_publish`](FlockTyped/Authentication.lean) supplies the opening law used
in the [completeness proof](../../security/Proofs/Constructions/FlockTyped/OpeningAsk.lean).

The optimized prover indexes the leaf inputs once (`Merkle.publish_eq`),
computes one answer per distinct address (`Oracle.gather_eq`), shares the
initial tree ([`session_eq`](FlockTyped/Session.lean)) and consumes each fold
as it is produced (`fuse_rounds`). These preserve the typed messages.
Compressing the paths on the wire or changing when a challenge becomes
available would require a separate argument.

The equalities use no cryptographic assumptions. They do not establish
that an arbitrary sender is bound to a table, that the caps hide anything,
or that the prover runs within a resource bound. The algebraic verifier and
the committed wire verifier have separate specifications, compared end to
end in the tests below.

### Encoding a Flock table

[The encoder](FlockTyped/EncodingProgram.lean) computes a matrix product.
The left matrix contains the public evaluation weights, one row per point.
Each column on the right is one lane of the prover’s table. The dot product
adds terms in increasing order, multiplying the table entry by its weight.
`Encoding.prove_eq` proves that replacing the encoder at every level of
both repetitions preserves the whole IOP transcript.

### Masked row and columns

[Polynomial](FlockTyped/Polynomial.lean) implements `u + β * v` once.
The prover applies it to the padded coefficients to obtain Y. The verifier
uses it on both the batched row and each opened column.

For the pads commitment, `IOP.compilePads` supplies the Merkle compiler
with `Polynomial.table`. The circuit maps a pair of Horner evaluations
over the requested points. The compiler specializes that circuit to two
Horner folds per point. `table_fold` proves equality for every input
without any algebraic laws. `compilePads_program` carries the equality
through the root and every query answer. The `--columns` test compares
the specialized calculation with the deserialized circuit and checks
the column order against the requests on F128 values.

[The row circuit](FlockTyped/InnerProgram.lean) reuses lincheck's dot
product. Only the first k coefficients of Y contribute to the row.
The columns evaluate the entire polynomial, including its padding.
`Polynomial.innerEquations` takes Y and β once for both calculations.
Static wiring selects the low-degree coefficients from the same input
that feeds Horner evaluation. `IOP.checkInner_shared` proves the result
for every Y with at least k coefficients and arbitrary query lists.

[`inner_tau`, `inner_polynomial` and `checkInner_equations`](FlockTyped/MaskedIOP.lean)
identify the circuit outputs with τ, Y and the verifier's complete equation
list. On malformed replies the row reads missing coefficients as zero and
the columns use the paired prefix of requests and answers. The separate
Boolean check still enforces lengths, authentication and nonzero β.

The [masked prover](FlockTyped/MaskedIOP.lean) runs two programs here.
First it computes τ with lincheck’s dot product on the unpadded mask.
After β it maps the same operation used for opened columns over the
padded rows to produce Y. Keeping the programs separate makes the
challenge boundary explicit. [`Arithmetic.collect`](FlockTyped/Arithmetic.lean)
reloads each circuit and reads all its outputs from one evaluation.
Row batching and the verifier use the same function.

The executable verifier uses [`Polynomial.sides_eq`](FlockTyped/Inner.lean).
This Lean compiler rewrite proves equality of the two functions on all
inputs. At the protocol lengths, `runSides` serializes the joint circuit,
reloads it and evaluates it. Other sizes use the original equations so
that a wrong length cannot request a larger circuit. The Boolean check
rejects them. This covers the inner equations of both repetitions.
Authentication and the masked front still use typed functions.

[Row batching](FlockTyped/BatchProgram.lean) uses one scan over the
equations paired with their challenges. Each step shares the challenge g
across the constant and all k coefficients. For each coordinate it adds
the left and right values, then uses the opening's multiply-accumulate
circuit to update the sum by (left + right) * g. The order is exact.
`batchRows_eq` proves that compiling, reloading and running the scan gives
the original affine form even when one list ends early. The length check
remains separate.

### Committing to a table in Circuit.Program

[Three programs](Common/MerkleQueries.lean) work for any fixed row and
digest shapes. The caller supplies the leaf hash, node hash and equality
test. For a table with 2^(c+k) rows the prover sends 2^c digests.

1. `prepare` computes the digests and retains the tree for later requests.
2. `answerProgram` reads a (c+k)-bit address and returns the row and k siblings.
3. `checkProgram` uses the low k bits to order each pair and the high c
   bits to select the expected digest. Only address bits control branches.

[`checkProgram_eq`](Common/MerkleLookup.lean) proves the last step for
any row and path, including incorrect ones. [The tree and path laws](Common/MerkleProgram.lean)
relate the underlying computations to the list definitions.
[`read_after_commit`](Common/MerkleCorrect.lean) composes all three programs.
For any in-range address the returned row equals the original row and
the check passes. The proof uses only correct flag decoding and a comparison
that accepts two equal digests. It covers an empty path and a single root. For any supplied answer,
`check_iff` gives the exact condition for passing when the comparison tests
equality. [`Word64.equal_eq`](Common/Word64.lean) proves that property for
digests of any number of words.

[`send_eq`](Common/MerkleProver.lean) proves equality of the entire cap,
encoded row and ordered sibling path with the list implementation. One
prepared state works for all later addresses. This requires correct leaf
and parent computations and a digest representation that decodes exactly.
[`treeProgram_eq`](../../security/Proofs/Constructions/FlockTyped/TreeProgram.lean)
instantiates these laws for Flock and covers repeated and reordered queries.

[`checkList_iff`](Common/MerkleCorrect.lean) extends this comparison to
variable-length inputs. [`decodeExact`](../verity/protocols/Exact.lean)
converts the cap and sibling lists to fixed ports. `checkListWith` can
reuse a single deserialized circuit for many replies. The [Flock hash
example](../evidence/Constructions/FlockTyped/Hash.lean) checks the byte
widths before packing each row, salt and digest. [`pathsAt_program`](FlockTyped/Authentication.lean)
then gives exactly Flock's batch decision, including empty batches, repeated
addresses and malformed replies. It requires a faithful digest encoding,
correct node hashing and equality, and correct leaf hashing on rows and
salts of the specified widths. The theorem makes no assumption about how
the prover chose the cap or answers. For byte strings the encoding premise
requires restricting digests to their fixed width.

[SHA-512](Common/Sha512.lean) and [HM96](Common/Hm96.lean) use
[64-bit operations](Common/Word64.lean). The SHA-512 program takes whole
64-bit words in big-endian order and pads the message itself.
[`hash_eq`](../../security/Proofs/Constructions/Sha512.lean) proves equality
with the deployed SHA-512 digest for every input of whole words. It covers
the empty message, padding, all 80 rounds and any number of blocks.
[`mask_bit`](../../security/Proofs/Constructions/Hm96.lean) proves the HM96
matrix product for arbitrary keys and salts, including byte order. Bit
`i` is the XOR of `key[i+j] AND salt[j]` over all 1,536 columns. The
comparison with the deployed byte encoding of the entire salted row
still runs on examples.

### One adaptive read as a program

[`Merkle.exchange`](Common/MerkleExchange.lean) takes a program producing
the rows and a program choosing the address. Both may have private inputs.
The verifier also sees the cap when choosing the address. Only the prover
retains the tree. The verifier receives the answer and returns the row
together with a flag. A caller must check that flag before using the row.

* `exchange_read` proves that an honest exchange gives the selected row and
  a positive flag, even when the choice depends on the cap.
* [`exchange_projects` and `exchange_route`](../../security/Proofs/Constructions/MerkleExchange.lean)
  give the placement conditions and the exact communication order.
  First the cap travels to the verifier, then the address to the prover,
  then the selected row and siblings to the verifier. For salted rows the
  salt travels with the row.

For multiple queries Flock keeps the result of `prepare` and reuses it.
The small session test schedules these calls in Lean. The single-read
program demonstrates their composition within one serialized program.

### Which security proofs carry over?

For plain Flock, keep the typed conversation and replace the prover's
computation or the verifier's decision. [Two equivalences](../../security/Proofs/Constructions/FlockTyped/Replay.lean)
connect these changes to the original security games.

* `Plain.complete_iff` gives the same completeness bound for any draws.
  The honest prover now uses the matrix program to encode its tables,
  applies the Merkle compiler and sends exactly the same messages.
  [The deployed completeness proof](../../security/Proofs/Constructions/FlockTyped/StatementCompleteness.lean)
  supplies the bound under its size assumptions.
* `Plain.knowledgeSound_iff` keeps the prover model, transcript parser,
  extractor and error bound fixed. On each rerun a missing response rejects,
  and replay gives the same decision on every other response.
  [The deployed knowledge proof](../../security/Proofs/Constructions/FlockTyped/DeployedKnowledgeSound.lean)
  still counts its three additional events and leaves extraction time unbounded.

### What must the extractor compute?

Fix the prover and the challenges used to rerun it. The reruns give a
partially filled table of rows. The counting proof considers a short list
containing every table whose encoding is close enough to those rows.
[The recovery theorem](../../security/Proofs/Constructions/FlockTyped/SoundSkeleton.lean)
uses this list in two different ways.

* The proof pays for its length when bounding the chance of an error.
* The algorithm must return **one valid opening** whenever a listed table
  satisfies the constraints. It need never enumerate the list. The original
  search for the first satisfying table is a corollary.

This separates a combinatorial bound from the cost of finding a witness.
For an efficient knowledge claim, give one resource-bounded extractor for
the statement family. When proving the bound separately at each statement,
pin the local extractor to that algorithm with
[`KnowledgeSound.uniform_iff`](../security/Proofs/Argument.lean). If the
cost condition allows every answer that ignores the prover, an extractor
could simply choose an existing witness. With the empty error event allowed,
`KnowledgeSound.ignoring_iff` proves that this gives exactly ordinary
soundness on false statements. The deployed exhaustive search has no
running-time guarantee.

Changing the interaction requires a further argument. Each prover against
the new endpoint must induce a prover in the typed conversation, consistently
across reruns. In particular, revealing a challenge early could help a prover
even if the decision on every completed transcript stayed identical.
For masked privacy the analogous obligation concerns the verifier's entire
view. [The typed simulation theorem](../../security/Proofs/Constructions/FlockTyped/ZkSimulation.lean)
assumes leaf hiding and covers an honest verifier.

### When can we replace a commitment by a table?

A separate question is whether we can deduce security of a Merkle compiler
for arbitrary IOPs. The direct transfer above already works for Flock.

Fix the history when the prover sends the cap. Include its state and
everything that has happened so far. Consider **all** continuations still
possible, including different future challenges. Collect the requests and
rows from every batch that passes the opening check.

**One table explains all these reads if and only if every occurrence of
the same address has the same row.** This includes repeated addresses
within a batch. The proof picks the unique observed value at each address
and fills unobserved addresses arbitrarily. Conversely, a table has only
one value at each address. No assumption about how queries are sampled
enters the argument.

Checking one transcript at a time would be too weak. Suppose either of
two challenges asks for row 7. The prover could return one row after
the first challenge and a different row after the second. Each run alone
would fit a table. No single table could have been fixed beforehand.

| What Lean proves | Where |
| --- | --- |
| The exact condition for arbitrary batches with correct lengths and in-range addresses | [`Oracle.binding_iff`](Common/Consistency.lean) |
| The same condition for arbitrary possible Merkle responses under one cap | [`Merkle.table_iff`](Common/Consistency.lean) |
| The condition for Flock’s actual path check, including its row and salt widths | [`paths_table_iff`](FlockTyped/Authentication.lean) |
| Correct rows of the right width at every requested level give the same complete read | [`IOP.read_of_queries`](FlockTyped/Read.lean) |
| When reads agree, replay equals the IOP decision conjoined with both Merkle checks | [`IOP.replay_eq_of_reads`](FlockTyped/Read.lean) |

The last equality holds for arbitrary prover messages on the standard
schedule. It requires a single initial table shared by both repetitions.

[IOP.consistent_iff](../../security/Proofs/Constructions/FlockTyped/OracleReads.lean)
characterizes when a family of authenticated batches admits shared tables.
For each history, level and cap, Core’s `Commitment.Binding` must hold at
each queried address. [Deployed.projected_oracles](../../security/Proofs/Constructions/FlockTyped/ProjectedOracle.lean)
applies this to any chosen set of accepting runs of a fixed bit prover. One
initial table works for both repetitions across that set. Each later table
depends only on the challenges received before its commitment.

[Deployed.projected_oracles_bound](../../security/Proofs/Constructions/FlockTyped/ProjectedBound.lean)
chooses the tables for any finite list of challenges. For each address
and commitment history, let $b$ count ordered pairs of accepting runs
showing different authenticated rows there. Include a run paired with
itself. One choice of tables explains all but at most
$\sum \lfloor\sqrt{b}\rfloor$ well-shaped accepting runs. The proof
chooses a row that the fewest runs contradict at each address.

This is an existence bound. It can be vacuous. Bounding conflicts for a
particular hash and giving an efficient extractor remain separate tasks.
Failed openings yield no rows.

### Flock with serialized sumchecks

[Plain.flock_eq](FlockTyped/PlainSession.lean) proves that replay returns the same decision as
`flock` on **every typed response and challenge vector**. Both repetitions use the same
deserialized [verifier program](FlockTyped/PlainVerifier.lean). Its six output wires carry

* both sides of the zerocheck product equation,
* both sides of the lincheck equation, and
* the lincheck and C values that [ring switch consumes](FlockTyped/PlainFront.lean).

The verifier computes the points, skip weights, coordinate inverses and folded
coefficients from its own challenges. After checking ring switch, it uses two
more [programs](FlockTyped/OpeningVerifier.lean) over the quadratic extension
for the opening rounds and final inner product. Lincheck expects q(1) where
the opening sends q(0). In characteristic two, q(1) = claim + q(0), so
both phases use the same quadratic update. The shape checks still inspect
the original lists even if a scan stops at the shorter list.

`Plain.verifier_eq` gives equality of the decision functions used in the
completeness and extraction games. The statement concerns the verifier's
own serialized programs and the default schedule. It does not address
proof-file parsing, efficiency or when the challenges were sampled.

### One prover across reruns

When each delivery carries a whole message, [`Phase.exchange`](FlockTyped/Channel.lean)
connects an arbitrary Core endpoint to the verifier. The phase determines
when to issue challenges and which replies to read. The verifier parses
the messages actually delivered. A refusal, sending in the wrong direction
or addressing the wrong party can leave a reply missing. After the last
required message, the verifier ignores any further sends.

[The two directions](../../security/Proofs/Constructions/FlockTyped/Channel.lean)
use the same parser.

* `strategy_exchange` fixes one strategy for any endpoint. To recover
  reply k, replay the endpoint with just the preceding challenges.
  The verifier cannot send a later challenge across a missing reply.
* `exchange_peer` installs a turn function as an endpoint and recovers
  exactly the result of its conversation, even when the function refuses.

[`Deployed.endpoint_knowledge_sound`](../../security/Proofs/Constructions/FlockTyped/DeployedEndpoint.lean)
therefore applies to **every fixed whole-message prover endpoint** for
plain Flock. It assumes the deployed statement and parameter bounds,
positive reruns and a fixed-width field codec that round-trips challenges.
The verifier reloads its arithmetic circuits. The proof preserves all four
error terms and the exhaustive extractor, whose running time is unbounded.
It makes no assumption about the prover's compliance with the schedule.

The honest peers use the same turn functions as the proofs.
[`exchange_honest`](../../security/Proofs/Constructions/FlockTyped/HonestLaw.lean)
identifies the result with the plain session on every supported challenge
sequence and tape. The same file proves `exchange_complete_iff` for
the reloaded verifier. For any list of supported tape and challenge
pairs and any error budget, the endpoint run is complete exactly when
the typed session is complete. The list can contain repetitions.

[`exchange_masked`](../../security/Proofs/Constructions/FlockTyped/MaskedHonestLaw.lean)
also accounts for challenge-dependent refusals. A returned message still
has to pass the verifier's checks. `exchange_masked_complete_iff` transfers
the masked conversation's completeness budget to whole-message peers
on the same supported draws, counting every refusal. These reference peers can recompute
the session at each turn. They provide a specification for faster peers.

**What does the masked verifier see when the prover stops?** It keeps
the entire prefix. The typed simulator alone returns `none` in that case.
[`masked_transcript`](../../security/Proofs/Constructions/FlockTyped/MaskedHonestLaw.lean)
identifies the messages delivered in each direction. There are two ways
to [simulate the log](../../security/Proofs/Constructions/FlockTyped/TranscriptSimulation.lean).

* At fixed challenges, find a sequence on which the prover answers and
  which agrees on the draws before each delivered reply. Simulate there,
  truncate the replies and interleave the **original** challenges. This
  preserves the error ε. By `PreservesReplies.of_stop`, it suffices to
  keep all draws strictly before a refusal. Even the challenge that
  triggered it can change in the simulator's input.
* For independent verifier draws, let a public function `repair` choose
  replacement challenges preserving those prefixes. The joint law of
  the original draws and the delivered log has simulation error at most
  ε + Pr[the prover stops on `repair(c)`]. Taking the identity gives
  ε + Pr[stop], even if stopped prefixes reveal the entire witness.

For example, `repairOuter` handles refusal at the first outer challenge.
The prover has sent the cap and the pads root. The verifier has drawn
the link points and the offending challenge. Keep the link points and
replace both repetitions with those of one public sequence that runs
to completion. The stop test ignores the link points, so this removes
that refusal from the error bound.

For any refusal, [`trySuffixes`](../../security/Proofs/Constructions/FlockTyped/TranscriptCompletion.lean)
keeps the draws before the last delivered reply. It tries the original
sequence first, then fills the rest from each public reference sequence.
The error bound charges a run only if every attempt stops. Exhaustive
references would decide whether a live completion with that prefix
exists. Exhaustive search can be expensive, and failure rules out only
this way of simulating the prefix. Finding an efficient replacement
that succeeds on every stopped run remains open.

At the deployed parameters,
[`Deployed.masked_transcript_simulation`](../../security/Proofs/Constructions/FlockTyped/ZkSimulation.lean)
bounds the statistical distance for **both repetitions together** by

    2 · (2^40 + 2 · 2^13) · δ + Pr[every attempted completion stops].

Here δ is the assumed hiding error of a salted leaf. Fix a covered
statement, codecs of the required widths that round-trip, a public list
of reference draws and any independent distribution on supported verifier
draws. One simulator works for every valid opening of that statement.
The view contains the original draws and all whole messages through refusal.
The theorem leaves the simulator's running time unbounded. It excludes
adaptive challenges, timing and partial delivery of one message.

Run `bash evidence/flock/lincheck.sh --channel` for both schedules.
The synthetic replies test transport and parsing only.

### Plain Flock over bits

[The verifier](FlockTyped/BitChannel.lean) reads a reply through its first
complete prefix, up to a public per-reply limit. It then releases the next
challenge one bit at a time. An incomplete frame at the limit rejects.
A refused transfer suspends both endpoints before the transfer. Resumption
preserves the local result and the remaining peer. The verifier stops after
its last required reply. Further sends by the peer are irrelevant to its decision.

[One request](../../security/Proofs/Constructions/FlockTyped/FrontEndpoint.lean)
drives both parties through [Core transmission](../verity/runtime/Transmission.lean).
[The shared framing laws](../../security/Proofs/Constructions/Transmission.lean)
relate each reader to its intended incoming delivery.
[Network.request_runs](../../security/Proofs/Constructions/FlockTyped/FixedPlan.lean)
characterizes grouping by sender. It recovers one receive per reply
exactly when every reply is nonempty and at least one challenge bit
separates successive replies. The first three phases satisfy both conditions.
`frontRequest_projected` proves that the verifier can use the projected
field logs with zero reply values. Constructing the request needs neither
a witness nor intermediate prover evaluations. Grouping the fields before
encoding preserves the bit request by `fragment_receiveRuns`.
The opening uses projected lane
rounds and sample exchanges. The query exchange distinguishes the terminal
level explicitly. The reference transcript proofs still use `Phase` to
describe the schedule.

[The compiled prover](../../security/Proofs/Constructions/FlockTyped/ProjectedSession.lean)
and [projected verifier](../../security/Proofs/Constructions/FlockTyped/BitSound.lean)
use this request differently. The prover needs only the public order and
widths. It computes replies from its opening, tape and the challenge bits
received so far. The verifier supplies the actual challenges and reads each
reply up to the public limit. `projectedVerifier_replay` proves exact replay
for every bit peer, every limit and every typed challenge record.

The [direct IOP](../../security/Proofs/Constructions/FlockTyped/DirectComplete.lean)
has completeness error at most 2⁻¹²² over the challenges alone.
[`IOP.replay_compile`](../../security/Proofs/Constructions/FlockTyped/ReplayTables.lean)
preserves the exact decision for both repetitions, including rejection,
given correctly sized tables, fold counts and sufficient salts.

[Frame sizes](FlockTyped/FrameSizes.lean) depend only on the public
schedule and encoding widths. Fix challenges of the specified lengths.

* [Delivery](../../security/Proofs/Constructions/FlockTyped/Delivery.lean).
  At 22 ≤ m ≤ 35 the honest prover delivers all replies exactly when the
  tape supplies both repetitions and the limit covers the largest frame.
  This holds even for an invalid witness. `projected_traffic` predicts
  every direction and challenge bit through any interruption using the
  request, the widths and whether the tape suffices. It erases prover
  payloads and requires a guard that treats either prover bit alike.
* [Decision](../../security/Proofs/Constructions/FlockTyped/DirectRun.lean).
  `projected_iff_direct` gives the two resource conditions and the direct
  IOP verdict as an exact test for success. At the public limit the
  standalone stream verifier agrees too. The deployed completeness
  proof counts the same failures for every supported salt tape.
* [Arbitrary peers](../../security/Proofs/Constructions/FlockTyped/Budget.lean).
  Every passing reply has the specified size, including delimiters, rows,
  salts and Merkle paths. `projected_budget` proves the maximum is the
  exact threshold for any run that can pass.

**What must the simulator reproduce?** Fix the public statement and one
adaptive auditor. The [joint view](../../security/Proofs/Core/Game/EndpointPrivacy.lean)
retains its prior state, all deliveries and its residual endpoint for every
interruption of one run. Each row gives an equivalent statistical simulation
problem with the same error and one simulator across all supported openings.

| Setting | Record in addition to the auditor's prior state |
| --- | --- |
| Any two endpoints | Delivered reply bits and the number of delivered challenge bits |
| Plain Flock, 22 ≤ m ≤ 35 | Delivered reply bits alone, including a partial final frame |

The initial state and delivered replies determine every interrupted view
exactly when they determine the number of successful challenge transfers
(`replies_determine_iff`). Two provers can both reply with nothing while
only one receives a challenge before stopping. In Flock the prover sends a
nonempty cap first. An insufficient salt tape stops it immediately.
Otherwise [replay](../../security/Proofs/Constructions/FlockTyped/BufferedView.lean)
uses the public request and the widths of live replies. The auditor chooses
its challenges during replay, including after any malformed prefix.

[Whole replies](../../security/Proofs/Constructions/FlockTyped/ProjectedView.lean)
also suffice. `replyView` records each reply offered by the live circuit,
including a final reply the auditor declined to finish reading. The same
public request drives recording and replay. Core proves that splitting
a challenge into bits leaves the replies unchanged (`offered_fragment`)
and replay recovers precisely the delivered bits (`connect_offered`).

The [converse](../../security/Proofs/Constructions/FlockTyped/ViewEquivalence.lean)
at 22 ≤ m ≤ 35 quantifies over **all** adaptive auditors. Core’s
[`buffer`](../security/Proofs/Endpoint/Framing.lean) uses the public reply
widths to finish reading each reply before giving it to the original auditor.
Thus simulating every interruption for every auditor is equivalent to simulating
the same view **jointly** with all offered replies, at the same statistical
error. For a single auditor this can fail. An auditor that reads one bit of
a two-bit reply cannot reconstruct the second bit (`unread_suffix`).

For a challenge vector fixed by the auditor's initial state, `fixed_log`
replays every delivery from a single circuit evaluation if the bits the
auditor sends form a prefix of that vector. The auditor may decide to stop
after inspecting any reply. In `fixed_private` the total statistical error
is bounded by the fixed-vector simulation error plus the probability of an
exceptional state and the bound on deviations in the remaining states.
Choosing the vector efficiently and bounding deviations need their own
arguments. A commitment by itself does not give the simulator that vector.

The [live masked prover](../../security/Proofs/Constructions/FlockTyped/SessionPrivacy.lean)
uses Core's `answerTo` on `Network.maskedRequest`. For each reply it reads the
challenge prefix, checks for refusal, and compiles the masked IOP tables
into Merkle commitments and openings. `maskedBits_eq` proves equality with
the reference endpoint before choosing a verifier. `maskedProgramReply_request`
proves that every completion of the received prefix gives the same next
reply or refusal. Plain and masked Flock use the same [Core replay theorem](../security/Proofs/Transmission.lean)
to reproduce exactly the bits delivered before an interruption.

[Adaptive privacy](../../security/Proofs/Constructions/FlockTyped/AdaptivePrivacy.lean).
For each public statement and verifier state, choose K candidate challenge
tapes. Assign each possible sequence of delivered challenge bits to one
candidate. Even a prefix common to every tape gets just one index. Let η
bound the chance that the assigned tape fails to extend that sequence,
for every valid opening and prior state.

`maskedSimulator` samples the prior state once. Each trial picks a uniform
index, simulates that tape with fresh randomness, and uses Core’s `next?`
to check the resulting deliveries against the original verifier. It keeps
the log only if the verifier agrees and the log selects that index.
After n unsuccessful trials it uses an empty log. It replays one retained
log for every interruption, including partial replies and refusals.
A pending challenge comes from the original verifier.

For fixed-tape error ε, [bounded retry](../../security/Proofs/Core/Game/Retry.lean)
gives `adaptive_simulation` the bound **(1 − 1/K)ⁿ + η + Kε**.
A covered real log has exactly one successful guess. This accounts for
the geometric tail and charges the uncovered probability only once.

* With one tape and one trial, `masked_interruptions_simulation` gives η + ε.
  A verifier that fixes its challenges but stops adaptively has η = 0.
* With two possible tapes, a verifier may choose between them after a reply.
  If the selected tape always extends the delivered bits, the error is at most 2⁻ⁿ + 2ε.
* For any bit verifier, `all_paths_simulation` uses all 2ᵐ tapes of the public
  width m. Zero extension gives η = 0. Both the trial count needed for a small
  tail and the error multiplier can be exponential.

`masked_simulated` supplies Core’s `Simulated` across all supported openings.
It assumes HM96 hiding, 25 ≤ `least` ≤ 35, `blockLog C s + 3 ≤ least`,
and explicit cost and error bounds. ε is the larger of the prefix and
full-log errors. Efficient simulation for unrestricted verifiers remains open.
The live endpoints and simulator run without `Phase` or `Move`. The reference
transcript still uses them. Equivalence to a single projected masked
circuit remains separate.

[Learning the challenges](../../security/Proofs/Constructions/FlockTyped/LearnChallenges.lean).
A verifier can keep its challenge tape secret and decide after each bit
whether to stop. `probeSimulator` starts n independent dummy sessions from
the same verifier state. It keeps the longest delivered challenge prefix,
fills the rest with zeros and runs the fixed-tape simulator once.
Only this last simulation supplies the observed view.

Draw a verifier state t once from its prior. At that state let b(t) be the
chance a dummy run delivers fewer challenge bits than the maximum possible
on dummy runs. Let ρ(t) be the chance two independent runs disagree on a
challenge bit both delivered. Stopping early alone is consistent.
With prefix error α and fixed-tape error ε, `probe_simulated` gives

**Eₜ[min(1/(n+1), b(t)ⁿ) + nρ(t)] + α + ε**.

* A fresh dummy run can defeat the prediction by being strictly longer
  than all n probes, or by disagreeing with one of them. By symmetry
  the chance of a strict record is at most 1/(n+1). A record also requires
  all n probes to miss the maximum, which has probability b(t)ⁿ.
  A union bound gives nρ(t) for the second event.
* For each fixed prediction, agreement can be tested before the final
  openings. `challenge_agreement_close` transfers that event from the
  dummy to any supported opening at cost α. This cost is paid once.
* Simulating the fixed tape costs ε. `probe_simulation` also accepts
  the exact public miss probability instead of the two-run bound.

The cost premise includes restarting the verifier at the same state.
If each delivered challenge bit has a checked opening to a receipt fixed
before either run, `challengeConflict_le` bounds disagreement by the
probability that `openingPair` returns two valid openings to different
bits at the same slot. It scans the shared prefix and returns the first
difference. Perfect binding gives ρ(t) = 0 (`openingRisk_zero`).
Computational binding must cover the two runs and certificate recovery.

[`checkChallenges`](../verity/protocols/proof/Challenges.lean) implements
an optional bit protocol. A zero requests one reply bit. A one introduces
a challenge bit and a fixed-width opening. The receiver reads the request
before consulting the prover, even after the prover finishes. An invalid
or partial opening contributes its delivered bits to the wire log and no
challenge to the prover. A request in the wrong direction ends the exchange.

`openChallenges` sends the honest verifier’s challenges with their openings. With valid fixed-width openings,
[`checkedMasked_verdict`](../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
preserves its decision for every inner prover, including refusals.
`checkedMasked_complete` therefore keeps the same completeness error on
uniform challenge tapes. The verifier returns locally. This uses Flock's
proof that success requires a final input and assumes neither hiding nor
binding.

An arbitrary wire prover may choose its replies using the opening bits.
`verifyCheckedMasked_run` recovers its actual verdict from the recorded
replies, including truncated frames. With independent perfectly hiding
bit commitments, `checkedMasked_knowledge_sound` transfers the soundness
component of `maskedTape_knowledge_sound` at prover result type `Unit`.

* The prover sees the entire vector of receipts up front. Equal receipt
  laws give a [permutation](../../security/Proofs/Constructions/EndpointCommitment.lean)
  of the finite randomizers at each slot. This keeps the receipt fixed
  when the challenge changes.
* Use one uniform base draw across the main execution and all reruns.
  Apply each slot's permutation according to its challenge bit.
  Conditional on any fixed main tape, the resulting randomizers still have
  the honest uniform product law (`rerandomize_uniform`).
* With the base draw fixed, each opening depends only on the current
  challenge prefix. One `unframeMasked` endpoint therefore reproduces
  the actual replies on every tape. The extractor keeps the same decoder,
  challenge sequence and error bound for that inner prover.

This is a correlated rerun experiment. The seed generator needs access to
the shared randomness. Neither finding the permutations nor decoding the
replies has a time bound. The theorem gives no guarantee for independently
resampled receipts on each rerun.

[`checkChallenges_log`](../../security/Proofs/Constructions/EndpointWire.lean) reconstructs the exact wire log from checked deliveries against
an arbitrary bit endpoint. `checked_simulation` charges `openingRisk` in
place of ρ(t), including all interruptions. Receipts are fixed in the
prior. Correct openings exclude simultaneous perfect hiding and perfect
binding (`binding_not_perfectly_hiding`). To use perfect hiding for
extraction, bound the two-run event computationally for the verifier class
in question. No concrete commitment or time bound is supplied here.

The bounded probe simulator pays for rare maxima. For example, 128
probes give a record term at most 2⁻¹²⁸ if each state reaches its maximum
at least half the time. Averaging b before taking the power would be unsound.

`checked_retry_simulation` removes this dependence on the maximum.
For m challenge bits, k retries and any positive finite τ, its error is

**2⁻ᵏ + (m + 1)(2ε + α + τ) + Eₜ[openingRisk(t)] / τ**.

Sample one dummy run. On each fresh fair draw, either simulate on a
completion of its delivered prefix and keep an exact match, or run the
dummy again and spend one retry if the length matches. Ignore other
draws. After k spent retries return a fixed fallback. All runs restart
from the same verifier state. The threshold τ is used only in the proof.
Lengths of probability below τ cost at most τ each. At other lengths,
disagreement implies two different valid openings at one slot.

[`Race.expected_draws`](../../security/Proofs/Core/Game/Retry.lean) bounds
the mean number of draws after the initial sample by 2k(m + 1).
This allows unbounded individual waits. It gives neither a worst-case
runtime nor a cost bound for the fixed-tape simulator.

Plain Flock supplies no simulator here. `argument_bits_simulated` requires
one for the delivered bits, with a budget that covers replay and a comparison
preserved by replay. Timing and resource use are outside the observation.

`projectedVerifier_schedule` equates a positive result in the extraction
experiment with reaching a positive verifier return under some Core schedule.
No scheduling or delivery policy can create an additional positive result.
Completeness assumes that enabled transfers can proceed.
[delivered_knowledge_sound](../../security/Proofs/Constructions/FlockTyped/ProjectedView.lean)
gives the extractor just the challenges and the sender and value of each
delivered bit. Core replay recovers the verifier’s frames. This preserves
the error terms and seed restriction. Extraction time remains unbounded.

[`proverBits_knowledge_sound`](../../security/Proofs/Constructions/FlockTyped/ProverBits.lean)
needs only the challenges and the prover bits actually delivered, even if
the peer stops inside a reply. There are no sender labels, lengths or
completion flags supplied separately. The receiver replays its own sends.
[`lastInput_iff`](../security/Proofs/Endpoint/Input.lean)
characterizes when this works. A successful exchange may be empty or
finish with a receive. Otherwise a refused final send and a silently
received one give identical inputs. Flock ends with a nonempty reply.

[Standalone verification](../../security/Proofs/Constructions/FlockTyped/StreamVerifier.lean)
uses the same public sizes. `verifyStream` checks the total length, cuts
the bits once with `List.splitExact` and checks the resulting messages,
including their internal length fields. [The generic theorem](../../security/Proofs/Constructions/FlockTyped/FixedReplay.lean)
requires public lengths only on passing responses. It relates final verdicts.
The live endpoint still decides when to release each challenge.
[Completeness and knowledge soundness](../../security/Proofs/Constructions/FlockTyped/StreamSecurity.lean)
apply to this same check on the bits actually delivered by a peer.
A file assembled after seeing the challenges cannot establish their order
relative to the replies.

[The executable verifier](../../security/Proofs/Constructions/FlockTyped/RawTape.lean)
uses an ordinary list of random bits. `tapeVerifier` checks its length before
the first transfer and supplies one bit at each send. `verifyTape` replays
the private record of that tape and the delivered prover bits.
[The prefix proof](../../security/Proofs/Constructions/FlockTyped/TapePrefix.lean)
covers every peer, including a peer that stops partway through a challenge.
[The security proofs](../../security/Proofs/Constructions/FlockTyped/TapeSecurity.lean)
give uniformity of the next challenge bits, completeness and knowledge
soundness. The extractor makes exactly the listed reruns in order.
Its local search is unbounded.

[The masked verifier](../../security/Proofs/Constructions/FlockTyped/MaskedTapeVerifier.lean)
uses `maskedTapeVerifier` online. To replay, `verifyMaskedTape` supplies
the received bits to that same endpoint. A malformed verifier tape rejects
before any transfer. At each interruption the endpoint up to that point
depends only on the challenge bits already released. A positive verdict
requires delivery of the entire tape.
[`masked_verifier_tapes`](../../security/Proofs/Constructions/FlockTyped/MaskedChallengeTape.lean)
proves that independent uniform bit strings give the specified challenges
for the main execution and all reruns.
[`maskedTape_complete` and `maskedTape_knowledge_sound`](../../security/Proofs/Constructions/FlockTyped/MaskedTapeSecurity.lean)
preserve the masked bounds and assumptions below. Uniform challenges are
a premise of these two results. Privacy against an auditor choosing its
own challenges is a separate question.

[The reduction](../../security/Proofs/Constructions/FlockTyped/BitChannel.lean)
turns any bit peer into one whole-message peer, fixed before the challenges.
It retains the residual peer after each exchange. A refusal during a challenge
leaves at least one reply missing because the session ends with a prover send.

* [Decision and knowledge](../../security/Proofs/Constructions/FlockTyped/BitSound.lean).
  The live verifier uses its own challenges directly. `checkBits_wire`
  proves agreement with the standalone reader on supported challenges
  for arbitrary replies. `projected_knowledge_sound` applies Core’s
  [execution theorem](../security/Proofs/Argument.lean) to those replies
  and keeps all four error terms.
  The extractor parses its own reruns. No framing assumption constrains the peer.
* [Masked completeness](../../security/Proofs/Constructions/FlockTyped/MaskedBitHonest.lean).
  `projectedMasked_complete` runs `maskedBits` against `projectedMaskedVerifier`.
  For 25 ≤ `least` ≤ 35 and `blockLog C s + 4 ≤ least`, the fraction of
  failing draws is at most $2^{-122} + 4m/2^{128}$ under uniform challenges
  and any nonempty list of prover windows. The public limit must cover each
  individual honest reply. `exists_masked_limit` proves that one such limit
  works across all openings and all prover windows. Even though the opening
  has an unbounded index, the prover sees it through a finite Boolean table.
  Computing a practical limit from the statement remains open.
* [Masked knowledge](../../security/Proofs/Constructions/FlockTyped/RecordedKnowledge.lean).
  `projectedMasked_knowledge_sound` applies to any bit prover at a fixed
  frame budget for 25 ≤ `m` ≤ 35. One message prover represents that
  prover for every supported challenge, including all extractor reruns.
  [`maskedProverBits_knowledge_sound`](../../security/Proofs/Constructions/FlockTyped/MaskedProverBits.lean)
  gives the extractor just the challenge vector and the prover bits received
  on each rerun. Core replay recovers the frames even if the peer stops
  inside a reply. `projectedMaskedVerifier_schedule` equates a positive replay
  with reaching a positive verdict under some Core delivery schedule.
  Replay rejects trailing input. Bits the peer offers after the verifier
  has stopped are never delivered.
  The [probability bound](../../security/Proofs/Constructions/FlockTyped/RecordedProbability.lean)
  splits the error into $2^{-96}$, the public `missingRate` and the sum of
  `collisionRates`. For uniform verifier tapes, `recordedWithin.of_collision_bound`
  bounds the last term by $(3 + 2(L-1))\kappa$ if each experiment succeeds
  with probability at most $\kappa$. The three initial terms cover the pad
  columns, the seal and the first word. Each of the two repetitions contributes
  one term per later level. The endpoint supplies `IsRowCollisionRate` for
  these later levels. The bound assumes at most $2^{10}$ regions and positive
  comparison counts. It supplies no SHA-512 budget or extractor time bound.
* [Plain execution](../../security/Proofs/Constructions/FlockTyped/BitHonest.lean).
  `honest_bit_log` derives every transfer from the projected request and
  the actual replies, including a partial oversized frame. After erasing
  prover payloads, `honest_public_log` proves independence of the witness
  and tape contents for fixed tape length, even outside the deployed size range.
* [Masked execution](../../security/Proofs/Constructions/FlockTyped/MaskedBitHonest.lean).
  For each well-formed challenge vector, `projectedMaskedReplies_iff`
  proves that the receiver obtains the complete compiled response exactly
  when the public stopping rule permits it and every frame fits.
  A refusal omits the final opening, whose encoding always includes a
  delimiter. Even an empty list of queries takes at least one bit.

The reply format determines the checks.
[`session_frames` and `masked_session_frames`](../../security/Proofs/Constructions/FlockTyped/SessionChecks.lean)
prove that the checks implement the reference receivers. Both verifiers
use the checks derived from their formats. The public sizes determine
the plain buffer budget. They do not decide where a reply ends.
[`Format.Framed.budget`](../../security/Proofs/Constructions/FlockTyped/Framing.lean)
applies even to adaptive requests and arbitrary peers. A completed exchange
at a larger budget completes with the same replies at a smaller budget
exactly when every delivered reply fits.
[`projectedMaskedVerifier_eq`](../../security/Proofs/Constructions/FlockTyped/WireMaskedReplay.lean)
proves equality of verifier endpoints for every per-reply budget and fitting
challenge vector. This includes interruptions and malformed input. It does
not establish that a particular budget suffices for honest replies.

For each reply the verifier uses one Boolean circuit at the public limit.
It runs that circuit on each prefix, including the empty prefix.
[The framing proof](../../security/Proofs/Constructions/FlockTyped/Framing.lean)
identifies the entire receiving endpoint with the reference parser. Thus both
release challenges at the same point, even when the peer later stalls.
The endpoint driver and final typed decoding still run in Lean. Rechecking
every prefix is expensive for large limits.

### Messages split across deliveries

Core’s [`KnowledgeSound.replay`](../security/Proofs/Argument.lean)
transfers the extractor from a conversation to a fixed endpoint when the
transcripts agree on the challenges used in the experiment. This includes
every rerun. The proof of agreement can use
[`Records.replay`](../../security/Proofs/Constructions/FlockTyped/Network.lean)
even when a turn spans several deliveries.

Every completed reply must be readable before the next challenge,
independently of any later sends. `Records.grouped_run` proves this for one
delivery per message. For a message split into a variable number of ports,
`packets_framed` reduces the proof to decoding each complete reply from
the corresponding prefix of ports. The reader can reject malformed replies. If the prover
cannot produce the next reply, the conversation also records it as missing.
Blocking a ready send externally requires separate treatment.

Both modes use Core’s [`QueriesSeed`](../security/Definitions/Argument.lean).
The extractor queries each challenge in the supplied list once, in order,
including duplicates. Given the verifier’s challenges, the received bits
determine its optional replies even if delivery stops early. Both requests
end with an opening and [every frame reader rejects empty input](../../security/Proofs/Constructions/FlockTyped/LastReply.lean).
This replay works for every typed challenge, including lists of the wrong
length. The extractor needs no frame boundaries or completion flag.
`KnowledgeSound.encodeChallenges` transports the guarantee to challenge
tapes, where decoding need only work on supported draws.
The query count gives no bound on local work. See
[the precise limitation](FlockTyped/INTERFACE.md#extractor-queries)
and `KnowledgeSound.queriesSeed_iff_sound`.

In plain Flock the verifier and all reruns draw from `sessions points coins`.
Each pair counted in the error bound also comes from this list, even when
we filter pairs by a common prefix. Consequently `withinBound_onSupport`
proves that all four error terms survive replay.

`Deployed.replay_knowledge_sound` exposes this more general result for
the reloaded verifier. For a circuit that sends a reply over several
ports, the remaining implementation obligation is to prove the replay
equality, for instance with `Records.replay` on each supported session.
The whole-message theorem alone says nothing about partial deliveries.

**What do files add to the typed check?**
[`Deployed.bytesAccept_iff`](../../security/Proofs/Constructions/FlockTyped/BytesKnowledgeSound.lean)
separates two requirements on a run.

1. Its challenges and response can be written as a record and two proof
   files that decode to this run and pass [`fileChecks`](../../security/Proofs/Constructions/FlockTyped/Verify.lean).
   These tests include round framing, proof hashes and agreement on the cap.
2. The typed verifier accepts that response to those challenges.

For particular files, `verify_decoded_iff` gives the same test once decoding
succeeds. Thus preserving every successful honest run requires proving
the first condition on those runs. Soundness needs only the second
condition on runs accepted from files.

For [`Deployed.endpoint_bytes_knowledge_sound`](../../security/Proofs/Constructions/FlockTyped/BytesKnowledgeSound.lean),
the files must pass the deployed verifier and decode to the challenges
and response of the same whole-message exchange. This stronger check
preserves the extractor, its dependence on the rerun seed and all four
error terms. The field codec must round-trip at the stated width.
The theorem does not construct files for an honest run or establish
that a particular network transport records such an exchange.

For a stream of bits, [`Records.bits`](../../security/Proofs/Constructions/FlockTyped/FieldDelivery.lean)
uses one public list of reply lengths across all reruns. Consecutive replies
may have different widths or be empty. The bits can encode fields, digests,
paths or malformed values. The usual parser determines the result.
`Records.short` covers a missing reply. Take the execution prefix ending just
before that reply. If all bits the prover can still send without another
challenge fall short of the required width, replay returns `none`. This test
distinguishes missing bits from a temporary delivery pause. Both results
assume the indicated order of deliveries and correctly sized challenges.

For variable lengths, [`Records.phase`](../../security/Proofs/Constructions/FlockTyped/PhaseDelivery.lean)
derives the boundaries from the phase itself. Each send already has a
reader. Its round-trip law says that parsing a value leaves any subsequent
bits untouched. Apply these readers in order, retaining the bits each
consumed. This works for lists whose lengths are encoded in the message
and for adjacent sends with no intervening challenge. The phase determines
the reader before the prover or challenges are chosen.

This theorem assumes an execution delivering the bits of a well-shaped
response in turn order with fitting challenges. The response may be false.
The format hypotheses are `sessionPhase_backs` and `maskedSessionPhase_backs`
with round-tripping field and digest codecs.

`Records.encoded` also covers a message delivered in larger units.
The parser sees the concatenation of their encodings. The execution
still delivers each unit atomically. The encoding must preserve
concatenation and recover the reply bits on this run.

For arbitrary raw replies, `Records.parsed` checks only that each reader
consumes its entire message. [PrefixRead](../../security/Proofs/Constructions/FlockTyped/PrefixRead.lean)
proves that appending bits cannot change a successful read, for every
reply format in both sessions. This includes encodings the honest prover
never emits. The challenge widths still have to match the schedule.

[Records.session and Records.sessionStopped](../../security/Proofs/Constructions/FlockTyped/SessionDelivery.lean)
give the two cases for a whole plain session. Only the challenge codec
has to round-trip on every field element. For each complete reply the
reader must consume the observed bits exactly, and encoding the delivered
values must recover those bits. In the stopped case the next reader must
fail on the delivered fragment followed by every value the prover can
still send without a new challenge. A partial delivery alone is insufficient.
Both cases require the actual execution log to follow the schedule.

For a projected `Circuit.Program`, [`Records.projected` and
`Records.projectedStopped`](../../security/Proofs/Constructions/FlockTyped/ProjectedDelivery.lean)
derive the execution log from the circuit's delivery plan. Fix the prover's
local inputs across challenges. Show that the plan matches the phase's
packets for each challenge, with each completed reply parsed exactly.
If the circuit finishes during a reply, the reader need only fail on the
delivered fragment. Core proves that the endpoint has finished, so it has
no pending sends. A temporary interruption still needs the residual check
above.

[`front_trace`](../../security/Proofs/Constructions/FlockTyped/FieldDelivery.lean)
proves that the [field deliveries](FlockTyped/FieldMessages.lean) of zerocheck,
lincheck and ring switch give exactly the messages and challenges of
`frontPhase`. It applies to every response and challenge at any positive
fixed field width for which decoding inverts encoding. In particular, the last
two zerocheck fields and the first two lincheck challenges meet at the right
boundary. Reply lengths depend only on public constraints.

[`frontPlan_framed`](../../security/Proofs/Constructions/FlockTyped/FrontDelivery.lean)
applies this result to the three circuit programs. For a field and any fixed
challenges, concatenate the programs’ delivery plans and read the prover’s
replies at the public lengths. The messages and draws agree with `honestFront`
and `frontPhase`. The verifier can use different local evaluations, claims and
a different row fold. Its local checks may then give a different verdict.

The proof uses three delivery laws in protocol order.

1. [Zerocheck](../../security/Proofs/Constructions/FlockTyped/ZeroDelivery.lean)
   delivers the outer point, which may be empty, then two rows of 64 fields.
   Each round sends two fields before the challenge. A final pair closes the phase.
2. [Lincheck](../../security/Proofs/Constructions/FlockTyped/LincheckProgram.lean)
   delivers two batching challenges, the rounds and a row of 64 fields before
   the closing challenge.
3. [Ring switch](../../security/Proofs/Constructions/FlockTyped/SwitchDelivery.lean)
   sends 128 slices per claim before receiving its seven challenges. The batch
   follows the last claim.

Each program projects for every public size. The composition uses the typed
prover’s intermediate values to initialize each program. The separate
`projected_knowledge_sound` theorem applies to the connected bit verifier
and arbitrary prover endpoints across reruns. A single closed circuit
for the whole session, including all framing, is still outside this proof.

### Flock end to end

From `experimental/`, run `bash evidence/flock/lincheck.sh` with one option.

| Option | What runs |
| --- | --- |
| `--proofs-only` | Build and audit the arithmetic, projection and replay proofs without Mathlib. |
| `--opening` | Use the typed front and project the opening exchanges for both repetitions. |
| `--receivers` | [Replay interrupted deliveries](../evidence/Constructions/FlockTyped/Receivers.lean) and check challenge tapes, malformed lengths, refusals and adaptive stops. |
| `--queries` | Project a serialized four-row exchange. Use an additive test hash and choose each address from the received root and a verifier bit. Refuse and resume every delivery. |
| `--hash` | Run `--opening` with serialized encoding, SHA-512, HM96, tree construction, queries and checks. Replay the resulting messages. |
| `--plain` | Include `--hash` and project all four phases on a 2,048-bit table and compare both repetitions to the IOP and its Merkle compilation. |
| `--full` | Encode a [seven-gate statement](FlockTyped/Example/Toy.lean) with two ports, compare direct IOP reads, compiled replay and the fused prover on 2²² bits using the deployed schedule. |
| `--columns` | Serialize, reload, unroll and execute the [Horner circuit](FlockTyped/Polynomial.lean) on empty, constant and padded rows. Check both pad columns together at zero, one and three points, including an out-of-order repeat. Check the masked polynomial and detect a changed opening at a repeated point. |
| `--inner` | Run the compiled inner verifier at m = 25 with synthetic hashes and natural numbers. Check all 169 equations and four malformed lengths. |
| `--pad-paths` | Check four pad openings from the m = 25 layout against a reloaded HM96 and SHA-512 circuit. Include a repeated address and reject changed salts, malformed widths and an out-of-range address. |
| `--masked` | Run the typed masked table prover, compile the commitments and verify both repetitions on the seven-gate example at 2²² bits. This size is below the completeness theorem's range. |
| `--masked-circuit` | Use the same messages as `--masked` and interpret each reloaded Merkle path program. This is a slow diagnostic. |
| `--masked-large` | Run the same masked example at 2²⁵ bits with 1,536-bit salts. |

The masked examples use the deployed field and hash functions, a toy port commitment
and deterministic test inputs. They encode the [session messages](FlockTyped/INTERFACE.md),
reject two malformed first replies and decode the complete transcript. The phases run locally.

[The decision theorems](../../security/Proofs/Constructions/FlockTyped/PathProgram.lean)
cover all challenge bits and all lists of reply messages. `masked_decision`
uses the circuit check for every Merkle path. `native_decision` uses the
deployed hash implementation. Both agree with the mathematical verifier,
including on decoding failure. [The leaf proof](../../security/Proofs/Constructions/FlockTyped/MerkleHash.lean)
relates HM96's matrix calculation to the deployed lookup tables. No hash
security assumption is required for functional agreement.

These results concern the live message format. The native test harness,
its cache of deserialized programs and deployed proof files have separate
interfaces. The scalar τ commitment uses the same HM96 circuit with one padded SHA block.
Every list, including nested lists, uses the same [Boolean circuit](FlockTyped/Frame.lean)
to decode its unary length, detect missing delimiters and align the remaining
message. Fixed-width reads use a circuit that shifts the data and its delivery
mask together. Lean still coordinates nested reads, interprets field values
and handles byte framing.
See the [security guarantees and assumptions](FlockTyped/INTERFACE.md#what-the-verifier-guarantees)
for the live interface.

The [small example](../evidence/Constructions/FlockTyped/Run.lean) serializes,
loads, executes, unrolls and projects the arithmetic. Each of 1,526 F128
deliveries and 34 extension-field deliveries is compared against the typed
protocol, refused once and resumed. Only completed deliveries enter
the [stream reader](FlockTyped/BitChannel.lean). It concatenates the encoded
prover fields and recovers each boundary from the reply formats. Adjacent
replies and zero-width challenges need no separators.
[`frontPlan_readStream`](../../security/Proofs/Constructions/FlockTyped/FrontDelivery.lean)
proves that the three projected plans together recover the typed response
and that a trailing bit in the supplied buffer causes rejection. The live
endpoint stops at the last reply, so later sends never enter this buffer.

The opening starts from the resulting claims. Each projected fold supplies
the next table to the matrix encoder. The same transcript goes to the direct
reader and both Merkle implementations. The ordinary prover supplies test
expectations only in `--plain`. An extension element is one atomic delivery. The test changes the cap, sibling, salt, claim, lane count, path
length, salt length, level count and final word separately and requires
each changed response to fail.

The [opening prover](FlockTyped/OpeningProgram.lean) uses the same two-table
fold as lincheck. `Lanes.prove_eq` identifies its response with the typed
opening for any schedule. The [delivery proofs](../../security/Proofs/Constructions/FlockTyped/OpeningDelivery.lean)
show that a fold receives one challenge for the entire table and a reply
sends only its two coefficients. Core's `Program.delivered_prefix` covers
interruptions in either exchange.

The small test also rejects a truncated codeword and missing queried lanes.
The shared batch test covers repeated and out-of-order requests, an empty
batch, wrong addresses, altered rows and paths, and caps at every depth
of a four-leaf tree.

Both examples use deterministic draws and the deployed salted row hash.
The small test uses five and three queries on two levels and carries no
security bound. The [full example](../../security/Proofs/Constructions/FlockTyped/Example/Run.lean)
uses a toy port commitment and the reference hash functions. The small
test still uses Lean for the public basis, byte packing, level transitions and orchestration. The
hash programs and arithmetic programs have separate wire types. Neither run reads a
deployed proof file.

### Plain Flock through the opening claim

Run `bash evidence/flock/lincheck.sh --front` from `experimental/`. The
[example](../evidence/Constructions/FlockTyped/Run.lean) starts with a two-block
witness and distinct sparse matrices. It serializes each field program, reads it
back, executes and unrolls it, then runs the projected peers for each exchange.
The next phase takes its inputs from those peers. The typed protocol supplies
independent expected messages and results.

| Phase | Prover sends | Verifier sends | Fields in the example |
| --- | --- | --- | ---: |
| [Zerocheck](FlockTyped/ZerocheckSession.lean) | Two rows of 64, two values per round, then a and b | Outer coordinates, z, then one challenge per round | 137 |
| [Lincheck](FlockTyped/LincheckSession.lean) | Two values per round, then a row of 64 | α, β, one challenge per round, then the last point | 70 |
| [Ring switch](FlockTyped/RingSwitchProgram.lean) | 128 slices per claim | Seven coordinates after each claim, then all batch weights | 272 |

The example refuses and resumes each of the 479 field deliveries. It checks
the sender, recipient, value and order, both sumcheck equations, both slice
equations, and the batched total and basis passed to the opening. All outer
coordinates in this small instance are pinned. A separate test delivers the
first unpinned coordinate. A field delivery is atomic. The tests do not model
partial byte strings, wall-clock timing or an adversarial scheduler.

**Zerocheck.** Before any draw, the prover reads A·z, B·z and z as bit tables.
At each public skip node the [same local program](FlockTyped/ZerocheckSession.lean)
computes the product of the first two extensions and the third extension.
These private tables can be reused in both repetitions. After receiving the
outer point, the prover weights both tables by equality at that point.
Only the two resulting rows cross to the verifier. Each subsequent round
binds the low bit by pairing adjacent entries. Lincheck binds the high bit.
Both use the same quadratic coefficients and the same two-table fold.

[Zerocheck.checked_eq](FlockTyped/ZerocheckResult.lean) identifies the two
outputs with the evaluations and product check of `zerocheckTables`. The
given tables must match the prover's indicators and the verifier's C weights
at z must agree with the prover's interpolation. The existing
[byte-table theorem](../../security/Proofs/Constructions/FlockTyped/ZerocheckPhase.lean)
relates the mathematical sums to the optimized prover separately.

**Ring switch.** The same column reduction that folds the witness in lincheck
computes the slices. The verifier reads each slice once and keeps a local
copy. [Switch.checked_eq](FlockTyped/RingSwitchChecked.lean) identifies the
response, batched claims and verifier equations with `ringSwitch` and
`checkRingSwitch`, even for different incoming claims. This uses associativity
of addition, its identity, and multiplication by zero and one.

These are value theorems. General projection and interruption theorems currently
cover lincheck. Zerocheck and ring switch have the executable checks above.
Sparse parity, preparing public weights and inverses, and the bit and byte
operations in `switchTotal` and `switchBasis` use typed Lean functions. The
example ends before the opening and does not run the commitment or prove any
security property of the chosen challenges.

### Lincheck as a finite program

Read [the conversation](FlockTyped/LincheckSession.lean) first. Each party has the interpolation
nodes and the common inverse denominator. For a public depth n the program delivers 3n + 67 field elements.

1. The verifier sends α and β. The prover [adds the sparse matrix entries](FlockTyped/LincheckMatrix.lean)
   and [folds the witness over blocks](FlockTyped/LincheckWitness.lean). Each sparse write uses `Wiring.update` with at most three slices. Repeated entries count each time.
2. In [each round](FlockTyped/LincheckProgram.lean) the prover sends the evaluations at one and infinity.
   The verifier updates the claim and releases one challenge for both tables.
3. The prover sends the 64 remaining witness entries. The verifier computes the equation with its
   own coefficients and releases the last challenge. Each party computes its next claim with
   [two scans](FlockTyped/LincheckSkip.lean) over the interpolation nodes.

[The phase law](FlockTyped/LincheckChecked.lean) identifies both claims and the verifier's
equation with the ordinary functions, even when the parties start with different evaluations.
It uses multiplication by zero and one. The reference uses the same product formula for the
weights. Agreement with the deployed inverse-based interpolation routine remains a separate claim.

[The endpoint theorems](../../security/Proofs/Constructions/FlockTyped/LincheckProgram.lean)
use Core’s `Projectable` and `route` to prove that projection succeeds for every constraint
system and identify the chronological sequence with the mathematical messages. For the prescribed peers following this schedule,
a refusal stops delivery just before the refused element. Field ports omit partial encodings.

For an arbitrary prover endpoint that completes this transcript,
`round_before_challenge` recovers coefficient pair `i` from the fixed endpoint, α, β
and the first `i` round challenges. `row_before_challenge` recovers all 64 row
entries before the last challenge. Both use the same function on every rerun.
These results assume the delivery order above. Extending them to a full session
requires tracking the prover state across phases.

The verifier starts with the challenge vector. Tabulate the prover's row and block weights
from the preceding point and the verifier's independent folded coefficients once before
execution. These input computations and assembling the next point from the transcript
remain outside the interactive program.

Run `bash evidence/flock/lincheck.sh` from the experimental directory. The default checks the
proofs, replays four verifier transcripts (including changed replies), executes and unrolls
deserialized F128 round loops at depths zero through two and connects
the peers at depths zero and one. Use `--proofs-only` during proof edits. Use `--extended`
to connect the two-round peers and run a complete one-round phase, refusing and resuming
each of its 70 deliveries. This test compares both readings and the equation with an
independent product over all nodes except the selected one.

## The files

In reading order, each with one job and a header of two to five lines saying what it is for:

- `Name.lean`: the umbrella. It imports the library and its docstring is the entry (below).
- `Name/Codec.lean` (or whatever the construction's primitive is): what it is, its law, a toy instance.
- `Name/Protocol.lean`: the messages and the verifier's check as pure functions, and the protocol as a
  graph of Core's (`verity/protocols/Dataflow.lean`). Say exactly which primitive Core lacks, if one.
- `Name/Honest.lean`: the honest prover, a `Strategy` (import `security.Proofs.Protocols.Strategy`); an
  accepted and a rejected run by `#guard`.
- `Name/Sound.lean`: what acceptance establishes for any prover on Core's execution, and which
  values are fixed before which coins, derived from the run (`Determines`). ONE execution; no assumption.
- `Name/Count.lean`: the counting over executions with the primitives idealized, about a device that is
  any functions. It imports the primitive and Core's counting, not the protocol.
- `Name/Device.lean`: the device, and `Name/Join.lean`: the devices of a run as one `Strategy` on Core's
  graph, and the join of its run to the count (`ForcedReads/Scripted.lean` holds the scripted prover
  and its messages, which the devices' run is).
- `Name/Headline.lean`: the one headline, stated once for the general declaration (special cases are its
  values, not theorems of their own), and its parameter point. What each is over:
  - `PearlPlus`, `PoUB`: a COUNT over runs of Core's graph, any ONE prover.
  - `ForcedReads`, `Wipe`: a COUNT over runs of Core's graph, the prover the one that devices induce.
  - `PoUS`: `headline_runs` is over runs of the graph, against the prover devices induce, by `joins`;
    `headline` is the COUNT over memories and addresses, of the devices alone.
  - `Spot`: a COUNT over challenges and trials, of any functions of them; `stage_calls` joins the
    selection to a run of the graph, and nothing here joins the tables.
  - `Network`: no COUNT; ONE accepted period, which `accepted` ties to a run of the graph.
  - `Registration`: no COUNT; ONE pair of logs, which `accepted` ties to a run of the graph.
  - `Policy`: no COUNT; ONE declared circuit, which `accepted` ties to a run of the graph.
- `Name/Numbers.lean`: the cost model as a bound and its values. `Name/Instance.lean`: runs by
  evaluation, honest and cheating. `Name/Open.lean`: each open item as a `Prop`, with what is proved
  toward it. A further file only for a question of the construction's own (`ForcedReads/Expiry.lean`
  and `Rules.lean`, the resealing rules; `Staged.lean`, the device whose steps fall between the run's
  messages, and `Encoding.lean` and `Digests.lean`, its count; `Seeds.lean`, the reads' seeds counted; `Sample.lean`, the sample's count; `Declared.lean`, the keys the declared events put each read under and a scripted prover's messages; `Script.lean`, its script over passes; `Passes.lean`, the
  count over a run of passes; `Pass.lean`, one pass counted; `Runs.lean`, the headline's hypotheses read off the run; `Resealed.lean`, the headline under the resealing rules; `Earlier.lean`, H at an earlier
  pass's seed charged as a load; `Charged.lean`, the headline for a device answered there by the run's H; `Writers.lean`, the writer of a pass in a run;
  `Point.lean`, the parameter point; `Complete.lean`, the honest device accepted at every size; `Satisfiable.lean`, the hypotheses holding together; `Figures.lean`, its figures in a reader's units).

`Common/` is no construction: it holds what two or more of them need and Core lacks, each stated once.
`Words.lean` is numbers on the wire, what is read back, and a family with one more after it; `Chain.lean` turns one after another as a graph
of Core's, and its run against any prover; `Count.lean` counts over products, sequences and functions, and
the digits of a number as a uniform sample; `Commit.lean` a commitment opened at a position and an
attester's signature. **A library defines only what is specific to its construction.** What Core or
`Common/` has is used from there, under its name; what a second library comes to need moves to `Common/`,
and the first one's copy goes. `duplicates.py`, which `check.sh` runs, refuses a definition, a proof or a theorem's
statement that stands in two files of Core, `Common/`, the libraries, `evidence/` and the proofs about them
(`security/Proofs/Constructions/`, `security/Proofs/Constructions/Flock/`), bound names aside, and a name of `Common/`'s
defined again. `duplicates.py --deployed` also reads every other Lean file of `security/`. Its tables hold the
exceptions, each with its reason, and a row that matches nothing fails.

To port a library to `Common/`:

1. Import the file of `Common/` you need, open `Common`, delete the library's copies, and rename its uses. A
   chain's run takes the graph's input: `turn σ p input [] h a`; a run's verdict is `outcome σ p input d g`,
   and `outcomeOf σ p input xs g` where the graph has several inputs.
2. Put a turn that reads only some wires as a `Turn` of `line`; prove "fixed before" by `turns_fixed`, what an
   accepted run's messages pass by `chain_accepted`, and that an honest run is accepted by `chain_verdict`.
3. Use Core's `hits.zero`, `all`, `mono_mem`, `cons`, `split`, `union` and `sum_*`; restate none of them.
4. Print the headlines (`#check`) before and after: only the namespace of a shared name may differ. Then fix the
   modules of `security/Proofs/Constructions/` that import the library, and build them.
5. Run `constructions/check.sh`.

Traps: `mapM_some` has named two opposite statements; they are `eq_map_some` (from the messages read together
back to each) and `mapM_map_some` (forward). `seqs` puts the first entry first; a proof that appends at the end
goes through `count_seqs_concat`. The graph's input is an argument, `[]` where a library had none. A root of
`security/Proofs/Constructions/` need not import every module beside it: build each module that names the library.

Ordinary functions over messages. No new execution model, protocol language or shared vocabulary. One
namespace, `Constructions.Name` (module `constructions.Name`). A definition or theorem stays only while a final statement, the entry or an instance reads
it. A docstring says what the statement means in one or two lines, in the present tense.

## The entry

At most about 80 lines: a title, two to six lines on
what the parties do and the graph, one paragraph that places the construction in Core's design, then three
parts under the same headings in every library.

The paragraph starts "In Core's design." Keep these five items in order, using the labels below.
For a successful call `forced x challenge = (useful, checked)`, state when `useful = plain x`.

- **Computation** names the ordinary function or explains what the library provides in its place.
- **Construction** gives the construction by name, the additional checked values and the correctness law or remaining gap.
- **Response** identifies which values, sketches, digests and openings the prover sends.
- **Handoff** names the theorem establishing Core's `Matches` and its consumer, or explains the gap or why it does not apply in one sentence.
- **Program form** says which parts use plain Lean functions and which use Core's `Program`.

1. `(i) What the prover has to solve`. "Fixed before each challenge", then "Still the prover's choice".
   What is fixed before any message is "the graph's input" or "a Lean parameter no message carries"; say
   which.
2. `(ii) What acceptance establishes`. One item a theorem: its name, ONE execution or COUNT, for which
   prover, what a COUNT is counted over, its statement and error, its hypotheses by kind. The check
   passed, the bound holds with a primitive idealized, and the bound applies to this implementation are
   kept apart. Then "Not established".
3. `(iii) How Verity uses it`. The theorem of Verity's it supplies, or the first missing hypothesis; the
   deployed check; the parameter point, with units; "Do not conclude".

A hypothesis is of one of these kinds, named in these words: no assumption; break returned (which one);
primitive idealized (named, with its error); trust in a device (named); hardware bound (stated);
restriction on what the prover computes (never in a headline); `Prop` still to be proved.

The same word for the same thing: any prover, or any ONE prover where its coins vary (`Strategy` is only
an identifier); the verifier, and the check it computes; the memory or network attester;
`Device`, the prover's hardware, and `Attester`, an attester's device; the declaration;
a commitment, a root only where it is a Merkle tree's; a challenge, one message of fresh bits, and coins,
all the random bits of a run; a reply, an opening where it opens a commitment; a share of the runs;
wrong, since incorrect is said of proof blocks; a
stage only for one of SPOT's sampling levels, and a phase for a piece of Flock; a set for membership, a sequence for order, a
distribution for probabilities. Parameters stay out of a construction's name.
`vocabulary.py`, which `check.sh` runs, holds the table of names and what may not stand for each, here and in the
proofs about the constructions; any other name fails the check.

## Building and auditing

Add one `[[lean_lib]]` named `Name` to `lakefile.toml` (globs `constructions.Name`,
`constructions.Name.+`). Then, from `experimental/`:

~~~text
constructions/check.sh Name
~~~

It refuses duplicates, second names and names that point at nothing, builds the library and audits every theorem in it: only Lean's three axioms, no `sorry`. With no
name it checks every construction. `Flock` it builds from `security/Proofs`, which has the deployed verifier.

`constructions/proofs.sh Name` builds the proof modules for one construction. With no name it lists the constructions.
In `security/Proofs/lakefile.toml`, list only the entry points needed to build each construction independently.
Lean follows their imports. Keep the same entry points in `security/Proofs/lean-audit.json` so the audit reaches them.

The audit also covers the Pearl+ executable and the closed Flock witness. The witness has a separate serial build
because of its memory use. Run `bash security/Proofs/Constructions/Flock/Witness/instance.sh` from the repository root.

The quick check runs `constructions/duplicates.py` across Core, security, constructions, evidence and construction
proofs. It compares normalized definitions and theorem statements of at least 16 tokens across files. Each exception
names the entire group and gives a reason. An unused exception fails the check.

Run `python3 constructions/duplicates.py --review` to see similar proof families across the tree. This report is
advisory. Three optional checks maintain separate exception lists. Use `--deployed` to compare against deployed
security code, `--near` for the reviewed construction families and `--restated` for theorems implied by deployed
statements under the same or fewer premises.

`names.py`, which `check.sh` runs, refuses a file or a declaration in backticks that does not exist, in the entries, this
file, the umbrellas of `security/Proofs/` and the map of Flock's argument. A bare name must be declared near: in the
library, or the proofs about it, that the text is about, in `Common/` or in Core. A name with its file beside it in
parentheses, or in a table, must be declared in that file. So write a citation as a name or a path alone in its
backticks: a span with a space or an operator in it is not read. The few words that name neither are in its table, each
with its reason, and a row that excuses nothing fails.

`constructions/unread.py [PREFIX...]` lists every declaration of the libraries, of their proofs, of Flock's argument and
of its graphs that nothing reads, and fails if there is one (`PREFIX`: a module's, such as `constructions.Wipe` or
`Proofs.Constructions.PearlPlus`). It reads the compiled files, so first run `lake build` in `security/Proofs`, on the
`Proofs.Constructions` and `Proofs.Constructions.Flock` roots of its `lakefile.toml`; it takes under a minute. What counts as
read: a use in code, a `#guard`, an instance, an open item, and a name in backticks in an entry, this file, or an umbrella
of `security/Proofs/`. A name in any other comment does not. So a result nothing else uses stays by being named in its entry.
