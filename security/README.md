# Security

The Lean statement and proof of what an accepted run of Verity guarantees: for each subprotocol, and then for the composed
protocol, a bound on the probability that the verifier accepts while a claim about the run fails. The terms are the
[Glossary](../GLOSSARY.md)'s. The first section gives the four statements to read first; the next is the whole security
argument, from what makes training hard to the slowdown a secret training run suffers, with its symbols and where each
step stands in Lean.

## Start here

Four statements carry what an accepted run guarantees. Each entry gives its file (under `security/`), Lean name and
one-line statement, and its premises by kind: **domain**, what the statement is about; **real**, a named cryptographic
or trust assumption; **folds into**, a second form of another premise; and **open**, a premise about our own code or
protocol that a proof has yet to discharge.

SPOT, the Sample-and-PrOve Transform, takes a proof system Π for one proof block to SPOT[Π], which proves a partitioned
computation by committing to every proof block and proving only the sampled ones; the deployed one is SPOT[Flock]. A
set B of proof blocks is accepted with probability P_a(B), the chance that the sample misses all of it, and the
**tolerated family** is M_δ = {B : P_a(B) > δ} (`Claims.Sampling.Design.M`, the Lean's "confidence set"). F is the
incorrect set of the trace the extractor recovers.

1. **SPOT.** `Claims.SamplingGeneric.CompilerKS` (`Definitions/Claims/SamplingGeneric.lean`, proved in
   `Proofs/Flock/SamplingGeneric.lean`): for every knowledge-sound Π and every compiled verifier meeting SPOT's contract
   with a binding commitment, at every δ ≥ 0, Pr[accept ∧ F ∉ M_δ] ≤ δ + ε_ks + ε_bind, with ε_ks = κ_δ − δ + √(γ·Pr[B])
   from Π's errors at the sampled proof blocks' sessions and ε_bind = Pr[B_ext]; `CompilerZK` carries Π's zero
   knowledge to SPOT[Π]. Their premises (`Arg.KS`, the binding, the scope, the contract) are their domain. At Flock,
   `Flock.Guarantees.SampledKSLiveV3` (stated in `Proofs/Flock/Bridge/ScopeGate.lean`, proved in
   `Proofs/Flock/Bridge/KSLive.lean`) proves the bound at the deployed sessions:
   Pr[`verify --zk` accepts ∧ the run's population is the registration's ∧ F ∉ M_δ] ≤ δ + ε̄_ks + ε_link, at
   δ = C(n−K₀, k)/C(n, k) for k of n proof blocks sampled uniformly, with ε̄_ks Flock's error averaged over the sessions
   and ε_link the link's term:
   - Domain: the circuit and public files parse, with no shared rows, and k ≤ n; `verify --zk` checks the scope, the
     tags and k's split over the tables (`Flock.KsScope.check`).
   - Real: SHA-512 collision resistance (`TableCRZAt` and `LinkCRZCAt` unfold to it) and `UniformRandomBytes` (the
     verifier's bytes, exactly uniform).
   - Folds into: `RecordCustodyZKJPLaw` (the record is live) into Core's challenger premises.
2. **The recursion.** `Claims.RecGeneric.CompilerKS` (`Definitions/Flock/Recursive/Generic.lean`, proved in
   `Proofs/Flock/RecGeneric/OuterProof.lean`): for every Π_in its repetition extractor shows knowledge sound, binding
   ZK server and knowledge-sound Π_out, the compiled verifier is knowledge sound wherever the compiler's contract holds;
   its premises are its domain. Deployed, `Flock.Guarantees.RecursiveKS` (`Proofs/Flock/Recursive/KSStatement.lean`):
   for every decoder within Flock's list-decoding radius and every dense statement, Pr[the recursive verifier accepts ∧
   the extractor recovers no witness] ≤ κ + √(γ·Pr[B]) plus the inner verifier's bad-abort, forked-coin and first-coin
   terms.
   - Domain: the dense statements (`RecDeploy.DenseAt`); the decoders within the radius (`Claims.Flock.ListWithin`; the
     deployed ones meet it).
   - Real: SHA-512 collision resistance bounds Pr[B], and `Claims.Hm96Hiding` bounds δ₁.
   - Open: none.
3. **Zero knowledge of the ZK server's session loop.** `Flock.Guarantees.SessionLoopZKDeployed`
   (`Proofs/Flock/SessionLoop/Statement.lean`): at the ZK server's session loop on the deployed tables, for every t > 0,
   every V* with one more round than the verifier and every event E, Pr[E(real)] ≤ 2·(Pr[E(sim)] + 8(t+1)·n_L(x)·δ₁ +
   2·3^(−t) + 4t·3^t·Pr[fork collision]), with δ₁ hm96's hiding gap at the pinned key. For the recursive audit,
   `Flock.Guarantees.RecursiveZK` (`Proofs/Flock/Recursive/Statements.lean`): if the outer session is
   ε_o-zero-knowledge, every event of the view released at a stop from a public family St is at most |St| times as
   likely as at the simulator's, plus ε_o + n_h·δ_{K*}.
   - Domain: a witness in the relation, at a statement the loop serves, in Flock's scope.
   - Real: `Claims.Hm96Hiding` bounds δ₁ and δ_{K*}, and SHA-512 collision resistance the fork term; at the operating
     system's bytes, `UniformRandomBytesTest` (`recursiveZK_os_gap`).
   - Open: `SwCausalOn`, the tables' side's one unproved premise; per worker, `LoopInnerRound0`, `LiveRoundEq` and
     `FillRoundEq`; `Loop.Src` (the loop's inputs from its host are the tape's), the prover-side ZK server's randomness,
     which no party the verifier trusts holds; and `OuterViewZK`.
4. **Composed soundness.** `Verity.SoundnessOf` (`Properties/Verity/Soundness.lean`) at any list of ids, proved
   as `Verity.soundness_at_of_targets` (`Proofs/Properties/Verity/Soundness.lean`); `Verity.Soundness` and
   `Verity.RemoteSoundness` are it at onsite's and remote's (remote's with the two statements on the committed files
   for the inference-only policy's target, `Proofs/Properties/Verity/InferenceOnly.lean`): if each subprotocol meets
   its target, then
   Pr[the composite's verifier accepts files that passed the commit phase's check ∧ some subprotocol's claim fails]
   ≤ Σ_a error_a, where error_a is a's δ plus ε_forge plus its loss at the probability that a's finder outputs a
   SHA-512 collision, and ∞ where the finder or the forger breaks its premise.
   - Real: SHA-512 collision resistance (`Vocab.FinderCR`) and LMS unforgeability (`Hash.Assumptions.LmsUnforgeable`),
     read in the error.
   - Open: the targets (`SpotSound`, `PouwSound`, `InferenceOnlySound`, `PousSound`, `BandwidthAuditSound`,
     `NetworkAttesterSound`, `WipeSound`), each open until proved (PoUW's:
     `verity/protocols/accounting/compute/pouw/verifier/`). Remote: the first two.

**The real assumptions.** Items 1 to 3 rest on three: `Claims.ExpectedCR` (SHA-512 collision resistance, which the
other SHA-512 shapes fold into) and `Claims.Hm96Hiding` (hm96 leaves hide at the pinned key), each under the lock's
`open` until `Definitions/Assumptions.lean` declares it, and the declared `UniformRandomBytesTest` (the operating
system's bytes are uniform up to η on each test). Beside them the statements read `trusted-device`, Core's challenger
premises (`ChallengerLogsCoins`, `FlipsAfterRecorded`, `VerifierReadsLog`) and `Hash.Assumptions.LmsUnforgeable`.

## The security argument

**Start here: training's bound of record.** Two theorems state it, both proved; (H) and (E) are the first one's named
assumptions.

- **The min-cut theorem**, `Slowdown.Cut.Guarantees.HE` and `HEShared` (`Definitions/Slowdown/Guarantees/Cut.lean`, proved in
  `Proofs/Slowdown/Cut.lean`): under (H) and (E), every partition of a circuit into m blocks, each reading at most k gates
  outside θ, has N ≤ m·(k + α) + (k/2)·√(m·O/(β_w·β_x)), α = ½·√(k³/(β_w·β_x·b)), for the N MACs and O output wires
  of its charged matmuls, so the slowdown m·c/|C| is bounded below at every c; `HEShared` is it for matmuls sharing arrays,
  each term times F = √(2(1 − 1/ω)), and `CountHE` is it at the count's verdict, `InferenceOnly.CompliesAtMost c k m`.
- **(H), hardness**, `Slowdown.Cut.Assumptions.Hardness` (`Definitions/Assumptions.lean`), conjectured: every set S of words
  with κ(S) ≤ k has Σ_r β_r·|val(S ∩ A_r)| ≤ κ(S), so words behind a cut of κ gates carry at most κ in values, a value
  of array r costing β_r.
- **(E), exports**, `Slowdown.Cut.Assumptions.Exports` (`Definitions/Assumptions.lean`), conjectured: every set B of
  computed gates has κ(B → E(B)) ≥ b·|E(B)|, E(B) the outputs a MAC inside B feeds that have no wire in B.
- **The counting bound over kinds of work**, `Slowdown.Formalism.Guarantees.Counting`
  (`Definitions/Slowdown/Guarantees/Formalism.lean`, proved in `Proofs/Slowdown/Formalism/Slowdown.lean`): every partition into
  inference blocks has slowdown ≥ max(max_K (|B_K|/|C|)/(cap_K/c), max_J Λ_J), for kinds of work B_K, each with a bound cap_K on
  the gates of it an inference block holds, and kinds J each bounded by Λ_J over the whole partition; `Slowdown` beside
  it takes the token kind's bound from the named assumption `training-token-work`.

The rest of this section is the argument they are read in.

This is a conditional argument, not yet a proved theorem. It separates a learning hypothesis from enforcement.
Coverage says that sufficiently cheap successful methods require a minimum weighted count of analysed computation.
Local description and dependency arguments bound how much of that count an inference block can contain: the block must
import the required information or reconstruct it within its gate budget. Protocol accounting then bounds the
contribution of correctly executed inference blocks and charges every remaining contribution separately. Comparing
their combined capacity with the required count gives the slowdown bound. Verification establishes execution, not
uselessness for learning: the local bounds are what limit how much verified execution can help with the target. The
question it rests on:

> What property of a capability-acquiring computation forces it to integrate information that can't be cheaply
> regenerated within small computational compartments that receive little input?

The idea: training repeatedly uses information accumulated since registration. An inference block can do the same only
as far as it can import or reconstruct that information within its two budgets, c gates and k fresh bits. The
restriction bites when useful computation repeatedly depends on more updated information than one block can cheaply
reconstruct, and successful alternative methods can't cheaply avoid that dependence. *Repeatedly* matters: a large
update that is hard to reconstruct but needed once is imported once, at a cost that doesn't grow with training.

The argument has four parts:

1. **Reaching the target requires hard-to-localize computation**: coverage of efficient methods.
2. **Small inference blocks can do little of it**: a local bound from an information premise (primarily update
   hardness), a structural argument (primarily the upstream dependency certificate), Lemma 1 and Theorem 3.
3. **The protocol forces most physical compute into those blocks**: the device model, protocol soundness and the
   accounting.
4. **So reaching the target takes more fleet-time**: the slowdown bound.

They meet in one inequality:

$$ \underbrace{\Omega_*}_{\text{required for covered success}} \;\le\;
   \underbrace{\sum_{I \in \mathcal I_{\mathrm{good}}} q_I}_{\text{possible inside the good blocks}} \;+\;
   \underbrace{Q_{\mathrm{rem}}}_{\text{everything else}} $$

Ω_* comes from part 1, each q_I from part 2 and Q_rem from part 3; this inequality is the canonical statement, and
part 4's slowdown is a consequence of it, not a further source of difficulty. All three terms are one **weighted
count** in one convention: the product arguments count weighted multiplications, the recovery argument counts output
observations, and an application of the argument fixes one convention for Ω_*, every q_I and Q_rem.

The numbers come from the slowdown calculator (`benchmarks/slowdown`), not from this file.

### Objects

- **Time.** A **tick** is one step of the one clock (`OneClock`, a premise in prose, not yet in Lean). A **monitoring period** J is a span
  of consecutive ticks, |J| long; every other span is a block's.
- **Hardware.** Leaves L are devices; a location X is a set of leaves. The **site** is the registered hardware, public;
  hardware outside it is unregistered. Φ_X is X's **capacity**, work a tick at its rated peak (the site entry: SKU,
  clock, rate per operand class). Φ_R and Φ_U are the registered and unregistered capacities, Φ = Φ_R + Φ_U.
- **The actual circuit** A: every gate the hardware computed, hidden work included, each gate g at a leaf x(g) and a
  tick t(g); A[X, I] is its gates at X during the ticks I. The registered compiler's own runs, the developer's preparation and
  anything else the hardware does are gates of A.
- **Initial information**: the registered information θ, input gates whose values are committed before J (models, code,
  data). Nothing else is carried into J.
- **Registration**, once and append-only, in the setup phase: the site, θ and the registered compiler B, a public
  program: the log the Site is folded from (`Verity.Registration`, today with the site's entry only). Today's Lean
  models R = (θ, D, 𝓘), the registered circuit and its inference partition, as the committed record
  (`Verity.Committed`), which B's execution blocks extend.
- **Execution.** For each advice a_j (a string of at most ℓ_a bits, private and committed, ℓ_a public), B
  outputs B(a_j) = (E_j, 𝒫_j, 𝓘_j, loc_j):
  - E_j, the execution block: a Boolean circuit whose inputs are θ, earlier blocks' outputs and fresh input;
  - 𝒫_j, a partition of E_j's gates into proof blocks, each block's outputs within its public size class and their
    number within a public limit;
  - 𝓘_j, a partition of E_j's gates into inference blocks, each of at most c gates reading at most k bits of fresh
    input, which is anything outside θ;
  - loc_j : gates(E_j) → registered devices × ticks, the placement.

  a_j, E_j, 𝒫_j, 𝓘_j and loc_j are private, their padded counts public. The registered circuit is D = E_1 ‖ … ‖ E_n.
  Since E_j's structure is a function of a_j, the advice is fresh information: an inference block whose structure
  depends on k_a bits of a_j reads them as fresh input.
- **Derived quantities**, none assumed:
  - F, the incorrect proof blocks (committed outputs that differ from their gates applied to their committed inputs), and
    the **faulty share** φ, the share of credited work that lies in F;
  - Φ_cred, the rate PoUW credits, and the **credited utilization** u = Φ_cred/Φ_R;
  - Φ_gap, credited work a cheaper route could produce; Φ_bk, bookkeeping (certificate slack and verdict lag);
  - Φ_D, the rate of the registered circuit's correct credited work;
  - q_I, the most of the weighted count inference block I computes whole (part 2); ζ̄ and the counts below use the same
    convention.
- **Updated state.** The trained model's parameter slots i, each with its eligible versions (one per optimizer step
  that writes it) and a **price** p_i in bits: what a joint description of it costs, not its storage width.
- **Counted multiplication**: a product of a version of an updated slot and the operand of a **use** j (one token
  position's input to one layer at one training step, a forward value or a gradient). Each use's operand is computed
  by its own **upstream computation** T_j.
- **Local description length** LDL_{t,R}(y): the length of a shortest program from which a fixed decoder, given the
  registration R, outputs y within t steps.
- **Export width** (training): b, the least κ(A → E(A))/|E(A)| over sets of gates A with E(A) nonempty: the fewest wires per output through which a set of gates feeds outputs outside it.
- **Fixed forger**: a construction from the prover's strategy that outputs an LMS forgery, the only thing `euf-cma/lms-sha512-n64` applies to.
- **Sealed sink** (network attestation): a memory attester whose registered links all end in the subtree, which adds no term. Code: `ResourceAccounting.Guarantees.LeakParts`.
- **Covert residual**: what the device's limits leave the other accounts: F·T − V work, BW·T − Q_cert bits read, M − S_cert bits held. Code: `ResourceAccounting.Guarantees.CovertResidual`.

### The protocol

Remote, for each execution block E_j, in five steps:

1. **Commitment.** The developer commits E_j's values under hiding leaves (every value crossing a proof-block boundary,
   its inputs and outputs), a_j, 𝒫_j and 𝓘_j, before any of E_j's coins.
2. **Challenge.** The challenger, on an auditor device, flips live coins: the sample of proof blocks (by size class) and
   PoUW's noise and check coins.
3. **Proof.** The developer proves each sampled proof block in zero knowledge and answers PoUW's challenges in time.
4. **Validation.** The verifier checks the proofs, the partitions' public rules, 𝓘_j's budgets (c, k) and PoUW's
   credit.
5. **Accounting.** Each subprotocol's account for E_j is tallied: the bound on incorrect proof blocks, the credited work,
   the inference blocks. The policies read the accounts.

The monitoring period is accepted when every subprotocol accepts every E_j, under one commitment that binds them all.
Acceptance alone doesn't require the developer to keep its registered hardware busy: a bound on the slowdown, which holds for
every admissible run, needs a **utilization policy** in the accounting step, refusing a monitoring period whose
credited utilization u is below a public floor u_min. Without it, the bound below holds only for the accepted run's own
Φ_D.

Onsite adds four subprotocols on devices at the site: memory wipes cut each registered server's life into server
blocks, each carrying at most k_wipe bits across its boundary; network attestation bounds each server's ingress to
r_in bits a tick, besides side channels at r_side; and PoUS and PoUB bound the memory and bandwidth used.

### Part 1: reaching the target requires hard-to-localize computation

The setting is fixed first, without assuming the result: the **target** of the task 𝒢 (a loss below every registered
model's, reached within J from θ, with probability above η), the registered baseline, the initial information θ, the
arithmetic, and the range T_max of computation the claim rules out. Information specific to a candidate can't enter
through preparation that isn't charged. The setting does not say that θ can't produce an acceptable model cheaply: that
is the question.

**Coverage of efficient methods**. Let Core(A, x) say that the
computation meets the premises of one of part 2's assemblies at the block budgets and carries at least its minimum
weighted total Ω_*. Uniformly over the programs, the initial information and the experiment,

$$ \Pr\big[\,A(x) \text{ reaches the target} \;\wedge\; |A| < T_{\max} \;\wedge\; \neg\,\mathrm{Core}(A, x)\,\big]
   \;\le\; \eta. $$

Each method may have its own covered structure (products, accumulations, recoveries); none has to reproduce the reference
training algorithm. Coverage doesn't say that slow methods of another structure are impossible, only that methods cheap enough to matter
can't escape every analysed structure. The question it answers is a trade-off: as a method reduces the updated state or
dependence the policy restricts, how much more computation does it need for the same target? That full-parameter
training is the unrestricted optimum isn't enough: if a compact-state method reaches the target at twice the cost and
the policy barely slows it, the slowdown is at most two. A method that reaches the target cheaply with a compact update,
frozen features, another learning procedure or another representation, escaping every lower bound that applies, refutes
it at that target and operating point. Small-state and alternative-precision training experiments test it. It is the
largest scientific uncertainty here; a first result states it for an explicit implementation family.

The earlier work floor (every computation reaching the target does at least M_ref/α of a reference's counted
multiplications) is coverage for one structure: a candidate sufficient condition, not the explanation.

### Part 2: small inference blocks can do little of it

A block can **import** information, spending its k fresh bits, or **reconstruct** it, spending its c gates. A local
bound has three ingredients, each with its own premises: **information** (which jointly selected values are expensive
to reconstruct), **structure** (how much counted computation the held values support) and **counting** (from a
block yield to the circuit). Coverage (part 1) then says which learning methods the bound constrains. Improving the structure never strengthens an information premise; a stronger premise is a new hypothesis,
named as one.

**Reconstruction, proved** (`Verity.Guarantees.BlockDescription`, Lemma 1). In a registration R with B inference blocks
of at most c gates and k fresh bits each, if a fixed evaluator of a_blk bits extracts y_I from block I within t steps,

$$ \mathrm{LDL}_{t,R}(y_I) \;\le\; k' := k + \lceil \log_2 B \rceil + a_{\mathrm{blk}}. $$

#### Information: what a block can hold

An **item family** X lists things a block may hold, each with eligible **cells** (the gates
holding one version of its value) and a **price** p_i in bits. One premise schema covers every family:

$$ \textbf{description hardness:}\quad \mathrm{LDL}_{t,R}(x_U) \;\ge\; \sum_{i \in U} p_i \;-\; \lambda
   \quad\text{for every selection } U \text{ of } X\text{'s items, one cell each} $$

It covers every selection a block can make, charges an item once however often it
is reused, and is time-bounded: replaying training counts only within t. With Lemma 1 it gives the **held budget**: every block holds a selection priced at most h = k' + λ, whether it loads, decompresses
or computes it. A second measure makes a different claim: **min-entropy hardness** says the values are unpredictable under the run's randomness, not slow to compute;
it gives the budget h = k + λ with no decoder or time budget, is tested by retraining
with fresh randomness, and fails when training is a deterministic function of registered information. Either measure's
meaning is its family's:

| Family | Premise | Fails where |
|---|---|---|
| updated parameter slots, a version each | update hardness | the update has a short description (low rank, a seed), the prefix replays within t, or the slots are predictable from R |
| operand occurrences, one scalar each | activation hardness | a block cheaply generates operands from what it holds; several uniform rates are refuted by exact decoders |
| both, priced together | joint hardness | the same bits describe both families; an additive budget is a hypothesis of its own |

**Recovery** derives an information bound rather than assuming one. A source z of length ℓ_z with
LDL_{τ,R}(z) ≥ ℓ_z − δ, recoverable from a block's program and a complement of at most
ℓ_z − β_v·|𝒥_I| + amb bits (amb the index among at most 2^amb candidates), gives the
**recovered budget**

$$ \beta_v\,|\mathcal J_I| \;\le\; k' + \delta + \mathrm{amb}; $$

with amb ≤ ε·|𝒥_I| and ε < β_v, |𝒥_I| ≤ (k' + δ)/(β_v − ε): ambiguity lowers the information per output. Correlated
outputs need not shorten the complement one coordinate each (for an exact linear map the rank counts), a bound on the
candidates is not a decoder within τ, and δ is paid in every block's bound.

The smallest sufficient premise comes first: update hardness with a dependency certificate; an activation price only
where it survives joint reconstruction attacks; a joint price only where the additive cost is justified; recovery to
derive rates rather than assume them. No single freshness rate explains everything: an intermediate computable from R,
one computable from held updated state, one needing a large upstream reconstruction and one carrying recoverable source
information are different situations even when a codec gives them the same length.

#### Structure: how much the held values support

**Dependency**: a **consumer** is something a block
finishes, such as a use j or an output accumulating many products (a weight's gradient over tokens). It has an upstream region A_j holding no registered gate, and required gates G_j ⊆ A_j, at least
g of them. The **upstream certificate**, checkable on a named circuit, says every required gate reaches, inside A_j, a
gate the consumer's finishing gates read. **Overlap weights** ω_j ≥ 0 sum to
at most 1 over the regions holding any one gate: disjoint regions take 1 each, overlapping ones less. Then:

- **import or recompute**: each served use either spends an imported gate of its
  region or contains G_j, so the served weight is at most k plus the weight of the recomputed uses;
- **recomputing costs gates**: the recomputed weight is at most c/g;
- **recomputing costs updated state**: if every G_j needs updated state priced above
  the held budget, nothing is recomputed.

These hold for the counted uses with an upstream certificate: for those, the block must import the specified context or
perform the certified upstream computation. The held budget is not a storage bound; it is what the description premise
allows. Together, with ω_I the weight of the uses block I serves,

$$ \omega_I \;\le\; k + \frac{c}{g}, \qquad\text{and}\qquad \omega_I \;\le\; k
   \ \text{ when reconstructing the certified upstream computation would expose updated items priced above the held budget.} $$

The bound degrades with the gate budget instead of failing at a threshold: importing spends fresh bits, reconstructing
spends gates. The g gates are the analysed implementation's certificate, not a lower bound on every algorithm computing
the same function, and products split between blocks still need their own account. The weights replace "every
activation is hard" with "enough structurally supported computation": overlapping regions get low weights, and choosing
ω is a linear program. These bounds count the uses a block serves, not its products; over counted products the bound of
record is the min-cut theorem (Start here).

#### Counting and the standard assemblies

Theorem 3 (`Verity.Guarantees.Counting`, proved) turns a block yield q on weighted counted products into
|C| ≥ c·Ω/q, Ω the computation's weighted total; coverage must then bound Ω, not the raw product count. The assemblies
used so far:

| Information | Structure | Block yield |
|---|---|---|
| update hardness | dependency, recomputing priced out | k, in served weight |
| none | dependency, recomputing by gates | k + c/g, in served weight |
| a recoverable hard source | outputs | (k' + δ + amb)/β_v |

An assembly counts only when its premises hold for the same blocks, and a refuted premise contributes nothing. The
smallest valid yield wins only among yields on the same count: a served-weight yield and a recovery-output yield bound different
counts, so they are compared only after conversion to one convention, or applied separately, each with its own coverage
statement.

**The budgets are fixed by the execution's boundaries, not chosen per data type.** Unregistered values crossing a
block's boundary count by the bits they represent; a compressed code counts as the code, and decoding it spends gates;
values reconstructed inside the block spend gates. For decoding, whether cached keys and values cost fresh bits or gates
is a question of the cheapest admissible placement and reconstruction, not of which data the argument elects to
charge. The threaded read costs (`Slowdown.Threading.Threaded`, `Slowdown.Assumptions.WeightsIncompressibleSlots`), under which
`Slowdown.Guarantees.ThreadedReadsSlots` proves q(c, k) = (k/β)·max(a_out, w_out·k/(4·a_in·b_w)), assume read costs rather than
derive them; they are a candidate sufficient condition, not part of the repertoire.

### Part 3: the protocol forces most physical compute into those blocks

The protocol isn't what makes training hard; it makes the hardness matter. Three obligations, separate from parts 1
and 2:

**The device model**, the feasible set 𝓕: compute |A[X, I]| ≤ Φ_X·|I| for every location X and span I; hosts carry no
compute (a named assumption; without it host capacity joins Φ_U); links, memory and causality, which onsite reads; and
the inventory, Φ_U/Φ at most a stated share, an assumption about the world, since no registration covers unregistered
hardware.

**Protocol soundness.** Except on an event of probability at most δ = Σ_p δ_p plus the cryptographic terms, jointly with
acceptance, the run lies in 𝒜 = 𝓕 ∩ ⋂_p 𝒜_p (`Verity.Soundness`; the subprotocols' guarantees are the table under "The
guarantees to read first"):

- **SPOT:** F lies in the confidence set M_δ, which bounds the incorrect proof blocks in each size class, and
  with each class's block size the faulty share φ;
- **PoUW:** Φ_D ≥ (1 − φ)·Φ_cred − Φ_gap − Φ_bk, with each credited gate a distinct gate of A;
- **the inference-only policy:** every 𝓘_j is a (c, k)-partition;
- **one registration** across the subprotocols;
- **the utilization policy**, once it exists: u ≥ u_min;
- **onsite:** each server block, of at most c_S gates, reads at most k_S = k_wipe + (r_in + r_side)·Δ_wipe fresh bits.

**The accounting**, deterministic. Every counted multiplication of a successful computation inside A goes to exactly
one of two parts:

- an inference block I of the registered circuit's correct credited work whose effective fresh input k_I + k_{F,I} + k_{a,I}
  (its own fresh input, the bits incorrect proof blocks inject into it, and the advice bits its structure depends on) is
  within the range of part 2's assembly, contributing q_I;
- the remainder: unregistered hardware, registered hardware not running credited work, the incorrect proof
  blocks, the credit gap, the bookkeeping, blocks out of range, and multiplications split between a block and the rest.

Credit isn't counted twice, and padding isn't evidence that hardware ran anything. The remainder does at most ζ̄
counted multiplications per unit of its fleet-time, so Q_rem ≤ ζ̄·(Φ − Φ_D)·|J| (remote). ζ̄ is a justified ceiling,
not a reference's achieved rate: a reference execution shows what is feasible, not what is optimal. **Reference
efficiency**, ζ̄ = ζ_ref with ζ_ref = Ω_ref/C_ref the reference's weighted count over its fleet-time, is a hypothesis;
at peak, ζ̄ = ζ_ref/MFU₀.

### Part 4: so reaching the target takes more fleet-time

The **slowdown** slowdown(𝒢, 𝒜, η) is T_𝒢(η; 𝒜)/T_𝒢(η; 𝓕), T_𝒢(η; ·) the least fleet-time at which some computation in the set
reaches the target with probability above η, and **fleet-time** elapsed time times Φ, registered and unregistered.

**Remote.** A covered successful computation carries a weighted count of at least Ω_* (part 1; with every weight 1, the
plain count). The good blocks do at most Σ_I q_I (part 2), and the remainder at most Q_rem (part 3). Replacing the sum
by (q/c)·Φ_D·|J| needs the accounting to show that the qualifying blocks have exactly c gates and correspond one to one
to credited actual computation; until that is proved, Σ_I q_I is the safer form. With that conversion and a uniform
inference-block yield q, and f = 1 − Φ_D/Φ the **free share**: the part of the whole fleet's capacity, unregistered
hardware included, not doing correct credited work of the registered circuit,

$$ \Omega_* \;\le\; \Big(\frac{q}{c}\,\Phi_D + \bar\zeta\,(\Phi - \Phi_D)\Big)\,|J|
   \quad\Longrightarrow\quad
   \Phi\,|J| \;\ge\; \frac{\Omega_*}{\bar\zeta\,f + (q/c)\,(1 - f)}. $$

The denominator is measured: C_ref is the fleet-time at which the reference training algorithm reaches the target with
probability above η, which takes a seed sweep, not one run. It stands in for T_𝒢(η; 𝓕), which it bounds from above,
so the bound is relative to that reference. If f is bounded uniformly over 𝒜 (the utilization policy bounds it),

$$ \mathrm{slowdown} \;\ge\; \frac{\Omega_*}{C_{\mathrm{ref}}\,\big[\bar\zeta\,f + (q/c)\,(1 - f)\big]}, $$

and the bound holds except with probability η + δ: an accepted run reaches the target in less fleet-time only if it
lacks the covered structure, which coverage allows below T_max with probability at most η,
or lies outside 𝒜, which protocol soundness allows with probability at most δ
(part 3). Let Ω_ref be the reference's count in the same convention and ζ_ref = Ω_ref/C_ref. Under the required-count
floor Ω_* ≥ Ω_ref/α,

$$ \mathrm{slowdown} \;\ge\; \frac{1}{\alpha\,\big[(\bar\zeta/\zeta_{\mathrm{ref}})\,f + y\big]}, \qquad
   y = \frac{q}{c\,\zeta_{\mathrm{ref}}}\,(1 - f), $$

y the yield of correct credited work, as a share of the reference's rate. The ratio ζ̄/ζ_ref keeps the reference's achieved rate apart from the ceiling on every
residual computation; only reference efficiency (ζ̄ = ζ_ref) reduces the bound to 1/(α·[f + y]). The unregistered share
s ≤ f limits what this bound can certify, to at most 1/(α·(ζ̄/ζ_ref)·s); without a matching construction it says
nothing about the actual slowdown. Without part 2, q/c could reach ζ̄ and
the bound falls to Ω_*/(ζ̄·C_ref), no slowdown at all: part 2 is what keeps the registered circuit's credited work from being training.

**Onsite.** As remote, except that each registered server's remainder is capped per server block: a server block of at
most c_S gates whose effective fresh input k_S is within the assembly's range does at most q_S of the weighted count,
its inference blocks and its remainder together. When k_S is large enough for a server block to hold a token's whole
path, q_S bounds nothing, and the available onsite bound reduces to the remote bound.

### What the argument doesn't assume

None of these is assumed silently; each would restate the conclusion:

- that a large final model is hard to compartmentalize: large state can have a short generator, or be used without
  repeated expensive crossings;
- that every activation carries β_x new bits: some are cheaply rebuilt from R and the tokens, others share information
  with held weights or upstream values. Activation hardness states an activation bound as a named hypothesis, and the
  dependency assemblies need none;
- that weights and activations pay independent additive costs: they can describe one another or come from the same
  small input. Joint hardness states it as a named hypothesis;
- that because a whole active path doesn't fit, the local bound holds: that rules out one strategy, not recomputation,
  partial paths, compression or other representations;
- that the reference's achieved rate is a ceiling on every method;
- that nothing derives the capability within the claimed time.

### Where each step stands

| Step | Lean | Status |
|---|---|---|
| The actual circuit | `ResourceAccounting.Placed`, `ResourceAccounting.Placed.region` | Defined |
| Registered objects | `Verity.Circuit`, `Verity.Partition`, `Verity.Partition.IsCK`, `Verity.RegisteredCircuit`, `Verity.Committed`; the site and its registration log, `Verity.Site` and `Verity.Registration`; B, a_j and loc_j not yet in Lean | Partly defined |
| Coverage | not in Lean | Open |
| Lemma 1 | `Verity.Guarantees.BlockDescription` | Proved |
| Information premises | not in Lean | Open |
| Structure | not in Lean | Open |
| The repertoire | not in Lean | Open |
| Theorem 3 | `Verity.Guarantees.Counting` | Proved |
| The threaded refinement | `Slowdown.Threading.Threaded`, `Slowdown.Assumptions.WeightsIncompressibleSlots`, `Slowdown.Guarantees.ThreadedReadsSlots` | Proved for the circuit in hand under assumed read costs |
| Device model | `ResourceAccounting.Placed.ComputeRate`, `ResourceAccounting.Placed.Links`, `ResourceAccounting.Actual.Run.Memory`, `ResourceAccounting.Placed.Causal`; hosts carry no compute, `OneClock` and the inventory not yet in Lean | Defined; three premises unstated |
| The composites | `Core.Remote.protocol`, `Core.Onsite.protocol`, `Properties.Composition.AcceptMeans` | Proved for the product rule `check`, which both run |
| The utilization policy | not yet in Lean | Not a policy yet |
| Protocol soundness | `Verity.soundness_of_subprotocols`, `Verity.remote_soundness_of_subprotocols` | Proved from each subprotocol's target, each a hypothesis until discharged (`Properties/Verity/README.md`) |
| SPOT | `Flock.Guarantees.SampledKSLiveV3`, `Claims.Sampling.RelS` | Proved; the step from F ∈ M_δ to the credit-weighted φ is open |
| PoUW | `ResourceAccounting.Guarantees.Compose.CircuitCredit` | Proved; nothing derives Φ_D from it, or shows each credited gate distinct |
| The inference-only policy | `InferenceOnlyCheck.Properties.SecurityProofs.DescWitnesses`, `InferenceOnly.CompliesRate`, `InferenceOnly.Complies` | Proved at its rate, with each block within (c, k) on the unrolled check's verdict (the lemma `InferenceOnlyCheck.Properties.SecurityProofs.refines`); the step to a (c, k)-partition of the registered circuit itself is open, and k_F (what incorrect proof blocks inject) and k_a (the advice's share) are unbounded |
| Onsite's k_S | `Pous.Guarantees.StreamedWipe`, `NetTiming.Guarantees.MonitoringPeriodLeakAccepted` | Proved per wipe and per monitoring period, in that order; nothing composes them into k_S |
| Accounting | the assignment of a run's counted multiplications not yet in Lean | Open |
| Rate ceiling ζ̄ | the inline hypotheses of `Slowdown.Guarantees.SlowdownRemote`; a named Prop not yet in Lean | Open |
| The floor | not in Lean | Open |
| Slowdown | not in Lean | Open |
| The bounds | `Slowdown.Guarantees.SlowdownRemote`, `Slowdown.Guarantees.SlowdownThreadedSlots` | Proved as arithmetic over inline hypotheses, not over the definition above |
| The security argument, at any sets of computations | `Verity.Narrowing`, `Verity.Narrowing.Enforces`, `Verity.Guarantees.Composed`, `Verity.Guarantees.Stands`, `Verity.Guarantees.Sampled`, `Verity.Guarantees.OwnCoins`, `Verity.Guarantees.Argument`, `Verity.Guarantees.Passes` | Proved and not in the lock (`Verity.SecurityProofs.Composed`, `Stands`, `Sampled`, `OwnCoins`, `Argument`, `Passes`). A subprotocol is a verdict, an admissible set and an error, and enforces the set in `Verity.Sound`; guarantees compose together, behind a verdict and on a sample with their errors added, a guarantee over a part's own coins is one over the run's, and the argument takes a guarantee and `H ∩ 𝒜 ∩ B = ∅` to a bound on accepting a feasible, prohibited computation (`Definitions/DESIGN.md`) |
| Feasible, accounted for, not prohibited | `Slowdown.Security.H`, `Slowdown.Security.A`, `Slowdown.Security.B`, `Slowdown.Guarantees.Secure`, `Slowdown.Guarantees.RunAccounted`, `Slowdown.Guarantees.RunSecure`, `Slowdown.Security.Prohibited`, `Slowdown.Security.SharesAtMost`, `Slowdown.Guarantees.TrainingBounded`, `Slowdown.Guarantees.SystemSecure`, `Slowdown.Guarantees.WorkBounded`, `Slowdown.Guarantees.MemoryBounded`, `Slowdown.Guarantees.WorkSecure`, `Slowdown.Security.WorkWithin`, `Slowdown.SecurityProofs.RunComplete`, `Slowdown.SecurityProofs.held_slot`, `Slowdown.SecurityProofs.pous_slot`, `Slowdown.SecurityProofs.work_slot`, `Slowdown.SecurityProofs.w1_slot`, `Slowdown.SecurityProofs.delivered_slot`, `Slowdown.SecurityProofs.poub_slot`, `Slowdown.SecurityProofs.secure_compute`, `Slowdown.SecurityProofs.secure_bandwidth`, `Slowdown.SecurityProofs.secure_capacity`, `Slowdown.SecurityProofs.secure_device` | `Secure` is proved over the run at any training bound that holds (`Slowdown.Security.Training`, with `Training.Holds` its one obligation; the fit bound is `Training.fit`, sound by `fit_holds`), and in the lock with its witnesses (its premises hold together, and it is false with any one of the feasible set, the audits' amounts, the count or the training bound's proof dropped). That training puts a run in `B` is a premise. `H` is four clauses, each a set: latency (`Causal`), the compute rate (`WorkWithin`), memory on what is held (`HeldWithin`), the links (`DeliveredWithin`). `Secure` is `M ∈ H hw ∧ M ∈ A F … → M ∉ B F tb sh Y`; `A` and `B` read the frame and no hardware, so the hardware and the training bound are chosen after a run has established `M ∈ A`. `TrainingBounded` is `Secure` with what training shares as a set and not a parameter of `B`: `M ∈ H hw ∧ M ∈ A F … ∧ M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y`, proved and not in the lock; `SystemSecure` is it at any list of narrowings that enforce their admissible sets. `WorkBounded` is the statement where work is all that is accounted for, `M ∈ WorkWithin hw ∧ M ∈ WorkAtLeast F i j x_w ∧ M ∈ SharesAtMost F tb sh → M ∉ Prohibited F tb Y` at a count at least the unaccounted work: it assumes the compute rate alone and no training bound's proof, its premises hold together and it is false with any one dropped (`WorkBounded_honest`, `WorkBounded_nontrivial` and three more), and `WorkSecure` is it at a list that gives only work. `MemoryBounded` is the statement where the memory and bandwidth audits cover every window: it assumes latency, memory and the links and nothing of compute, at a count at least the training bound's at the unaccounted bits, with its premises holding together and the statement false without the memory clause or the links' (`MemoryBounded_honest`, `MemoryBounded_nontrivial`, `MemoryBounded_nontrivial_delivered`). All are proved and not in the lock (`Definitions/DESIGN.md`). `RunAccounted` is that statement over a run's coins, in `Verity.Sound`, and in the lock with its witnesses: where each of the four audits is sound for its clause of `A` at each window it covers, at the amounts it certifies at the outcome, the verifier accepts a run whose computation is outside `A` with probability at most the audits' errors added over the windows. `RunSecure` is `Secure` applied to it, at a hardware every outcome's computation is feasible on: the same bound on accepting a run whose computation is in `B`. The four soundness premises are the audits' slots. Three are filled, proved and not in the lock, at the run of the audits' coins and where the audit's schedule is the one the run induces on the device: memory's by the capacity audit's per-run guarantee over one tick (`held_slot`; `pous_slot` from `periodCapacity`), work's by the compute audit's on the priced sum (`work_slot`; `w1_slot` from Pearl-C's gap property at W1 priced), bandwidth's by the bandwidth audit's (`delivered_slot`; `poub_slot` from `BandwidthOfAuditPerRun`). The count's slot has no audit: it is filled at the links' capacity. `RunComplete` is the union bound for a strategy each audit accepts, proved and not in the lock. The three are the security argument's rules at the audits' slots: `RunAccounted` is `Verity.Guarantees.Composed` at a subprotocol for each clause of `A` at each window, `RunSecure` is `Verity.Guarantees.Argument` at it with `Secure`, and `RunComplete` is `Verity.Guarantees.Passes` at the four audits. `secure_compute`, `secure_bandwidth`, `secure_capacity` and `secure_device` are `RunSecure` at these slots on a frame of one device; the bandwidth audit is on another server (the chip) than work and memory (the device), so no frame of one server takes all three audits' amounts |

## Three trees

Each tree's README has its import rule, which the lock's `layers` and `trees` hold, and its areas:
[`Definitions/`](Definitions/README.md) (package `security`), the spec; [`Properties/`](Properties/README.md)
(`security_properties`), statements about the code's Lean functions; and [`Proofs/`](Proofs/README.md)
(`security_proofs`), every proof.

## What outside code may do

Outside code may run the Lean check on the packages, read a file here as data (a lock, or Lean a test holds its Python
to) and build or run Lean in a package's Lake environment. No outside package requires them
(`tests/test_lean_packages.py`), and a generated file is written only by the generator its header names. Today:

- Lean files importing `Proofs.*` and the programs that build or run them: the one list is in `Proofs/README.md`.
- The NCP pin's command in `tools/check/pins.py` builds and runs Lean in `security`'s environment.
- Generators: `machine-model lean-headline` and `machine-model --device DEVICE sheet --lean`
  (the second prints `Sheets/`); `tests/verity/circuits/ops/test_lean_fp32_vectors.py`; `fp8atom_vectors.py`,
  `h1t_vectors.py` and `row_prims_vectors.py` in `verity/protocols/accounting/compute/pouw/verifier/lean/scripts/`.

## The lock

Each package's `lean-audit.json` is its lock. What it records and what the Lean check (`tools/verity/lean/check.py`)
refuses are AGENTS.md's (its Lean section). Beside each guarantee's statement and premises, the lock keeps a SHA-256 hash
of its type and, per module, a digest of every definition the statements read, and each listed `Prop` with an owner and
its definition's digest. A named assumption is declared in `Definitions/Assumptions.lean` (`assumptions_module`) or
under it; `Properties`' lock also lists `Properties/Assumptions.lean`, for one stated over the code, which the spec
can't import. The check also fails when:

- a statement reads a definition outside the spec, or breaks `layers` or `trees`;
- a claim definition lacks its witnesses: a theorem that it fails at a toy instance, and one per deployed record that its
  checkable antecedents hold there;
- a guarantee `deployed` lists has no honest witness: a guarantee is called deployed only while a theorem shows an
  honest run accepted;
- a record, or a deployed guarantee's `trust_gap` entry, no longer matches the build.

A changed record means a guarantee now says something else. When one lands, the statement before and after is shown
with each changed definition's source; nothing waits on it, and a guarantee that only moved shows none.

## The guarantees to read first

**Protocol soundness** is one theorem (Start here, item 4), the union bound over a composite's subprotocols at its
compiled verifier. Start at `Properties/Verity/README.md`: the statement, the subprotocols each composes, how to read it
and what it rests on.

The table lists the subprotocols' own guarantees, each in its own form; each is proved under `Proofs/`. A status names
what the lock records: named assumptions, open premises (with issue and due date there), domain hypotheses, a missing witness.

| Subprotocol | Guarantee | Status |
|---|---|---|
| SPOT | `Flock.Guarantees.SampledKSLiveV3` (Start here, item 1) | Proved from the open premise `RecordCustodyZKJPLaw` (in the trust base, provisionally) and the named assumptions `UniformRandomBytes` and SHA-512's collision resistance (`SHA512CRStrict`, `SHA512CRExpected`) at its finders; `RecordCustodyZKJ` is read, not taken. No nontrivial witness (unwitnessed) |
| PoUW | `Properties.Pouw.MonitoringPeriod.H1CheckedCreditMonitoringPeriod`, the instance at the deployed H1 tile unit of the general `CheckedCreditMonitoringPeriod` (both in `Properties/lean-audit.json`), `Properties/Pouw/MonitoringPeriod.lean` | Proved from open premises alone: `ServiceSound`, `SampleIsCoin`, `SaltIsLiveCoin`, `RegisteredBeforeDraw`, `StagedPins`, `UnitFixed`, `OperandHMu`, `ReceiptLuckAt`, `GuessLuckAt`, `EveryExecutionPhase`, `PrefixOf`, `Scope`. The deployed path doesn't meet `SaltIsLiveCoin` yet, and no served path meets `AcceptedLive` (credit only after `verity-verify-proof --zk --registered` accepts) |
| PoUS | `Pous.Period.PeriodHeld`, `Properties/Pous/Period.lean`; in the shared coin game, `Pous.Period.PeriodHeldSha512`, `Properties/Pous/PeriodGame.lean` | Proved from the open premises `DeviceModel` (the device model) and `P2RingAuditSecure` (a conjecture) and the named assumption `Instantiates` (`pous-ring-instantiation`); no honest witness (unwitnessed). The coin-game form adds the named assumption `Hash.Assumptions.Sha512Prf` at the memory attester's two tests (its `ε_prf` in the bound), the domain hypothesis `Fits` (the certificate's fit) and the open premise `ReadsNoPrimitive` (the run reads no primitive), with both witnesses |
| Bandwidth audit, PoUB's per-pass lemma | `ResourceAccounting.Guarantees.Remote.AuditRO`, `Definitions/Poub/Guarantees/RemotePass.lean` | Proved, in the random-oracle model |
| Network attestation | `NetTiming.Guarantees.MonitoringPeriodLeakAccepted`, `Definitions/Certifier/Guarantees/MonitoringPeriod.lean` | Proved from the open premises SPOT's `Claims.SamplingGeneric.Compiled.KS`, `CertifierRegisters`, `ScopeAcc` and `TrustedDevice` (in the trust base, provisionally) and the domain hypothesis `Claims.Sampling.CommitmentScheme.Binds`; no named assumption. Each execution phase is bounded alone, with no union over the period yet |
| Memory wipes | `Pous.Guarantees.StreamedWipe`, `Definitions/Pous/Guarantees/StreamedWipe.lean` | Proved; the PRF enters as its advantage term |
| PoUB | `Properties.Poub.Line.LineHeld`, `Properties/Poub/Remote/Line.lean` | Inside protocol soundness: its P2 audit (`Poub.P2Protocol`, on PoUS's store) is one of onsite's seven subprotocols, and `Verity.soundness_of_subprotocols` at `.onsite` takes its target, `BandwidthAuditSound`, as an open premise. In its own form it is proved from open premises alone: `Covered`, `Covers`, `IngressCounted`, `Paced` and `SketchBoundAt` of `ResourceAccounting.Remote.Held.Assumptions`, and `Counted`, `Live` and `Refused` of `ResourceAccounting.Remote.Sample.Assumptions` |

PoUW has other guarantees, outside protocol soundness.

## The remote protocol in Lean

Remote (`verity/protocols/run/verifier/remote`, `Core.Remote.protocol`) is the composite for an auditor with no devices at the
site. It composes three subprotocols, SPOT (one-stage v2; the recursive audit refused), PoUW's period check
(`verity/pouw/period/v1`) and the inference-only policy's check (`InferenceOnlyVerifier.Protocol`), and
accepts only when all three accept and the commitment binds them (`Properties.Composition`, proved), and only when the
policy and the one-stage audit commit to one record and every execution phase of the period names it as its Commit record
(`Core.Composition.tiedSame`, `Core.Remote.windows`). The composite of record, `Core.Remote.V1.protocol`, has Pearl+'s run
verdict in the period check's place, tied to that record (`Core.Remote.V1.run`, `Core.Remote.V1.executionPhase`).
Onsite (`Core.Onsite.protocol`, `verity/onsite/v1`) composes Pearl+'s run verdict under the same two ties
(`Core.Onsite.ties`) and adds PoUS, PoUB, network attestation and memory wipes, with PoUS and PoUB-P2 on one store.

- **Guarantees:** the table's SPOT row and PoUW's period guarantee,
  `Properties.Pouw.MonitoringPeriodJ10R.H1J10RCheckedCreditMonitoringPeriod`, both proved. Neither is stated yet as its target in
  `Verity.remote_soundness_of_subprotocols`, so the two compose by hand. At remote, SPOT's one-stage form is
  v2, which runs `verity-verify-proof --zk` on the sessions' files and reads the challenger's signed coins (v1, which takes
  verdicts as evidence, is refused); where v2 accepts, its session is in V5's event
  (`Verity.Sampled.checkBlobs_event`), which has a coupling.
- **The inference-only policy at remote** (`Properties.Remote.SecurityProofs.acceptInferenceOnly`, proved): remote's
  accept gives `InferenceOnlyHeld`, whose SPOT case is `StageHeld`, the one-stage form's. It has no clause for the
  two-stage form (levels 2), which the verifier refuses at registration; the two-stage case
  needs its own clause and its open premises.
- **Assumptions:** those guarantees' named assumptions, `UniformRandomBytes`, `RecordCustodyZKJ`, `SHA512CRStrict`,
  `SHA512CRExpected`, `TileServiceSound`, `TileSampleIsCoin`, `SaltIsLiveCoin`, `RegisteredBeforeDraw`, `UnitFixed` and
  `SharedNoiseLucks`. The challenger and the verifier both run on auditor devices. The challenger, which
  flips each coin after the commitment it challenges, is the one auditor-trusted device remote relies on
  (`trusted-device`); the verifier is the auditor's own check. Two premises about where the challenger runs are
  onsite's (`verity/protocols/proof/spot/verifier/README.md`): `CoinsConfidential`, the named Prop
  `Pouw.Assumptions.CoinsConfidential` (`Definitions/Pouw/Assumptions/Dither.lean`, in the lock, taken by
  `Pouw.Guarantees.Dither.FleetSound`), and `OneClock`, prose only.
  Remote's coin path is three assumptions over the challenger's log (`Definitions/Core/Challenger.lean`), stated in
  `Definitions/Core/Assumptions/Challenger.lean` and listed in the lock: the challenger logs every coin it releases
  (`ChallengerLogsCoins`), flips each only after what it samples is recorded (`FlipsAfterRecorded`), and the verifier
  reads coins only from that log (`VerifierReadsLog`). Under them a sample sampled with a logged coin misses a set fixed
  before it at most as often as the sampling design allows (`Verity.Guarantees.SampleAfterRecorded`, proved); none of
  remote's guarantees reads `CoinsConfidential`, and no `.lean` file defines `OneClock`.
- **Not the remote composite.** `ResourceAccounting.Remote` and `Properties.Poub.Remote` are PoUB
  (`verity/protocols/accounting/memory/poub/verifier`), which proves the bits a node read from its registered store; it is a subprotocol
  of onsite only.

## Building and checking

With the toolchain `lean-toolchain` pins:

~~~text
lake build   # in security/: the spec
lake build   # in security/Properties/, then security/Proofs/ (fetches ArkLib)
python3 tools/verity/lean/check.py security/   # from the repository root
~~~

The check audits `Proofs/` with the spec, from one build, and refuses a run that reserved less than its floor, printing
the command at its ask (`python3 tools/verity/lean/check.py --ask security/` prints it).
