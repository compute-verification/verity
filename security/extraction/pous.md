# PoUS: top layer

## What PoUS measures

PoUS (proof of useful space) establishes that the hardware held a stated number of bits of the registered values W
at each of k timed reads. A trusted encoder turns W, under an ideal primitive ω that setup samples, into a public part pp
and a code C of B blocks of ℓ bits; the memory attester draws k indices, one at a time, and accepts when each answer is
the true block and arrives before the deadline. The store is useful because C decodes to W. The memory wipe (`wipe`,
`StreamedWipe`) shares the directory but is a separate protocol and is out of scope here.

## 1. Dependency map

Which statement is PoUS's: the protocol's README names `Pous.Guarantees.P2SlackFamilyUncond`
(`Definitions/Pous/Guarantees/P2.lean`). The lock's `deployed` list names `Pous.SecurityProofs.StreamedWipe`, which is
the wipe. Every P2 row is about the abstract model `m1p` (independent forward-only permutations of `[0, p)`), not the
deployed P2; reaching P2 goes through the open conjectures `P2RingReducesToM1p` and `P2RingRoundSecure`.

"Used" is the transitive set of constants each proof reaches, read from the compiled oleans and grouped by file;
closures count repository modules only.

| guarantee (proof) | import closure | used |
| --- | --- | --- |
| `P2SlackFamilyUncond` (`PousMargin.fam_*`) | 55 files, 8,720 lines | 23 files, 4,595 lines |
| `P2SlackFamilyWide` (`PousP2Wide`) | 58, 9,194 | 25, 5,047 |
| `P2SlackFamilyFreeBlocksWide` | 58, 9,194 | 27, 5,177 |
| `P2RingAuditSecureOfReduces` (ring bridge, conditional) | 49, 5,857 | 24, 4,663 |
| `StreamedWipe` (the wipe, deployed) | 8, 964 | 8, 964 |
| `Obligation*` (mutable store to snapshot audit) | 149, 23,418, through PoUW, PoUB, Flock and the verifier packages | not built |
| `Proofs/Pous.lean` (all 72 guarantees) | 417, 120,308 | |

The used core of `P2SlackFamilyUncond`:

- The game: `Pous/Game/{Prob,Oracle}`, `Pous/Model/{Scheme,Audit,M1,M1p,Inc}`, `Pous/Accounting/{Params,LemmaA}`.
- The argument: `TrackA/A3Prime` (`a3_prime_lam`: the sequential audit passes with probability at most
  `((g−1)/B)^k + |Hist|·Γ` given Lemma A), `P2/Count` (Lemma A in M1, a compression count), `Thm1/Theorem1iTimed` and
  `Thm1/Theorem1iiSeq` (the game's plumbing), and `P2/{Rows,Domain,Margin}` (numerics at P2's prime and the `g`
  certificates).
- Whole files read for one or two lemmas: `Thm1/Theorem1iiiTimed` (489 lines) for `pr_or_le`, `Sanity` (256) for
  `pr_mono` and `seqAnswers.eq_2`, `P2/Cost` (240) for `MeetsWithSlack`, `Pous/Assumptions` for `LemmaA`.

## 2. The draft top layer

`experimental/security/Definitions/Protocols/PoUS.lean` (Mathlib-free) and `experimental/security/Properties/PoUS.lean`,
statements only, over Core's `Rounds.pous` and the shared pieces of `Properties/Interaction.lean`.

| declaration | what it is |
| --- | --- |
| `Primitive`, `Encoding` | the ideal primitive, and the trusted encoder with its public decoder |
| `Encoding.Decodes`, `Encoding.Compact X` | C decodes to W; `|C| ≥ |W|` and `|C| + |pp| ≤ X·|W|` |
| `Encoding.Outcome k` | one trial: ω, the encoder's coins, the k indices |
| `Request` | what each party asks: the prover its store; the attester each address and each reading (the true block, the time the answer took) |
| `Usage` | the model's report per read: bits kept when the read arrives, queries to ω, time taken |
| `Audit`, `Audit.Model` | the encoding, k, address width, the deadline, every trial exactly once (`uniform`); `Rounds.Model` at the setup, the trial and `Usage` |
| `Audit.protocol`, `answers` | `Rounds.pous` with the honest read and the deadline check; every request answered from the trial and the model's reported times |
| `accepted`, `Bounded` | ⟨P,V⟩ = 1 via `Model.Accepted`; at most Q queries per answer on every trial |
| `Sound S₀ Q ε` | `Security.Sound`: accepted while keeping at most S₀ bits at every read, within ε |
| `Useful honest S₀ Q X` | the store decodes and is compact; the honest program implements the prover's rounds within Q and is accepted on every trial, keeping more than S₀ bits at every read |
| `Private honest` | `Security.Private`: the verifier's view is a function of its verdict; no claim toward the attester |

Added to the shared layer: `Rounds.Model.Accepted` in `Properties/Interaction.lean` (section 3, item 1).

**W and pp are free, as deployed.** `AuditSecure`'s responder (`SeqResponderBy.step : Bits n → Bits t → …`) receives W
and pp, and only its state is bounded. What excludes re-encoding a block from W within the deadline is the per-answer
bound: in `m1p` block j is `Π_j⁻¹(W_j)` and the oracle answers forward queries only, so a block not kept must be found by
forward queries, and Lemma A counts those (`T = Q = 2^20` in `gammaM1`). Here the same bound is `Bounded Q`, read from
the model's report, and the deadline is the attester's reading of the model's time.

Checks: `bash check.sh --definitions`, `--security`, `--review` and `--accounting` pass.

## 3. Open questions

1. **Measurements come from the model (proposed, open).** The attester's clock measures the prover's program, so a
   trial's answer to a measurement request cannot be a free choice. The smallest extension, in one place:
   `Rounds.Model.Accepted`, where every request on a trial is answered by `answer : Trial → Usage → Answers I`, the
   trial and the program's reported usage. PoUB can reuse it with the receipt's time in its `Usage`. Not yet enforced:
   that only the attesters' requests read the usage.
2. **The model is fixed by the construction, and the lower layer must supply it.** `Sound` is per model, so a model
   with no programs makes it vacuous, and one that under-reports makes it false. The deployed game's model is the
   instance: a program is a preprocessor (any function of W, pp, C and ω) and per-read oracle algorithms over a kept
   state; its usage is the state's size at each read, the queries and the depth. Lowering `AuditSecure` is mapping
   `SeqResponderBy` into it.
3. **History is free in Rounds.** A deviating strategy sees every earlier address, as Exchange's prover did. The
   deployed responder can only carry history inside its S bits; `a3_prime_lam`'s union over `|Hist|` histories should
   cover the stronger form, to be checked one layer down.
4. **Soundness, not knowledge soundness.** The deployed proof is a compression count (Lemma A and a union over
   histories), not an extractor. A proof-of-retrievability form (an extractor reruns the program on chosen indices and
   recovers at least g blocks) would fit `Argument.KnowledgeSound`; Lemma A's encoding argument is that extractor in
   spirit.
5. **`Goals.Secure` doesn't bundle it.** Its `feasible` is on the actual computation; PoUS's bounds are on the
   program's usage. The statements stand separately, as PoUW's do.
6. **Privacy is toward the verifier only.** The attester sees the addressed blocks of C and each answer's time, which
   `trusted-device` covers. The verifier sends nothing, so zero knowledge against every verifier is the honest case.
7. **Validity for every k.** `Audit.protocol.valid = true` is not yet proved; a lemma for all k, which
   `deviate_valid` needs, is the first proof of the next layer.
8. **Not covered here:** the sampled setup's free blocks (`AuditSecureFree`), the mutable store (`Obligation*`),
   pooling over a period (`Period*`) and the time average (`Continuous*`, under `TimedINC`). Each is a transformation
   over the snapshot audit and becomes its own construction one layer down.

## What looks generic and should be hoisted

- `pr_mono`, `pr_or_le` and `pr_def` (`Proofs/Pous/Sanity`, `Thm1/Theorem1iiiTimed`, `Proofs/Pous/Prob`) to
  `Proofs/Core/Game/Coins.lean`.
- The sampled audit's bound from a per-run compression bound, `((g−1)/B)^k + |Hist|·Γ` (`a3_prime_lam`): the wipe's
  `bound` has the same shape, and PoUB's compression bound is the same kind of argument. One generic lemma, checked
  against `Accounting.byte_states` before choosing.
- `Rounds.Model.Accepted`, added in this change, for every audit whose attester measures the prover.
