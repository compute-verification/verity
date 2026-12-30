import Proofs.Constructions.FlockTyped.SoundSkeleton

/-! The three event counts of Flock's knowledge soundness bounded apart, (d) to (f), and the numbers (g), as named
Props; and the headline in shares from them and from `knowledge_sound` (`knowledge_sound_bounded`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (low : E → Nat)

/-- Every session's coins: the fresh run's draws without the seed. -/
def sessions {S : Constraints} (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) :
    List (SessionCoins E S) :=
  (Transfer.pairs points (Transfer.pairs coins coins)).map fun (p, r₁, r₂) => ⟨p, r₁, r₂⟩

/-- Two transcripts open one position of one level under one cap, both paths verifying, to different rows; at
    level 0 when `above` is false, above it when true. -/
def Collide [DecidableEq Digest] (S : Constraints) (above : Bool) (t t' : Transcript (E := E) (Digest := Digest) S) :
    Prop :=
  ∃ e ∈ sessionEntries lagrange skip pinned packing ω low S t, ∃ e' ∈ sessionEntries lagrange skip pinned packing ω low S t',
    (e.level ≠ 0) = above ∧ e.level = e'.level ∧ e.cap = e'.cap ∧ e.pos = e'.pos ∧
    e.opens node leaf saltBits = true ∧ e'.opens node leaf saltBits = true ∧ e.row ≠ e'.row

/-- **(d) Merkle binding**: two verifying entries of one position under one cap with different rows exhibit a collision
    of the leaf or of the node. Rests on the pattern of old `openCollPair_spec` (security/Proofs/Flock/Soundness/
    MerklePair.lean:55). Estimate: 250. Independent of everything but `opens`. -/
def MerkleBinding [DecidableEq Digest] : Prop :=
  ∀ e e' : Entry Digest, e.cap = e'.cap → e.lv = e'.lv → e.pos = e'.pos → e.opens node leaf saltBits = true →
    e'.opens node leaf saltBits = true → e.row ≠ e'.row →
    (∃ r s r' s', (r, s) ≠ (r', s') ∧ leaf r s = leaf r' s') ∨ ∃ a b a' b', (a, b) ≠ (a', b') ∧ node a b = node a' b'

/-- **(d) Broken, in pairs**: with seeds every `reruns` sessions' coins, the broken draws are at most `reruns` times the
    other reruns' draws times the pairs of sessions that collide at level 0 (a filled row is some rerun's verifying
    entry). Estimate: 80. With `MerkleBinding`, each such pair is a collision found. -/
def BrokenPairs [DecidableEq Digest] (S : Constraints) {Prover : Type} (run : Prover → Run (E := E) (Digest := Digest) S)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat) : Prop :=
  ∀ P : Prover,
    hits (Soundness.sessionDraws points coins (seqs (sessions points coins) reruns))
        (fun d => Broken lagrange skip pinned packing ω node leaf saltBits low S (d.2.map fun c => (c, run P c)) (d.1, run P d.1)) ≤
      reruns * (sessions points coins).length ^ (reruns - 1) *
        hits (Transfer.pairs (sessions points coins) (sessions points coins))
          (fun w => Collide lagrange skip pinned packing ω node leaf saltBits low S false (w.1, run P w.1) (w.2, run P w.2))

/-- **(e) Extraction**: with seeds every `reruns` sessions' coins, the lost draws are at most a share 2^d₀/(e·reruns),
    d₀ level 0's positions' bits: at each position, a fresh run opens it and none of `reruns` independent reruns does
    on at most a share 1/(e·reruns). Rests on `joint_tight` and `firstTable`
    (security/Proofs/Constructions/Flock/Table/Extract.lean:23), which are generic. Estimate: 700. Independent of the
    phases. -/
def Extraction [DecidableEq Digest] (S : Constraints) {Prover : Type} (run : Prover → Run (E := E) (Digest := Digest) S)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (reruns : Nat) : Prop :=
  ∀ P : Prover,
    (hits (Soundness.sessionDraws points coins (seqs (sessions points coins) reruns))
        (fun d => Lost lagrange skip pinned packing ω node leaf saltBits low S (d.2.map fun c => (c, run P c)) (d.1, run P d.1)) : ℝ) ≤
      (2 : ℝ) ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d / (Real.exp 1 * reruns) *
        (Soundness.sessionDraws points coins (seqs (sessions points coins) reruns)).length

/-- **(f) Unbound**, at the words `words P` (each level's the plurality of its verifying rows over the runs of P on
    one prefix of coins `before w l`, up to the level's cap): the unbound draws are at most a share c·√κ, κ the share of colliding pairs among `forks`, the pairs of runs
    on one prefix up to a level's cap (the typed conversation's order law gives them), by Cauchy–Schwarz over the
    prefixes. Rests on old Rewinding/RewindingCanon (security/Proofs/Core/Game/Rewinding.lean) and Expect. Estimate:
    600. The shape of `forks` and c are to be fixed against the conversation. -/
def UnboundShare [DecidableEq Digest] (S : Constraints) {Prover X : Type}
    (run : Prover → Run (E := E) (Digest := Digest) S) (before : Fin 2 → Nat → SessionCoins E S → X)
    (points : List (LinkPoints E S)) (coins : List (RepetitionCoins E S)) (seeds : List (List (SessionCoins E S)))
    (words : Prover → Fin 2 → Nat → X → Nat → List Word) (forks : List (SessionCoins E S × SessionCoins E S))
    (c : ℝ) : Prop :=
  ∀ P : Prover,
    (hits (Soundness.sessionDraws points coins seeds)
        (fun d => Unbound lagrange skip pinned packing ω node leaf saltBits low S
          (fun w l => words P w l (before w l d.1)) (d.1, run P d.1)) : ℝ) ≤
      c * Real.sqrt ((hits forks fun w => Collide lagrange skip pinned packing ω node leaf saltBits low S true
          (w.1, run P w.1) (w.2, run P w.2) : ℝ) / forks.length) * (Soundness.sessionDraws points coins seeds).length

/-- **(g) Numbers**: the count bound is at most 2^-205 of the draws, at the schedule's m (old `fast100`'s levels,
    security/Proofs/Flock/Soundness/Accounting/Fast100.lean, against E's `schedule m`). Estimate: 200. -/
def Numbers (e : Soundness.Errors) (L R K list : Nat) : Prop :=
  (e.bound L R K list : ℝ) ≤ (2 : ℝ) ^ (-205 : ℤ) * (L * R ^ 2 * K)

/-- Knowledge soundness holds at any weaker error. -/
theorem KnowledgeSound.weaken {Statement Witness Verifier Coins Seed Transcript Prover : Type}
    {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript} {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {within within' : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (h : KnowledgeSound relation verifier run accepts efficient within)
    (weaker : ∀ P x ev, within P x ev → within' P x ev) :
    KnowledgeSound relation verifier run accepts efficient within' :=
  let ⟨X, cheap, sound⟩ := h
  ⟨X, cheap, fun P x => weaker P x _ (sound P x)⟩

section headline
variable {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
  (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
  (constraints : CircuitStatement D commit → Constraints)

/-- **Flock's knowledge soundness in shares**: `knowledge_sound`'s counts with (d) to (g): the accepted draws with no
    extracted opening are at most 2^-205 of L·R²·K, plus `reruns` times the colliding level-0 pairs (each a collision
    by `MerkleBinding`), plus a share 2^d₀/(e·reruns) and a share c·√κ of the draws. -/
theorem knowledge_sound_bounded [DecidableEq E] [DecidableEq Digest] (s : CircuitStatement D commit) {Prover X : Type}
    (run : Prover → Run (E := E) (Digest := Digest) (constraints s))
    (before : Fin 2 → Nat → SessionCoins E (constraints s) → X)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s))) (reruns list : Nat)
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (Transcript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Soundness.Errors)
    (words : Prover → Fin 2 → Nat → X → Nat → List Word)
    (forks : List (SessionCoins E (constraints s) × SessionCoins E (constraints s))) (c : ℝ)
    (counts : Soundness.KnowledgeSoundness D eval commit constraints lagrange skip pinned packing ω node leaf saltBits
      low s run before points coins (seqs (sessions points coins) reruns) efficient e list)
    (broken : BrokenPairs lagrange skip pinned packing ω node leaf saltBits low (constraints s) run points coins
      reruns)
    (lost : Extraction lagrange skip pinned packing ω node leaf saltBits low (constraints s) run points coins
      reruns)
    (unbound : UnboundShare lagrange skip pinned packing ω node leaf saltBits low (constraints s) run before points
      coins (seqs (sessions points coins) reruns) words forks c)
    (numbers : Numbers e points.length coins.length (seqs (sessions points coins) reruns).length list) :
    let S := constraints s
    let draws := Soundness.sessionDraws points coins (seqs (sessions points coins) reruns)
    KnowledgeSound (Statement := Unit) (Prover := Prover) (fun _ a => Relation D eval commit s a) id
      (fun P c _ => ((c, run P c) : Transcript (E := E) (Digest := Digest) S))
      (fun _ t => t.2.any fun m => flock (lagrange := lagrange) (skip := skip) (pinned := pinned) (packing := packing)
        (ω := ω) (node := node) (leaf := leaf) (saltBits := saltBits) (low := low) (D := D) (commit := commit)
        (constraints := constraints) s m t.1) efficient
      (fun P _ event => (hits draws event : ℝ) ≤
        (2 : ℝ) ^ (-205 : ℤ) * (points.length * coins.length ^ 2 * (seqs (sessions points coins) reruns).length) +
        reruns * (sessions points coins).length ^ (reruns - 1) *
          (hits (Transfer.pairs (sessions points coins) (sessions points coins))
            (fun w => Collide lagrange skip pinned packing ω node leaf saltBits low S false (w.1, run P w.1) (w.2, run P w.2)) : ℝ) +
        (2 : ℝ) ^ ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩).d / (Real.exp 1 * reruns) * draws.length +
        c * Real.sqrt ((hits forks fun w => Collide lagrange skip pinned packing ω node leaf saltBits low S true
          (w.1, run P w.1) (w.2, run P w.2) : ℝ) / forks.length) * draws.length) := by
  dsimp only
  refine KnowledgeSound.weaken counts fun P x ev h => ?_
  have h₁ := (Nat.cast_le (α := ℝ)).mpr (h (words P))
  have b := (Nat.cast_le (α := ℝ)).mpr (broken P)
  push_cast at h₁ b
  have l := lost P
  have u := unbound P
  have n := numbers
  unfold Numbers at n
  refine h₁.trans ?_
  have := add_le_add (add_le_add (add_le_add n b) u) l
  refine this.trans (le_of_eq ?_)
  ring

end headline

end Constructions.FlockTyped
