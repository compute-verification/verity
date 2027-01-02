module

public import Proofs.Constructions.FlockTyped.Completeness
public import Proofs.Constructions.FlockTyped.MaskedSessionLaw

/-! Masked Flock's completeness, from the masked session's law and where its prover answers: the honest masked session is
rejected, or not sent, only on draws where a repetition's coins are degenerate or its β is zero
(`masked_completeness_of_drawn`), and over the uniform coins those are at most 2((m − 11)·|E| + 1) in |E|² of them
(`hits_maskedUnlucky`, `masked_completeness`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type}

/-- **A masked tape holds the salts**: its salt tape has both repetitions' leaves' bits, and each repetition's pads'
    salts, τ's and every committed column's, have `saltBits` bits. -/
def MaskedTape.Holds (saltBits : ℕ) {S : Constraints} (t : MaskedTape E S) : Prop :=
  tapeBits saltBits S ≤ t.salts.length ∧ ∀ r, (t.pads r).Salted saltBits

/-- A masking window supplies every required salt for both repetitions. -/
theorem window_holds [OfNat E 0] {S : Constraints} {sl : MaskSlot} {saltBits : ℕ}
    (t : Window E S sl saltBits) : (window t).Holds saltBits := by
  exact ⟨le_of_eq List.length_ofFn.symm, window_pads_salted t⟩

/-- A tape that holds the salts exists at every size: all its bits false, all its numbers `default`. -/
theorem maskedTape_holds [Inhabited E] (saltBits : ℕ) (S : Constraints) : ∃ t : MaskedTape E S, t.Holds saltBits :=
  ⟨⟨List.replicate (tapeBits saltBits S) false, fun _ => false, ⟨fun _ _ => default, fun _ _ => default⟩,
    fun _ => ⟨fun _ => default, fun _ => default, fun _ => default, fun _ => default,
      fun _ => List.replicate saltBits false, List.replicate saltBits false⟩⟩,
    by simp [MaskedTape.Holds, Pads.Salted]⟩

/-- A masked draw is well formed: both repetitions' coins have the deployed lengths, and its tape holds the salts. -/
def MaskedDrawn (saltBits : ℕ) (S : Constraints) (d : MaskedTape E S × MaskedSessionCoins E S) : Prop :=
  d.2.first.Fit ∧ d.2.second.Fit ∧ d.1.Holds saltBits

/-- The honest masked prover stops at a repetition's coins: degenerate, or β zero. -/
def Stops [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] {S : Constraints} (c : MaskedCoins E S) : Prop :=
  c.degenerate = true ∨ c.inner.β = 0

def MaskedUnlucky [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] {S : Constraints}
    (d : MaskedTape E S × MaskedSessionCoins E S) : Prop :=
  Stops d.2.first ∨ Stops d.2.second

/-- The mask slot's rank test fails at a draw's coins. Where the slot has fewer than 512 words it fails at every draw
    (`rankFails_few`); at the deployed field, at 1024 words or more inside the block, it fails on at most 4·m in 2^128
    of the uniform draws (`Deployed.rankFails_count`). -/
def RankFails [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] (packing : Packing E) (pinned : Fin 7 → E)
    {S : Constraints} (sl : MaskSlot) (d : MaskedTape E S × MaskedSessionCoins E S) : Prop :=
  maskRanked packing pinned S sl [d.2.first, d.2.second] = false

/-! ## The uniform coins -/

section draws
variable (elements : List E)

def everyInner : List (InnerCoins E) :=
  elements.flatMap fun ε => (seqs elements 10).flatMap fun b => elements.flatMap fun β =>
    (seqs elements innerQueries).map fun c => ⟨ε, b, β, c⟩

def maskedDraws (S : Constraints) : List (MaskedCoins E S) :=
  (everyRepetition elements (hiddenSchedule S.m) S).flatMap fun p => (Transfer.pairs (wides elements) (wides elements)).flatMap
    fun q => (everyInner elements).map fun i => ⟨p, q, i⟩

def everyMaskedSession (S : Constraints) : List (MaskedSessionCoins E S) :=
  (draws (draws elements (24 + S.blocksLog)) 2).flatMap fun p => (maskedDraws elements S).flatMap fun r₁ =>
    (maskedDraws elements S).map fun r₂ => ⟨p, r₁, r₂⟩

/-- **The uniform coins**, with each of `tapes`. -/
def maskedUniformDraws {S : Constraints} (tapes : List (MaskedTape E S)) : List (MaskedTape E S × MaskedSessionCoins E S) :=
  Transfer.pairs tapes (everyMaskedSession elements S)

end draws

section drawn
variable {elements : List E}

theorem fit_maskedDraws [Add E] [Mul E] [OfNat E 0] [OfNat E 1] {S : Constraints} {c : MaskedCoins E S}
    (mem : c ∈ maskedDraws elements S) : c.Fit := by
  simp only [maskedDraws, everyInner, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨p, hp, q, -, i, ⟨ε, -, b, hb, β, -, cs, hc, rfl⟩, rfl⟩ := mem
  exact ⟨fit_repetitionDraws hp, ((mem_seqs _).mp hb).1, ((mem_seqs _).mp hc).1⟩

theorem fit_maskedSession {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] {S : Constraints}
    {elements : List F} {c : MaskedSessionCoins F S} (h : c ∈ everyMaskedSession elements S) : c.Fit := by
  simp only [everyMaskedSession, List.mem_flatMap, List.mem_map] at h
  obtain ⟨_, _, _, ha, _, hb, rfl⟩ := h
  exact ⟨fit_maskedDraws ha, fit_maskedDraws hb⟩

theorem drawn_maskedUniform [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (saltBits : ℕ) {S : Constraints}
    (tapes : List (MaskedTape E S)) (held : ∀ t ∈ tapes, t.Holds saltBits) :
    ∀ d ∈ maskedUniformDraws elements tapes, MaskedDrawn saltBits S d := by
  intro d mem
  simp only [maskedUniformDraws, Transfer.pairs, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨t, ht, c, hc, rfl⟩ := mem
  obtain ⟨first, second⟩ := fit_maskedSession hc
  exact ⟨first, second, held t ht⟩

end drawn

section rank
variable [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E]

theorem length_eliminate {j : ℕ} {rows rest : List (List Bool)} (h : eliminate j rows = some rest) :
    rest.length + 1 = rows.length := by
  unfold eliminate at h
  have split := List.length_eq_length_filter_add (l := rows) (fun r : List Bool => r.getD j false)
  revert h split
  cases rows.filter (·.getD j false) with
  | nil => intro h; cases h
  | cons p ps =>
    intro h split
    cases h
    simp only [List.length_cons] at split
    simp only [List.length_append, List.length_map]
    omega

/-- Independent columns need as many rows. -/
theorem le_of_columnsIndependent : ∀ (j n : ℕ) (rows : List (List Bool)), columnsIndependent j n rows = true →
    n ≤ rows.length
  | _, 0, _, _ => Nat.zero_le _
  | j, n + 1, rows, h => by
    rw [columnsIndependent] at h
    cases e : eliminate j rows with
    | none => simp [e] at h
    | some rest =>
      simp only [e] at h
      have := le_of_columnsIndependent (j + 1) n rest h
      have := length_eliminate e
      omega

/-- **Fewer than 512 slot words fail the rank test** at every draw: both repetitions' four claims need 512 independent
    columns. -/
theorem rankFails_few (packing : Packing E) (pinned : Fin 7 → E) {S : Constraints} (sl : MaskSlot)
    (few : (sl.words S).length < 512) (d : MaskedTape E S × MaskedSessionCoins E S) : RankFails packing pinned sl d := by
  unfold RankFails
  cases h : maskRanked packing pinned S sl [d.2.first, d.2.second]
  · rfl
  · rw [maskRanked, independentColumns_eq] at h
    have := le_of_columnsIndependent _ _ _ h
    simp only [List.flatMap_cons, List.flatMap_nil, MaskedCoins.maskPoints, List.length_append, List.length_cons,
      List.length_nil, List.length_map] at this
    omega

end rank

/-! ## The count -/

section count
variable {F : Type} [Field F] [DecidableEq F] (elements : List F) (nodup : elements.Nodup)

omit [DecidableEq F] in
include nodup in
/-- **β**: zero on at most one in |elements| of the inner argument's coins. -/
theorem hits_betaZero : hits (everyInner elements) (fun i => i.β = 0) * elements.length ≤ (everyInner elements).length := by
  set L := (seqs elements innerQueries).length
  set B := (seqs elements 10).length
  have inner : ∀ b : List F, ∀ ε : F, hits (elements.flatMap fun β => (seqs elements innerQueries).map fun c =>
      (⟨ε, b, β, c⟩ : InnerCoins F)) (fun i => i.β = 0) ≤ L :=
    fun b ε => by
      rw [hits_reads elements _ L (fun β => β = 0) _ (fun _ => List.length_map _) fun β i mem => by
        simp only [List.mem_map] at mem
        obtain ⟨_, -, rfl⟩ := mem
        rfl]
      simpa using Nat.mul_le_mul_right L (hits_value elements nodup 0)
  have len : (everyInner elements).length = elements.length * (B * (elements.length * L)) := by
    rw [everyInner, length_flatMap_const _ _ (B * (elements.length * L)) fun _ =>
      length_flatMap_const _ _ _ fun _ => length_flatMap_const _ _ _ fun _ => List.length_map _]
  have count : hits (everyInner elements) (fun i => i.β = 0) ≤ elements.length * (B * L) :=
    Common.hits_flatMap _ _ _ _ fun ε _ => Common.hits_flatMap _ _ _ _ fun b _ => inner b ε
  rw [len]
  calc _ ≤ elements.length * (B * L) * elements.length := Nat.mul_le_mul_right _ count
    _ = _ := by ring

theorem stops_cover {S : Constraints} {c : MaskedCoins F S} (h : Stops c) :
    OuterOne c.plain ∨ independent c.pair = false ∨ c.inner.β = 0 := by
  rcases h with h | h
  · simp only [MaskedCoins.degenerate, Bool.or_eq_true, List.any_eq_true, decide_eq_true_eq, Bool.not_eq_true'] at h
    rcases h with ⟨i, -, h⟩ | h
    · exact Or.inl ⟨i, h⟩
    · exact Or.inr (Or.inl h)
  · exact Or.inr (Or.inr h)

include nodup in
/-- **One masked repetition**: the honest prover stops at no more than (m − 11)·|elements| + 1 in |elements|² of its coin
    tuples: m − 13 outer coordinates and β, each one value in |elements|, and the pair, |elements| + 1 in |elements|². -/
theorem hits_stops (S : Constraints) :
    hits (maskedDraws elements S) Stops * elements.length ^ 2 ≤
      ((S.m - 13 + 2) * elements.length + 1) * (maskedDraws elements S).length := by
  set reps := everyRepetition elements (hiddenSchedule S.m) S
  set pairs := Transfer.pairs (wides elements) (wides elements)
  set inner := everyInner elements
  set q := elements.length
  have lp : ∀ p : RepetitionCoins F S, (pairs.flatMap fun x => inner.map fun i => (⟨p, x, i⟩ : MaskedCoins F S)).length =
      pairs.length * inner.length := fun p => length_flatMap_const _ _ _ fun _ => List.length_map _
  have len : (maskedDraws elements S).length = reps.length * (pairs.length * inner.length) :=
    length_flatMap_const _ _ _ lp
  have A : hits (maskedDraws elements S) (fun c => OuterOne c.plain) = hits reps OuterOne * (pairs.length * inner.length) :=
    hits_reads _ _ _ _ _ lp fun p c mem => by
      simp only [List.mem_flatMap, List.mem_map] at mem
      obtain ⟨_, -, _, -, rfl⟩ := mem
      rfl
  have B : hits (maskedDraws elements S) (fun c => independent c.pair = false) =
      reps.length * (hits pairs (fun x => independent x = false) * inner.length) := by
    rw [maskedDraws, hits.flatMap, List.map_congr_left fun p _ => hits_reads pairs _ inner.length (fun x => independent x = false) _
      (fun _ => List.length_map _) fun x c mem => by
        simp only [List.mem_map] at mem
        obtain ⟨_, -, rfl⟩ := mem
        rfl, sum_const]
  have C : hits (maskedDraws elements S) (fun c => c.inner.β = 0) = reps.length * (pairs.length * hits inner fun i => i.β = 0) := by
    rw [maskedDraws, hits.flatMap, List.map_congr_left fun p _ => by
      rw [hits.flatMap, List.map_congr_left fun x _ => hits_map _ _ _,
        List.map_congr_left (g := fun _ => hits inner fun i => i.β = 0) fun x _ => rfl, sum_const], sum_const]
  have cover := Nat.le_trans (hits.mono _ fun c h => stops_cover h)
    (Nat.le_trans (hits.split (maskedDraws elements S) (c := fun c => independent c.pair = false ∨ c.inner.β = 0)
      fun _ h => h) (Nat.add_le_add_left (hits.split _ fun _ h => h) _))
  rw [A, B, C] at cover
  have a := hits_outerOne elements nodup (hiddenSchedule S.m) S
  have b := hits_dependent elements nodup
  have c := hits_betaZero elements nodup
  rw [len]
  calc hits (maskedDraws elements S) Stops * q ^ 2
      ≤ (hits reps OuterOne * (pairs.length * inner.length) +
        (reps.length * (hits pairs (fun x => independent x = false) * inner.length) +
          reps.length * (pairs.length * hits inner fun i => i.β = 0))) * q ^ 2 := Nat.mul_le_mul_right _ cover
    _ = hits reps OuterOne * q * (q * pairs.length * inner.length) +
        reps.length * inner.length * (hits pairs (fun x => independent x = false) * q ^ 2) +
        reps.length * pairs.length * q * ((hits inner fun i => i.β = 0) * q) := by ring
    _ ≤ (S.m - 13) * reps.length * (q * pairs.length * inner.length) +
        reps.length * inner.length * ((q + 1) * pairs.length) + reps.length * pairs.length * q * inner.length := by
        gcongr
    _ = _ := by ring

include nodup in
/-- **The count**: the honest masked prover stops at no more than 2((m − 11)·|elements| + 1) in |elements|² of the
    uniform coins, with any tapes. -/
theorem hits_maskedUnlucky {S : Constraints} (tapes : List (MaskedTape F S)) :
    hits (maskedUniformDraws elements tapes) MaskedUnlucky * elements.length ^ 2 ≤
      2 * ((S.m - 13 + 2) * elements.length + 1) * (maskedUniformDraws elements tapes).length :=
  hits_either _ _ _ (fun p a b => (⟨p, a, b⟩ : MaskedSessionCoins F S)) MaskedSessionCoins.first
    MaskedSessionCoins.second (fun _ _ _ => rfl) (fun _ _ _ => rfl) Stops _ _ (hits_stops elements nodup S)

end count

/-! ## The reduction, and the headline -/

section reduction
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
  (pinned : Fin 7 → F) (facts : ∀ z, SkipFacts lagrange skip.nodes z (skip.vanishing z) (skip.other z))
  (fixed : ∀ i, pinned i ≠ 1) (packing : Packing F) (pf : PackingFacts packing) (ω : ℕ → F) (padding : F)
  {Digest : Type} [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F) (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (encode : (s : DecidedStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : DecidedStatement D commit → MaskSlot)

include facts fixed pf in
/-- **The reduction**: on well-formed draws, the honest masked session is rejected, or not sent, only where a
    repetition's coins are degenerate or its β is zero, or the mask slot's rank test fails. The constraints must not
    read the mask slot. -/
theorem masked_completeness_of_drawn (correct : EncodeCorrect D eval commit constraints encode)
    (s : DecidedStatement D commit) (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (draws : List (MaskedTape F (constraints s) × MaskedSessionCoins F (constraints s)))
    (drawn : ∀ d ∈ draws, MaskedDrawn saltBits _ d) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s draws (hits draws fun d => MaskedUnlucky d ∨ RankFails packing pinned (slot s) d) := by
  intro _ a rel
  refine hits.mono_mem draws fun d mem rejected => ?_
  by_contra lucky
  simp only [MaskedUnlucky, Stops, RankFails, not_or, Bool.not_eq_true] at lucky
  obtain ⟨⟨⟨d₁, β₁⟩, d₂, β₂⟩, ranked⟩ := lucky
  have hst : d.2.stops packing pinned (slot s) = false := by
    simp only [MaskedSessionCoins.stops, MaskedCoins.stops, ranked, d₁, d₂, Bool.not_true,
      decide_eq_false β₁, decide_eq_false β₂, Bool.or_false]
  obtain ⟨f₁, f₂, long, padded⟩ := drawn d mem
  have salted := salted_of_length saltBits (maskedWitness D commit constraints encode slot s a d.1) long
  obtain ⟨m, sent⟩ := Option.isSome_iff_exists.mp (masked_session_answers lagrange skip pinned facts fixed packing pf ω
    padding node leaf tauLeaf saltBits point low D commit constraints encode slot s a d.1 d.2 (correct s a rel) unread h1 h2
    f₁ f₂ salted padded hst)
  have accepted := masked_session_correct lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits
    point low D commit constraints encode slot s a d.1 d.2 m (correct s a rel) unread h1 h2 f₁ f₂ salted padded
    sent
  exact rejected (by dsimp only [id]; rw [sent, Option.map_some, accepted])

include facts fixed pf in
/-- **Completeness**: over the uniform coins of a list `elements` of distinct numbers, with any tapes that hold the salts
    (`MaskedTape.Holds`), the honest masked session is rejected, or not sent, on at most 2((m − 11)·|elements| + 1)·N /
    |elements|² of the N draws, and those where the mask slot's rank test fails. -/
theorem masked_completeness (elements : List F) (nodup : elements.Nodup) (nonempty : elements ≠ [])
    (correct : EncodeCorrect D eval commit constraints encode) (s : DecidedStatement D commit)
    (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (tapes : List (MaskedTape F (constraints s))) (held : ∀ t ∈ tapes, t.Holds saltBits) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s (maskedUniformDraws elements tapes)
      (2 * (((constraints s).m - 13 + 2) * elements.length + 1) * (maskedUniformDraws elements tapes).length /
        elements.length ^ 2 + hits (maskedUniformDraws elements tapes) (RankFails packing pinned (slot s))) :=
  fun x a rel => Nat.le_trans (masked_completeness_of_drawn lagrange skip pinned facts fixed packing pf ω padding node leaf
    tauLeaf saltBits point low D eval commit constraints encode slot correct s unread h1 h2 _
    (drawn_maskedUniform saltBits tapes held) x a rel)
    (Nat.le_trans (hits.split _ fun _ h => h) (Nat.add_le_add_right
      (hits.of_rate _ (Nat.pow_pos (List.length_pos_iff.mpr nonempty)) (hits_maskedUnlucky elements nodup tapes)) _))

end reduction

end Constructions.FlockTyped
