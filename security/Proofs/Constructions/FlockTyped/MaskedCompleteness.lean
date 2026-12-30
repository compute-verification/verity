import Proofs.Constructions.FlockTyped.Completeness
import Proofs.Constructions.FlockTyped.MaskedSessionLaw

/-! Masked Flock's completeness, from the masked session's law and where its prover answers: the honest masked session is
rejected, or not sent, only on draws where a repetition's coins are degenerate or its β is zero
(`masked_completeness_of_drawn`), and over the uniform coins those are at most 2((m − 11)·|E| + 1) in |E|² of them
(`hits_maskedUnlucky`, `masked_completeness`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

variable {E : Type}

/-- A masked draw is well formed: both repetitions' coins have the deployed lengths, and the salts hold both
    repetitions'. -/
def MaskedDrawn (saltBits : ℕ) (S : Constraints) (d : MaskedTape E S × MaskedSessionCoins E S) : Prop :=
  d.2.first.Fit ∧ d.2.second.Fit ∧ tapeBits saltBits S ≤ d.1.salts.length

/-- The honest masked prover stops at a repetition's coins: degenerate, or β zero. -/
def Stops [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] {S : Constraints} (c : MaskedCoins E S) : Prop :=
  c.degenerate = true ∨ c.inner.β = 0

def MaskedUnlucky [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [DecidableEq E] {S : Constraints}
    (d : MaskedTape E S × MaskedSessionCoins E S) : Prop :=
  Stops d.2.first ∨ Stops d.2.second

/-! ## The uniform coins -/

section draws
variable (elements : List E)

def innerDraws : List (InnerCoins E) :=
  elements.flatMap fun ε => (seqs elements 10).flatMap fun b => elements.flatMap fun β =>
    (seqs elements innerQueries).map fun c => ⟨ε, b, β, c⟩

def maskedDraws (S : Constraints) : List (MaskedCoins E S) :=
  (repetitionDraws elements (hiddenSchedule S.m) S).flatMap fun p => (Transfer.pairs (wides elements) (wides elements)).flatMap
    fun q => (innerDraws elements).map fun i => ⟨p, q, i⟩

def maskedSessionDraws (S : Constraints) : List (MaskedSessionCoins E S) :=
  (draws (draws elements (24 + S.blocksLog)) 2).flatMap fun p => (maskedDraws elements S).flatMap fun r₁ =>
    (maskedDraws elements S).map fun r₂ => ⟨p, r₁, r₂⟩

/-- **The uniform coins**, with each of `tapes`. -/
def maskedUniformDraws {S : Constraints} (tapes : List (MaskedTape E S)) : List (MaskedTape E S × MaskedSessionCoins E S) :=
  Transfer.pairs tapes (maskedSessionDraws elements S)

end draws

section drawn
variable {elements : List E}

theorem fit_maskedDraws [Add E] [Mul E] [OfNat E 0] [OfNat E 1] {S : Constraints} {c : MaskedCoins E S}
    (mem : c ∈ maskedDraws elements S) : c.Fit := by
  simp only [maskedDraws, innerDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨p, hp, q, -, i, ⟨ε, -, b, hb, β, -, cs, hc, rfl⟩, rfl⟩ := mem
  exact ⟨fit_repetitionDraws hp, ((mem_seqs _).mp hb).1, ((mem_seqs _).mp hc).1⟩

theorem drawn_maskedUniform [Add E] [Mul E] [OfNat E 0] [OfNat E 1] (saltBits : ℕ) {S : Constraints}
    (tapes : List (MaskedTape E S)) (long : ∀ t ∈ tapes, tapeBits saltBits S ≤ t.salts.length) :
    ∀ d ∈ maskedUniformDraws elements tapes, MaskedDrawn saltBits S d := by
  intro d mem
  simp only [maskedUniformDraws, Transfer.pairs, maskedSessionDraws, List.mem_flatMap, List.mem_map] at mem
  obtain ⟨t, ht, c, ⟨p, -, r₁, h₁, r₂, h₂, rfl⟩, rfl⟩ := mem
  exact ⟨fit_maskedDraws h₁, fit_maskedDraws h₂, long t ht⟩

end drawn

/-! ## The count -/

section count
variable {F : Type} [Field F] [DecidableEq F] (elements : List F) (nodup : elements.Nodup)

omit [DecidableEq F] in
include nodup in
/-- At most one draw of a coin is 0. -/
theorem hits_zero_coin : hits elements (fun e => e = 0) ≤ 1 :=
  Nat.le_trans (hits.mono elements fun e h => show 1 * e + 0 = 0 by rw [h]; ring)
    (hits_affine elements nodup 1 0 fun h => one_ne_zero h.1)

include nodup in
/-- Both coordinates of a number of the opening's field are 0 on at most one of `wides`. -/
theorem hits_wide_zero : hits (wides elements) (fun a => a.c0 = 0 ∧ a.c1 = 0) ≤ 1 := by
  rw [wides, hits_map, Transfer.pairs, hits.rows]
  refine Nat.le_trans (sum_le (g := fun x => if x = 0 then 1 else 0) _ fun x _ => ?_) ?_
  · split_ifs with h
    · exact Nat.le_trans (hits.mono _ fun y h => h.2) (hits_zero_coin elements nodup)
    · exact Nat.le_of_eq (hits.zero _ fun y _ h' => h h'.1)
  · rw [sum_two (fun x => x = 0) _ 1 0 _ (fun x _ h => by simp [h]) fun x _ h => by simp [h]]
    simpa using hits_zero_coin elements nodup

include nodup in
/-- Given a nonzero first number, the pair is dependent at no more than |elements| of the second's. -/
theorem hits_dependent_given (a : Wide F) (nz : ¬ (a.c0 = 0 ∧ a.c1 = 0)) :
    hits (wides elements) (fun b => a.c0 * b.c1 + a.c1 * b.c0 = 0) ≤ elements.length := by
  rw [wides, hits_map, Transfer.pairs]
  by_cases h0 : a.c0 = 0
  · have h1 : a.c1 ≠ 0 := fun h => nz ⟨h0, h⟩
    rw [hits.columns]
    refine Nat.le_trans (sum_le (g := fun _ => 1) _ fun y _ => Nat.le_trans (hits.mono _ fun x h => ?_)
      (hits_affine elements nodup a.c1 (a.c0 * y) fun h => h1 h.1)) (by rw [sum_const, Nat.mul_one])
    simp only at h
    linear_combination h
  · rw [hits.rows]
    refine Nat.le_trans (sum_le (g := fun _ => 1) _ fun x _ => Nat.le_trans (hits.mono _ fun y h => ?_)
      (hits_affine elements nodup a.c0 (a.c1 * x) fun h => h0 h.1)) (by rw [sum_const, Nat.mul_one])
    simp only at h
    linear_combination h

include nodup in
/-- **The pair**: dependent on at most |elements| + 1 in |elements|² of the pairs of numbers of the opening's field. -/
theorem hits_dependent : hits (Transfer.pairs (wides elements) (wides elements)) (fun q => independent q = false) *
    elements.length ^ 2 ≤ (elements.length + 1) * (Transfer.pairs (wides elements) (wides elements)).length := by
  have lw : (wides elements).length = elements.length ^ 2 := by
    rw [wides, List.length_map, Transfer.pairs, length_product, pow_two]
  rw [Transfer.pairs, hits.rows, length_product, lw]
  have each : ∀ a, hits (wides elements) (fun b => independent (a, b) = false) ≤
      (if a.c0 = 0 ∧ a.c1 = 0 then elements.length ^ 2 else 0) + elements.length := fun a => by
    simp only [independent, Bool.not_eq_false', decide_eq_true_eq]
    split_ifs with h
    · rw [← lw]; exact Nat.le_add_right_of_le (by unfold hits; exact List.countP_le_length)
    · exact Nat.le_trans (hits_dependent_given elements nodup a h) (Nat.le_add_left _ _)
  refine Nat.le_trans (Nat.mul_le_mul_right _ (sum_le _ fun a _ => each a)) ?_
  rw [sum_add, sum_two (fun a : Wide F => a.c0 = 0 ∧ a.c1 = 0) _ (elements.length ^ 2) 0 _ (fun a _ h => by simp only [h, and_self, ite_true]) fun a _ h => by simp only [h, ite_false],
    sum_const, lw]
  have z := hits_wide_zero elements nodup
  calc (hits (wides elements) (fun a => a.c0 = 0 ∧ a.c1 = 0) * elements.length ^ 2 +
        hits (wides elements) (fun a => ¬(a.c0 = 0 ∧ a.c1 = 0)) * 0 + elements.length ^ 2 * elements.length) *
        elements.length ^ 2
      ≤ (1 * elements.length ^ 2 + 0 + elements.length ^ 2 * elements.length) * elements.length ^ 2 := by
        gcongr; simp
    _ = _ := by ring

omit [DecidableEq F] in
include nodup in
/-- **β**: zero on at most one in |elements| of the inner argument's coins. -/
theorem hits_betaZero : hits (innerDraws elements) (fun i => i.β = 0) * elements.length ≤ (innerDraws elements).length := by
  set L := (seqs elements innerQueries).length
  set B := (seqs elements 10).length
  have inner : ∀ b : List F, ∀ ε : F, hits (elements.flatMap fun β => (seqs elements innerQueries).map fun c =>
      (⟨ε, b, β, c⟩ : InnerCoins F)) (fun i => i.β = 0) ≤ L :=
    fun b ε => by
      rw [hits_reads elements _ L (fun β => β = 0) _ (fun _ => List.length_map _) fun β i mem => by
        simp only [List.mem_map] at mem
        obtain ⟨_, -, rfl⟩ := mem
        rfl]
      simpa using Nat.mul_le_mul_right L (hits_zero_coin elements nodup)
  have len : (innerDraws elements).length = elements.length * (B * (elements.length * L)) := by
    rw [innerDraws, length_flatMap_const _ _ (B * (elements.length * L)) fun _ =>
      length_flatMap_const _ _ _ fun _ => length_flatMap_const _ _ _ fun _ => List.length_map _]
  have count : hits (innerDraws elements) (fun i => i.β = 0) ≤ elements.length * (B * L) :=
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
  set reps := repetitionDraws elements (hiddenSchedule S.m) S
  set pairs := Transfer.pairs (wides elements) (wides elements)
  set inner := innerDraws elements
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
  (commit : Commitment Blind width) (constraints : CircuitStatement D commit → Constraints)
  (encode : (s : CircuitStatement D commit) → Opening D (Blind := Blind) → Table (constraints s))
  (slot : CircuitStatement D commit → MaskSlot)

include facts fixed pf in
/-- **The reduction**: on well-formed draws, the honest masked session is rejected, or not sent, only where a
    repetition's coins are degenerate or its β is zero. The constraints must not read the mask slot. -/
theorem masked_completeness_of_drawn (correct : EncodeCorrect D eval commit constraints encode)
    (s : CircuitStatement D commit) (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m)
    (h2 : (constraints s).m ≤ 35) (draws : List (MaskedTape F (constraints s) × MaskedSessionCoins F (constraints s)))
    (drawn : ∀ d ∈ draws, MaskedDrawn saltBits _ d) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s draws (hits draws MaskedUnlucky) := by
  intro _ a rel
  refine hits.mono_mem draws fun d mem rejected => ?_
  by_contra lucky
  simp only [MaskedUnlucky, Stops, not_or, Bool.not_eq_true] at lucky
  obtain ⟨⟨d₁, β₁⟩, d₂, β₂⟩ := lucky
  obtain ⟨f₁, f₂, long⟩ := drawn d mem
  have salted := salted_of_length saltBits (maskedWitness D commit constraints encode slot s a d.1) long
  obtain ⟨m, sent⟩ := Option.isSome_iff_exists.mp (masked_session_answers lagrange skip pinned facts fixed packing pf ω
    padding node leaf tauLeaf saltBits point low D commit constraints encode slot s a d.1 d.2 (correct s a rel) unread h1 h2
    f₁ f₂ salted d₁ d₂ β₁ β₂)
  have accepted := masked_session_correct lagrange skip pinned facts fixed packing pf ω padding node leaf tauLeaf saltBits
    point low D commit constraints encode slot s a d.1 d.2 m (correct s a rel) unread h1 h2 f₁ f₂ salted sent
  exact rejected (by dsimp only [id]; rw [sent, Option.map_some, accepted])

include facts fixed pf in
/-- **Completeness**: over the uniform coins of a list `elements` of distinct numbers, with any tapes whose salts hold
    `tapeBits` bits, the honest masked session is rejected, or not sent, on at most 2((m − 11)·|elements| + 1)·N/|elements|²
    of the N draws. -/
theorem masked_completeness (elements : List F) (nodup : elements.Nodup) (nonempty : elements ≠ [])
    (correct : EncodeCorrect D eval commit constraints encode) (s : CircuitStatement D commit)
    (unread : (slot s).Unread (constraints s)) (h1 : 25 ≤ (constraints s).m) (h2 : (constraints s).m ≤ 35)
    (tapes : List (MaskedTape F (constraints s))) (long : ∀ t ∈ tapes, tapeBits saltBits (constraints s) ≤ t.salts.length) :
    MaskedCompleteness D eval commit constraints encode slot lagrange skip pinned packing ω padding node leaf tauLeaf
      saltBits point low s (maskedUniformDraws elements tapes)
      (2 * (((constraints s).m - 13 + 2) * elements.length + 1) * (maskedUniformDraws elements tapes).length /
        elements.length ^ 2) :=
  fun x a rel => Nat.le_trans (masked_completeness_of_drawn lagrange skip pinned facts fixed packing pf ω padding node leaf
    tauLeaf saltBits point low D eval commit constraints encode slot correct s unread h1 h2 _
    (drawn_maskedUniform saltBits tapes long) x a rel)
    (hits.of_rate _ (Nat.pow_pos (List.length_pos_iff.mpr nonempty)) (hits_maskedUnlucky elements nodup tapes))

end reduction

end Constructions.FlockTyped
