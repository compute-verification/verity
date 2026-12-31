module

public import Proofs.Constructions.FlockTyped.ZkSlots
public import Proofs.Constructions.FlockTyped.OpeningRing
public import Proofs.Constructions.FlockTyped.Algebra.Lists
public import Proofs.Constructions.FlockTyped.OpeningJoin
public import Proofs.Constructions.FlockTyped.ZerocheckPhase
public import Proofs.Constructions.FlockTyped.OpeningAsk

/-! The honest masked prover's messages before its inner row, against the core's view of the table: the padding's
combination is the core's ȳ (`padding_eq`); the lane rounds' front has the same weight on every table
(`laneFrontAt_weight`) and its word is the lanes folded at the lane coins (`laneFrontAt_word`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

section pre
variable {F : Type} [Field F] [CharP F 2] [Extension F] (S : Constraints)

omit [CharP F 2] [Extension F] in
/-- The prover's blinds from the core's hiding read the lanes' paddings and the pairs' as the core holds them. -/
theorem blindsAt_pad_lane (vis : VisAt (F := F) S) (l : Fin (lanes0 S)) (j : Fin (pad0 S)) :
    (blindsAt S vis).pad l.val j.val = vis.1 l j := by
  simp [blindsAt, extendFin, show l.val < lanes0 S + extraLanes by simp [extraLanes]; omega]

omit [CharP F 2] [Extension F] in
theorem blindsAt_pad_pair (vis : VisAt (F := F) S) (r i : Fin 2) (j : Fin (pad0 S)) :
    (blindsAt S vis).pad (lanes0 S + 2 * r.val + i.val) j.val = vis.2.2 r i j := by
  fin_cases r <;> fin_cases i <;> simp [blindsAt, extendFin, extraLanes]
  simp only [show ¬ (lanes0 S + 2 + 1 < lanes0 S) by omega, ↓reduceDIte,
    show lanes0 S + 2 + 1 - lanes0 S = 3 by omega]
  rfl

/-- **The padding's combination is the core's ȳ**: coefficient j is Σ_l eq(coins, l)·μ_l,j plus the pair's. -/
theorem padding_eq (vis : VisAt (F := F) S) (r : Fin 2) (coins : List (Wide F)) (ρ : Wide F × Wide F) :
    (blindsAt S vis).padding (hiddenLevel0 S.m) r.val coins ρ = List.ofFn fun j : Fin (pad0 S) =>
      ∑ l : Fin (lanes0 S), eqList coins l.val * ofERing (vis.1 l j) +
        (ρ.1 * ofERing (vis.2.2 r 0 j) + ρ.2 * ofERing (vis.2.2 r 1 j)) := by
  apply List.ext_getElem (by simp [Blinds.padding])
  intro j h₁ h₂
  have hj : j < pad0 S := by simpa [Blinds.padding] using h₁
  simp only [Blinds.padding, List.getElem_map, List.getElem_range, List.getElem_ofFn]
  rw [foldl_sum, range_sum, ← Fin.sum_univ_eq_sum_range, add_comm]
  congr 1
  · refine Finset.sum_congr rfl fun l _ => ?_
    have h := blindsAt_pad_lane S vis l ⟨j, hj⟩
    simp only at h
    rw [h, smul_ofE]
    rfl
  · have e0 := blindsAt_pad_pair S vis r 0 ⟨j, hj⟩
    have e1 := blindsAt_pad_pair S vis r 1 ⟨j, hj⟩
    simp only [Fin.val_zero, Fin.val_one, add_zero] at e0 e1
    rw [e0, e1, smul_ofE, smul_ofE]
    rfl

end pre

section front
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
  (S : Constraints) (c : MaskedSessionCoins F S)

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- The batched basis reads the claims' tails alone. -/
theorem switchBasis_congr {A : Type} (cs cs' : Fin S.claims → Claim F A S) (rc : RingSwitchCoins F S)
    (h : ∀ k, (cs k).tail = (cs' k).tail) : switchBasis packing S cs rc = switchBasis packing S cs' rc := by
  simp only [switchBasis, h]

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem lincheck_point (z : Table S) (ev : Evaluations F F S) (k : LincheckCoins F S) :
    (lincheck lagrange S z ev k).1.point = lincheckPoint S k.rounds ev.ρ := rfl

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem zerocheck_points (z : Table S) (k : ZerocheckCoins F S) :
    (zerocheck lagrange skip pinned S z k).1.ρ = k.ρ ∧
      (zerocheck lagrange skip pinned S z k).1.outer = outerPoint pinned k.outer := ⟨rfl, rfl⟩

omit [CharP F 2] [Extension F] [DecidableEq F] in
/-- A repetition's batched basis is the same on every table: the claims' points are the coins'. -/
theorem frontPhases_basis (r : Fin 2) (z z' : Table S) :
    (frontPhases lagrange skip pinned packing S c r z).2.2.1.basis =
      (frontPhases lagrange skip pinned packing S c r z').2.2.1.basis := by
  unfold frontPhases
  dsimp only
  rw [ringSwitch_eq, ringSwitch_eq]
  dsimp only
  apply switchBasis_congr
  intro k
  unfold gather
  split_ifs
  · unfold Claim.tail
    rw [lincheck_point, lincheck_point, (zerocheck_points lagrange skip pinned S z _).1,
      (zerocheck_points lagrange skip pinned S z' _).1]
  · unfold Claim.tail Evaluations.cClaim
    rw [(zerocheck_points lagrange skip pinned S z _).2, (zerocheck_points lagrange skip pinned S z' _).2]
  · rfl

omit [CharP F 2] [DecidableEq F] in
theorem halveAll_weight (rs : List (Wide F)) (f : Front F) : (halveAll rs f).weight = foldList rs f.weight := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih => exact ih (f.halve r)

omit [CharP F 2] [DecidableEq F] in
/-- The lane rounds' front on two tables: the same size and weight. -/
theorem laneFrontAt_weight (r : Fin 2) (z z' : Table S) :
    (laneFrontAt lagrange skip pinned packing S c r z).size = (laneFrontAt lagrange skip pinned packing S c r z').size ∧
      (laneFrontAt lagrange skip pinned packing S c r z).weight =
        (laneFrontAt lagrange skip pinned packing S c r z').weight := by
  simp only [laneFrontAt, firstFront_eq, Front.halve]
  rw [(rounds_halves _ _).1, (rounds_halves _ _).1, halveAll_weight, halveAll_weight, halveAll_size, halveAll_size,
    frontPhases_basis lagrange skip pinned packing S c r z z']
  exact ⟨rfl, rfl⟩

omit [CharP F 2] [DecidableEq F] in
/-- **The lane rounds' word**: the table's packed words folded at all the lane coins. -/
theorem laneFrontAt_word (r : Fin 2) (z : Table S) (hc : (c.rep r).plain.opening.lanes0 ≠ []) :
    (laneFrontAt lagrange skip pinned packing S c r z).word =
      foldList (c.rep r).plain.opening.lanes0 (Wide.ofE ∘ packed packing.pack (⟨z, []⟩ : Witness S)) := by
  simp only [laneFrontAt, firstFront_eq]
  rw [(rounds_halves _ _).1]
  have last : ∀ f : Front F, (halveAll (c.rep r).plain.opening.lanes0.dropLast f).halve
      ((c.rep r).plain.opening.lanes0.getLastD 0) = halveAll (c.rep r).plain.opening.lanes0 f := fun f => by
    conv_rhs => rw [← List.dropLast_append_getLast hc]
    simp [halveAll, List.foldl_append, List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast hc]
  rw [last, halveAll_word]

end front

/-! ## Level 0's shape at the deployed lengths -/

theorem hiddenLevel_shape {m : ℕ} (h1 : 25 ≤ m) (h2 : m ≤ 35) :
    (hiddenLevel0 m).lanes = firstLanes m ∧ (hiddenLevel0 m).cols = m - 7 - firstLanes m := by
  have hl : levelsAt m = (levelsAt m - 1) + 1 := by unfold levelsAt; split_ifs <;> omega
  simp only [hiddenLevel0, hiddenSchedule, schedule]
  rw [hl, List.range_succ_eq_map]
  simp [levelAt]

section fit
variable {F : Type} [OfNat F 0] {S : Constraints}

/-- At the deployed lengths level 0 has one lane coin a lane. -/
theorem lanes0_length (k : OpeningCoins F) (hf : k.FitAt (hiddenSchedule S.m) S) (h1 : 25 ≤ S.m) (h2 : S.m ≤ 35) :
    k.lanes0.length = firstLanes S.m := by
  obtain ⟨-, hlen, hfold, -⟩ := hf
  have hl : 2 ≤ (hiddenSchedule S.m).length := by
    simp only [hiddenSchedule, List.length_modifyHead, schedule, List.length_map, List.length_range]
    unfold levelsAt; split_ifs <;> omega
  obtain ⟨f, fs, hfs⟩ : ∃ f fs, k.folds = f :: fs := by
    cases e : k.folds with
    | nil => rw [e] at hlen; simp at hlen; omega
    | cons f fs => exact ⟨f, fs, rfl⟩
  have := (hfold 0 (by rw [hfs]; simp)).1
  simp only [hfs, List.get_eq_getElem, List.getElem_cons_zero] at this
  simp only [OpeningCoins.lanes0, hfs, List.headD_cons, this]
  exact (hiddenLevel_shape h1 h2).1

end fit

/-! ## The lane fold in closed form -/

section fold
variable {F : Type} [Field F] [CharP F 2] [Extension F]

/-- **The lanes folded**: at column `col`, Σ over the lanes l of eq(coins, l) times lane l's entry there. -/
theorem foldList_lanes (coins : List (Wide F)) (g : ℕ → F) (col : ℕ) :
    foldList coins (Wide.ofE ∘ g) col =
      ∑ l : Fin (2 ^ coins.length), eqList coins l.val * Wide.ofE (g (col * 2 ^ coins.length + l.val)) := by
  rw [foldList_eq, foldLow_eq, ← Fin.sum_univ_eq_sum_range (fun u => eqAt _ u * _)]
  refine Finset.sum_congr rfl fun l _ => ?_
  rw [eqList_getD coins rfl, Function.comp_apply, Nat.add_comm, Nat.mul_comm]

end fold

end Constructions.FlockTyped
