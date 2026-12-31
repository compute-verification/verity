module

public import Proofs.Constructions.FlockTyped.SoundSkeleton
public import Proofs.Constructions.FlockTyped.RingSwitchEvents

/-! The front's cover in the form the counts take: on a table into which a claim is false, a front whose checks hold
and whose batched claim out is true of the table meets one of the zerocheck's, the pin's, the lincheck's or the ring
switch's events, each a false claim that ends true (`zerocheck_ends`, `lincheck_ends`, `front_cover`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F : Type} [Field F] [CharP F 2]

/-- **The zerocheck's events**, for a table and any messages: an outer coordinate is 1; every weighted sum of the
    products agrees with c's; the skip round's claims are both true though a weighted sum differs; or, with no outer
    coordinate 1, a false claim after the skip round ends at the folded tables' product. -/
def ZerocheckEnds (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (S : Constraints)
    (z : Table S) (m : ZerocheckResponse F S) (c : ZerocheckCoins F S) : Prop :=
  let x := outerPoint pinned c.outer
  let az : ℕ → F := ones (bit (S := S) fun o => apply S.A (z o))
  let bz : ℕ → F := ones (bit (S := S) fun o => apply S.B (z o))
  let cz : ℕ → F := ones (bit z)
  let hat := fun (t : ℕ → F) (j : ℕ) => dot (lagrange c.z) fun s => t (s + 64 * j)
  let start := skipRound rowDot (skip.vanishing c.z) (skip.other c.z) m.rowAB m.rowC
  (∃ i, x i = 1) ∨
  (∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
    sum (2 ^ (S.m - 6)) fun j => eqAt x j * cz (k + 64 * j)) ∨
  ((∃ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) ≠
      sum (2 ^ (S.m - 6)) fun j => eqAt x j * cz (k + 64 * j)) ∧
    start = (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hat az j * hat bz j)) ∧
    rowDot (skip.other c.z) m.rowC = sum (2 ^ (S.m - 6)) fun j => eqAt x j * hat cz j) ∨
  ((∀ i, x i ≠ 1) ∧ start ≠ (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hat az j * hat bz j)) ∧
    zerocheckRounds x start m.rounds c.ρ = foldLow (S.m - 6) c.ρ (hat az) 0 * foldLow (S.m - 6) c.ρ (hat bz) 0)

omit [CharP F 2] in
/-- A product that fails is an entry of the tables, as numbers, whose product is not c's. -/
theorem products_wrong (S : Constraints) (z : Table S) (fails : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i) :
    ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (S.m - 6) ∧
      ones (E := F) (bit (S := S) fun o => apply S.A (z o)) (k + 64 * j) *
        ones (bit (S := S) fun o => apply S.B (z o)) (k + 64 * j) ≠ ones (bit z) (k + 64 * j) := by
  obtain ⟨o, i, h⟩ := fails
  have at_ : ∀ y : Table S, bit y (o.val * 2 ^ S.kLog + i.val) = y o i := fun y => bit_at S y o.isLt i.isLt
  have lt : o.val * 2 ^ S.kLog + i.val < 64 * 2 ^ (S.m - 6) := by
    rw [Nat.mul_comm 64, ← S.cells, Constraints.m, pow_add]
    have := o.isLt
    have := i.isLt
    calc o.val * 2 ^ S.kLog + i.val < (o.val + 1) * 2 ^ S.kLog := by rw [Nat.succ_mul]; omega
      _ ≤ _ := Nat.mul_le_mul_right _ (by omega)
  refine ⟨⟨(o.val * 2 ^ S.kLog + i.val) % 64, Nat.mod_lt _ (by decide)⟩, (o.val * 2 ^ S.kLog + i.val) / 64,
    by omega, ?_⟩
  simp only [ones, Nat.mod_add_div, at_]
  revert h
  cases apply S.A (z o) i <;> cases apply S.B (z o) i <;> cases z o i <;> simp

omit [CharP F 2] in
/-- **The zerocheck's cover, ends form**: on a table whose products fail somewhere, a product that holds with claims
    out true of the table meets one of `ZerocheckEnds`. -/
theorem zerocheck_ends (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (S : Constraints) (z : Table S) (fails : ∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i)
    (m : ZerocheckResponse F S) (c : ZerocheckCoins F S) (holds : (checkZerocheck skip pinned S m c).2.Holds)
    (out : (checkZerocheck skip pinned S m c).1.Holds lagrange z) :
    ZerocheckEnds lagrange skip pinned S z m c := by
  unfold ZerocheckEnds
  intro x az bz cz hat start
  have wrong := products_wrong (F := F) S z fails
  have oA := out.1
  have oB := out.2.1
  have oC := out.2.2
  simp only [checkZerocheck, Evaluations.cClaim, Claim.Holds, extension_skip] at oA oB oC
  have outA : m.a = foldLow (S.m - 6) c.ρ (hat az) 0 := by
    rw [← oA, foldLow_eq]
    simp only [hat, az, mul_zero, add_zero, dot_fin]
  have outB : m.b = foldLow (S.m - 6) c.ρ (hat bz) 0 := by
    rw [← oB, foldLow_eq]
    simp only [hat, bz, mul_zero, add_zero, dot_fin]
  have outC : rowDot (skip.other c.z) m.rowC = sum (2 ^ (S.m - 6)) fun j => eqAt x j * hat cz j := by
    rw [← oC, sum_eq]
    simp only [hat, cz, dot_fin]
    rfl
  by_cases one : ∃ i, x i = 1
  · exact .inl one
  refine .inr ?_
  by_cases vanish : ∀ k : Fin 64, (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (az (k + 64 * j) * bz (k + 64 * j))) =
      sum (2 ^ (S.m - 6)) fun j => eqAt x j * cz (k + 64 * j)
  · exact .inl vanish
  refine .inr ?_
  by_cases sk : start = (sum (2 ^ (S.m - 6)) fun j => eqAt x j * (hat az j * hat bz j))
  · exact .inl ⟨by simpa using vanish, sk, outC⟩
  refine .inr ⟨fun i h => one ⟨i, h⟩, sk, ?_⟩
  have h : zerocheckRounds x start m.rounds c.ρ = m.a * m.b := holds
  rw [h, outA, outB]

/-- A claim into the lincheck is false: a on A·z, b on B·z, or the pin's extension 1. -/
def LincheckWrong (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S) : Prop :=
  ev.a ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) ∨
    ev.b ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) ∨
    lincheckWitness S ev.ρ z S.pin ≠ 1

/-- **The lincheck's events**, for a table and any messages: the batched claim is true though a claim in is false; a
    false batched claim ends at the folded tables; or the row is wrong and the claim out true. -/
def LincheckEnds (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (msg : LincheckResponse F S) (c : LincheckCoins F S) : Prop :=
  let circuit := lincheckCircuit lagrange S ev.z ev.ρ c.α c.β
  let witness := lincheckWitness S ev.ρ z
  let start := ev.a * c.α + ev.b + c.β
  (LincheckWrong lagrange S z ev ∧ start = sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i) ∨
  (start ≠ (sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i) ∧
    lincheckRounds c.rounds start msg.rounds = sum 64 fun s => lincheckFold (S.kLog - 6) c.rounds circuit s *
      lincheckFold (S.kLog - 6) c.rounds witness s) ∨
  (msg.row ≠ (fun s : Fin 64 => lincheckFold (S.kLog - 6) c.rounds witness s.val) ∧
    (⟨dot msg.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩ : Claim F F S).Holds z)

omit [CharP F 2] in
/-- **The lincheck's cover, ends form.** -/
theorem lincheck_ends (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S)
    (ev : Evaluations F F S) (msg : LincheckResponse F S) (c : LincheckCoins F S)
    (wrong : LincheckWrong lagrange S z ev)
    (holds : Hold (checkLincheck lagrange S ev msg c).2) (out : (checkLincheck lagrange S ev msg c).1.Holds z) :
    LincheckEnds lagrange S z ev msg c := by
  unfold LincheckEnds
  intro circuit witness start
  rw [checkLincheck_eq] at holds
  have equation : dot msg.row (lincheckFold (S.kLog - 6) c.rounds circuit) =
      lincheckRounds c.rounds start msg.rounds :=
    holds _ (List.mem_singleton_self _)
  by_cases batch : start = sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i
  · exact .inl ⟨wrong, batch⟩
  refine .inr ?_
  by_cases last : lincheckRounds c.rounds start msg.rounds = sum 64 fun s => lincheckFold (S.kLog - 6) c.rounds circuit s *
      lincheckFold (S.kLog - 6) c.rounds witness s
  · exact .inl ⟨batch, last⟩
  · refine .inr ⟨last_claim_false c.rounds circuit witness msg.row _ ?_ equation, out⟩
    rwa [lincheckTruth_fold]

variable {Digest : Type}

/-- **The front's events** at a table z and the link claims: the products fail and a zerocheck event; the pin fails
    and its extension at ρ is 1; a lincheck claim in is false and a lincheck event; or a claim into the ring switch is
    false and a ring switch event; the link claims enter the ring switch lifted, as the front takes them. -/
def FrontEvent (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F)
    (S : Constraints) (z : Table S) (links : Fin (2 * S.regions.length) → Claim F F S)
    (m : RepetitionResponse Digest F F S) (c : RepetitionCoins F S) : Prop :=
  let ev := (checkZerocheck skip pinned S m.zerocheck c.zerocheck).1
  let cs := gather (checkLincheck lagrange S ev m.lincheck c.lincheck).1 (ev.cClaim lagrange) fun i => (links i).lift
  ((∃ o i, (apply S.A (z o) i && apply S.B (z o) i) ≠ z o i) ∧
      ZerocheckEnds lagrange skip pinned S z m.zerocheck c.zerocheck) ∨
  ((∃ o, z o S.pin = false) ∧ lincheckWitness S c.zerocheck.ρ z S.pin = 1) ∨
  (LincheckWrong lagrange S z ev ∧ LincheckEnds lagrange S z ev m.lincheck c.lincheck) ∨
  ((∃ k, ¬ (cs k).Holds z) ∧ RingSwitchEvent packing S z cs m.ringSwitch c.ringSwitch)

/-- **The front's cover**: into a table z a claim at the links is false, and the front's checks hold with its batched
    claim out true of z; then one of `FrontEvent` happened. -/
theorem front_cover [DecidableEq Digest] (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (facts : PackingFacts packing) (S : Constraints) (z : Table S)
    (links : Fin (2 * S.regions.length) → Claim F F S) (m : RepetitionResponse Digest F F S) (c : RepetitionCoins F S)
    (false : FalseIn S z links) (holds : FrontHolds lagrange skip pinned packing S z links m c) :
    FrontEvent lagrange skip pinned packing S z links m c := by
  unfold FrontEvent
  intro ev cs
  have hf : front lagrange skip pinned packing S (fun i => (links i).lift) m c = ((checkRingSwitch packing S cs m.ringSwitch c.ringSwitch).1,
      (checkLincheck lagrange S ev m.lincheck c.lincheck).2 ++ (checkRingSwitch packing S cs m.ringSwitch c.ringSwitch).2,
      (checkZerocheck skip pinned S m.zerocheck c.zerocheck).2) := rfl
  unfold FrontHolds at holds
  rw [hf] at holds
  obtain ⟨eqs, prod, out⟩ := holds
  have eqL : Hold (checkLincheck lagrange S ev m.lincheck c.lincheck).2 := fun e he => eqs e (List.mem_append_left _ he)
  have eqR : Hold (checkRingSwitch packing S cs m.ringSwitch c.ringSwitch).2 :=
    fun e he => eqs e (List.mem_append_right _ he)
  by_cases hcs : ∀ k, (cs k).Holds z
  · have hab : (checkLincheck lagrange S ev m.lincheck c.lincheck).1.Holds z := hcs ⟨0, by unfold Constraints.claims; omega⟩
    have hc : (ev.cClaim lagrange).Holds z := hcs ⟨1, by unfold Constraints.claims; omega⟩
    have hl : ∀ i, (links i).Holds z := fun i => by
      have h := hcs ⟨i.val + 2, by unfold Constraints.claims; omega⟩
      simp only [cs, gather, show ¬ (i.val + 2 < 2) by omega, ↓reduceDIte, Nat.add_sub_cancel] at h
      have zero : (Sent.zero F : F) = 0 := rfl
      simpa only [Claim.Holds, Claim.lift, zero, zero_add] using h
    by_cases lw : LincheckWrong lagrange S z ev
    · exact .inr (.inr (.inl ⟨lw, lincheck_ends lagrange S z ev m.lincheck c.lincheck lw eqL hab⟩))
    simp only [LincheckWrong, not_or, not_not] at lw
    obtain ⟨ha, hb, hpin⟩ := lw
    by_cases prods : ∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i
    · refine .inr (.inl ⟨?_, hpin⟩)
      by_contra pins
      simp only [not_exists, Bool.not_eq_false] at pins
      exact false ⟨prods, pins, hl⟩
    · simp only [not_forall] at prods
      exact .inl ⟨prods, zerocheck_ends lagrange skip pinned S z prods m.zerocheck c.zerocheck prod
        ⟨ha.symm, hb.symm, hc⟩⟩
  · simp only [not_forall] at hcs
    exact .inr (.inr (.inr ⟨hcs, ringSwitch_cover packing facts S z cs m.ringSwitch c.ringSwitch hcs eqR out⟩))

end Constructions.FlockTyped
