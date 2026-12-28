import Proofs.Flock.Argument.Complete.Kernel

/-!
# The relation `Traced` admits a witness at a statement of one 64-bit block

`Traced t w` reads of `t` only `m`, `c.kLog`, `pin`, `c.ranges`, `da`, `db` and `regions`: no tag, no circuit file and
no public file. `pinStmt` is the smallest statement it admits: one block of `2^6` bits, no range, no region, and Δ the
one pair `(0, 0)` on both sides, so row 0 reads `z₀ · z₀ = z₀` and every other row `0 · 0 = z_i`. `pinWit` is the
pin alone, and `traced_pinStmt` proves `Traced pinStmt pinWit`.

`traced_tags` shows the relation is blind to tags: a statement and the same statement under other tags have the same
witnesses. No setup is shown here to return `pinStmt`: the plain circuit profile's setup lays out the verifier's fixed
nets in every block, which fixes `k_log = 22` (`FlockDeploy.Concrete.Trace.kLog_cW`).
-/

set_option autoImplicit false

namespace FlockArgument.Witness

open Verity.Flock.Argument FlockSoundness FlockSoundness.Refine

/-- One block of `2^6` bits, the pin at bit 0, Δ the pair `(0, 0)` on both sides, no range and no region. -/
def pinStmt : _root_.Flock.Stmt :=
  { (default : _root_.Flock.Stmt) with
    m := 6, pin := 0, da := #[(0, 0)], db := #[(0, 0)], regions := #[],
    c := { (default : _root_.Flock.Circuit) with kLog := 6, ranges := #[] } }

/-- The pin alone: bit 0 set, the other 63 clear. -/
def pinWit : Claims.Flock.Wit := ⟨List.ofFn fun a : Fin 64 => decide (a.val = 0)⟩

theorem pinStmt_wf : StmtWF pinStmt where
  hk6 := le_refl 6
  hk := le_refl 6
  pin := by decide
  slots := fun r hr => by simp [pinStmt] at hr

theorem matA_pin (i c : ℕ) : matA pinStmt i c = if i = 0 ∧ c = 0 then 1 else 0 := by
  unfold matA dCnt rangeCnt
  simp only [pinStmt]
  by_cases h : i = 0 ∧ c = 0
  · obtain ⟨rfl, rfl⟩ := h; decide
  · rw [if_neg h]
    have : ([(0, 0)] : List (ℕ × ℕ)).count (i, c) = 0 := by
      simp only [List.count_singleton', beq_iff_eq, Prod.mk.injEq]
      split_ifs with h' <;> [exact absurd ⟨h'.1.symm, h'.2.symm⟩ h; rfl]
    simp [lastCover, this]

theorem matB_pin (i c : ℕ) : matB pinStmt i c = if i = 0 ∧ c = 0 then 1 else 0 := by
  unfold matB dCnt rangeCnt
  simp only [pinStmt]
  by_cases h : i = 0 ∧ c = 0
  · obtain ⟨rfl, rfl⟩ := h; decide
  · rw [if_neg h]
    have : ([(0, 0)] : List (ℕ × ℕ)).count (i, c) = 0 := by
      simp only [List.count_singleton', beq_iff_eq, Prod.mk.injEq]
      split_ifs with h' <;> [exact absurd ⟨h'.1.symm, h'.2.symm⟩ h; rfl]
    simp [lastCover, this]

/-- **The relation admits a witness**: the pin alone satisfies `pinStmt`. -/
theorem traced_pinStmt : Traced pinStmt pinWit := by
  refine ⟨pinStmt_wf, ?_⟩
  set S := stmtOf pinStmt pinStmt_wf (regionsOf pinStmt) with hS
  have hz : ∀ (o : Fin (2 ^ S.nbl)) (i : Fin (2 ^ S.kLog)),
      S.block (_root_.Flock.Readable.zOf 1 pinWit 0 pinStmt.m) o i = if i.val = 0 then 1 else 0 := by
    intro o i
    have ho : o.val = 0 := by
      have := o.isLt; simp only [hS, stmtOf, Model.Statement.nbl, pinStmt] at this; omega
    simp only [Model.Statement.block, Model.Statement.addr, _root_.Flock.Readable.zOf, pinWit, ho, zero_mul,
      zero_add, mul_one, add_zero, _root_.Flock.Readable.toZ]
    have hi : i.val < 64 := i.isLt
    rw [List.getD_eq_getElem?_getD, List.getElem?_ofFn]
    simp only [hi, dite_true, Option.getD_some, decide_eq_true_eq]
  have hmul : ∀ (o : Fin (2 ^ S.nbl)) (i : Fin (2 ^ S.kLog)) (M : Matrix (Fin (2 ^ S.kLog)) (Fin (2 ^ S.kLog)) (ZMod 2)),
      (∀ a b : Fin (2 ^ S.kLog), M a b = if a.val = 0 ∧ b.val = 0 then 1 else 0) →
      M.mulVec (S.block (_root_.Flock.Readable.zOf 1 pinWit 0 pinStmt.m) o) i = if i.val = 0 then 1 else 0 := by
    intro o i M hM
    simp only [Matrix.mulVec, dotProduct, hM, hz]
    have h0 : (0 : ℕ) < 2 ^ S.kLog := Nat.pos_pow_of_pos _ (by norm_num)
    rw [Finset.sum_eq_single ⟨0, h0⟩]
    · by_cases hi : i.val = 0 <;> simp [hi]
    · intro b _ hb
      have : b.val ≠ 0 := fun h => hb (Fin.ext h)
      simp [this]
    · simp
  refine ⟨fun o i => ?_, fun o => ?_, fun R hR => ?_⟩
  · rw [hmul o i S.A₀ (fun a b => by simp only [hS, stmtOf]; exact matA_pin a b),
      hmul o i S.B₀ (fun a b => by simp only [hS, stmtOf]; exact matB_pin a b), hz]
    by_cases hi : i.val = 0 <;> simp [hi]
  · rw [hz]; rfl
  · simp [hS, stmtOf, regionsOf, pinStmt] at hR

/-- **`Traced` reads no tag**: a statement under other tags has the same witnesses. -/
theorem traced_tags (t : _root_.Flock.Stmt) (tg : _root_.Flock.Tags) (w : Claims.Flock.Wit) :
    Traced { t with tags := tg } w ↔ Traced t w := Iff.rfl

end FlockArgument.Witness
