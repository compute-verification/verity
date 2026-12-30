import Proofs.Constructions.FlockTyped.DeployedLincheck
import Proofs.Flock.Soundness.OpeningPhase
import Proofs.Constructions.FlockTyped.ZerocheckEvents

/-! **The typed zerocheck and lincheck accept the deployed prover's bytes.** Both phases accept exactly what the
deployed verifier accepts, with no relabelling (`zerocheck_accepts_iff`, `lincheck_accepts_iff`), and hand the opening
the deployed claims (`phases_run`), which denote the same evaluation of the table the deployed commitment packs
(`claim_holds_iff`, `claim_packed`). The deployed fixed coordinates have independent weights (`pinned_independent`), so
the outer coins' count holds there with no hypothesis (`outer_deployed_apart`). The lincheck's half takes one hypothesis, `FoldRealizes c S.model`: the deployed
verifier's fold of its own circuit description is the fold of the constraints' A and B, with its pin. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 ZcOut LcOut CircuitFold bindAndZerocheck abcClaims)

/-! ## The two phases of one run -/

/-- **The two phases of one accepting deployed run, read by the typed checks**: both checks hold on the proof's numbers
and the record's coins, the two claims the deployed verifier opens are the typed ones, in order, and the record has moved past both phases'
rounds. -/
theorem phases_run (S : Constraints) (hm : 14 ≤ S.m) (c : CircuitFold) (realizes : FoldRealizes c S.model)
    (digest cap : ByteArray) (p : _root_.Flock.Proof) (t t₁ t₂ : _root_.Flock.Transcript) (zc : ZcOut) (lc : LcOut)
    (wf : RoundsWF t.rounds) (first : bindAndZerocheck S.m digest cap p.zerocheck t = .ok (zc, t₁))
    (second : _root_.Flock.lincheck c zc p.lincheck t₁ = .ok (lc, t₂)) :
    let r := checkZerocheck skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    r.2.Holds ∧ Hold q.2 ∧ IsClaim S (abcClaims S.m S.kLog zc lc)[0]! q.1 ∧
      IsClaim S (abcClaims S.m S.kLog zc lc)[1]! (r.1.cClaim lagrange) ∧
      t₂.rounds = t.rounds ∧ t₂.k = t.k + 3 + (S.m - 6) + 3 + (S.kLog - 6) := by
  obtain ⟨-, product, same, rounds, k⟩ := zerocheck_run S hm digest cap p.zerocheck t t₁ zc wf first
  have run := lincheck_run S c zc _ p.lincheck t₁ realizes same t₂ lc second
  rw [rounds, k] at run
  exact ⟨product, run⟩

/-! ## The fixed coordinates -/

/-- The deployed fixed coordinates' equality weights, read as field elements, are the old model's. -/
theorem read_eqAt_pinned (b : ℕ) : read (eqAt pinned b) = FlockLevel3.eqAtPinned b := by
  rw [read_eqAt, Model.eqAt, FlockLevel3.eqAtPinned]
  rfl

/-- **The deployed fixed coordinates' 128 equality weights are independent over GF(2)** (`FlockLevel3.pinned_indep`). -/
theorem pinned_independent : PinnedIndependent pinned := by
  intro c h b
  have key := FlockLevel3.pinned_indep (fun b => if c b then 1 else 0) (by
    have := congrArg read h
    rw [map_sum, map_zero] at this
    refine Eq.trans (Finset.sum_congr rfl fun b _ => ?_) this
    rw [map_mul, read_bit, read_eqAt_pinned])
  have hb := congrFun key b
  cases e : c b
  · rfl
  · simp [e] at hb

/-- **The outer coins at the deployed fixed coordinates**: `outer_apart` with no hypothesis on them left. -/
theorem outer_deployed_apart (elements : List F128) (nodup : elements.Nodup) {m : ℕ} (hm : 13 ≤ m) (az bz cz : ℕ → F128)
    (bits : ∀ a, (az a = 0 ∨ az a = 1) ∧ (bz a = 0 ∨ bz a = 1) ∧ (cz a = 0 ∨ cz a = 1))
    (fails : ∃ (k : Fin 64) (j : ℕ), j < 2 ^ (m - 6) ∧ az (k + 64 * j) * bz (k + 64 * j) ≠ cz (k + 64 * j)) :
    hits (draws elements (m - 13)) (fun coins => ∀ k : Fin 64,
      (sum (2 ^ (m - 6)) fun j => eqAt (outerPoint pinned coins) j * (az (k + 64 * j) * bz (k + 64 * j))) =
        sum (2 ^ (m - 6)) fun j => eqAt (outerPoint pinned coins) j * cz (k + 64 * j)) ≤
      (m - 13) * elements.length ^ (m - 14) :=
  outer_apart elements nodup hm pinned pinned_independent az bz cz bits fails

/-! ## The handoff to the opening

The deployed ring switch fixes the order of the claims' coordinates: it weighs the 128 bits v of a packed element by
skip[v mod 64] and x[0] on bit 6 (`Flock.ringSwitch`'s `w`), and passes x[1..] on as the element index's bits, lowest
first (`Flock.basisForClaim`). The committed table packs address 128·y + v at element y, bit v. -/

/-- A table as the model's witness: the same bits at the same addresses. -/
def witness {S : Constraints} (z : Table S) : Model.Witness S.m := fun a => if bit z a.val then 1 else 0

/-- A typed claim as the model's. -/
noncomputable def modelClaim {S : Constraints} (c : Claim F128 F128 S) : Model.Claim FlockLevel3.GF128 S.m :=
  ⟨read c.value, fun s => read (c.skip s), fun i => read (c.point i)⟩

/-- The deployed claim is the model's, in the form `opening_refines` takes of the deployed ring switch's claims. -/
theorem claim_rel {S : Constraints} {out : _root_.Flock.Claim} {c : Claim F128 F128 S} (h : IsClaim S out c) :
    ClaimRel S.m out (modelClaim c) where
  value := congrArg read h.value.symm
  skip_size := h.skip_size
  skip s := congrArg read (h.skip s).symm
  x_size := h.size
  x i := congrArg read (h.point i).symm

theorem read_extension {S : Constraints} (c : Claim F128 F128 S) (z : Table S) :
    read (extension (m := S.m) c.skip c.point (bit z)) = (modelClaim c).eval (witness z) := by
  have step : ∀ (acc : F128) (a : ℕ), (if bit z a then acc + c.skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ *
      eqAt c.point (a / 64) else acc) = acc + if bit z a then c.skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ *
        eqAt c.point (a / 64) else 0 := fun acc a => by split <;> simp
  simp only [extension, step]
  rw [foldl_add_eq, zero_add, list_sum_range, map_sum, Model.Claim.eval, ← Fin.sum_univ_eq_sum_range
    (fun a => read (if bit z a then c.skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt c.point (a / 64) else 0))]
  refine Finset.sum_congr rfl fun a _ => ?_
  unfold witness
  cases bit z a.val
  · simp
  · simp only [↓reduceIte, map_mul, read_eqAt, ZMod.val_one, Nat.cast_one, mul_one]
    rfl

/-- **The two claims say the same of the same table**: a typed claim holds of a table exactly when the model's, at the
deployed claim's words, holds of the same bits. -/
theorem claim_holds_iff {S : Constraints} (c : Claim F128 F128 S) (z : Table S) :
    c.Holds z ↔ (modelClaim c).Holds (witness z) := by
  rw [Claim.Holds, Model.Claim.Holds, ← read_extension]
  exact read.injective.eq_iff.symm

/-- **What the deployed row check reads**: a typed claim's extension is the deployed weights of the 128 positions against
the row of the packed table, whose entry v extends the bits 128·y + v over y at the point's other coordinates. -/
theorem claim_packed {S : Constraints} (hm : 7 ≤ S.m) (c : Claim F128 F128 S) (z : Table S) :
    read (extension (m := S.m) c.skip c.point (bit z)) =
      ∑ v : Fin 128, Model.packedWeight (modelClaim c) hm v * shat hm (modelClaim c) (witness z) v :=
  (read_extension c z).trans (claim_eval_eq hm _ _)

end Constructions.FlockTyped.Deployed
