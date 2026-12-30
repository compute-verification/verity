import Proofs.Constructions.FlockTyped.DeployedLincheck
import Proofs.Flock.Soundness.OpeningPhase

/-! **Do the typed zerocheck and lincheck accept the deployed prover's bytes? Not as `checkZerocheck` stands; yes with
its points in the order of the coins.** The deployed zerocheck binds address bit 6 first and puts the seven fixed
coordinates on bits 6 to 12. `checkZerocheck` decides the same equations on the same numbers and coins, but it returns
its two points reversed, for rounds that bind the top bit first. The lincheck then reads the first k_log - 6 coordinates
of the reversed point as the column's, so its circuit table is at another point and an honest run in the deployed
order fails (`top_order_rejected`); no relabelling of messages and coins repairs it, since the fixed coordinates sit at the other end
(`no_relabelling`). The change that makes them agree is to drop the two `.rev`s in `checkZerocheck`, and in `zerocheck`
to fold address bit 6 first: that is `checkZerocheckLow` and `zerocheckLow`, whose law is proved
(`zerocheck_low_correct`). With it both phases accept exactly what the deployed verifier accepts, with no relabelling
(`zerocheck_accepts_iff`, `lincheck_accepts_iff`), and hand the opening the deployed claims (`phases_run`), which
denote the same evaluation of the table the deployed commitment packs (`claim_holds_iff`, `claim_packed`). The lincheck's
half takes one hypothesis, `FoldRealizes c S.model`: the deployed verifier's fold of its own circuit description is the
fold of the constraints' A and B, with its pin. The lincheck needs no change: it already binds the top bit first and
reverses its coins, as the deployed one does. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128 ZcOut LcOut CircuitFold bindAndZerocheck abcClaims)

/-! ## The two phases of one run -/

/-- **The two phases of one accepting deployed run, read by the typed checks**: with the zerocheck's points in the order
of its coins, both checks hold on the proof's numbers and the record's coins, and the two claims the deployed verifier
opens are the typed ones, in order. -/
theorem phases_run (S : Constraints) (hm : 14 ≤ S.m) (c : CircuitFold) (realizes : FoldRealizes c S.model)
    (digest cap : ByteArray) (p : _root_.Flock.Proof) (t t₁ t₂ : _root_.Flock.Transcript) (zc : ZcOut) (lc : LcOut)
    (wf : RoundsWF t.rounds) (first : bindAndZerocheck S.m digest cap p.zerocheck t = .ok (zc, t₁))
    (second : _root_.Flock.lincheck c zc p.lincheck t₁ = .ok (lc, t₂)) :
    let r := checkZerocheckLow skip pinned S (zerocheckResponse S p.zerocheck) (zerocheckCoins S t.rounds t.k)
    let q := checkLincheck lagrange S r.1 (lincheckResponse S p.lincheck)
      (lincheckCoins S t.rounds (t.k + 3 + (S.m - 6)))
    r.2.Holds ∧ Hold q.2 ∧ IsClaim S (abcClaims S.m S.kLog zc lc)[0]! q.1 ∧
      IsClaim S (abcClaims S.m S.kLog zc lc)[1]! (r.1.cClaim lagrange) := by
  obtain ⟨-, product, same, rounds, k⟩ := zerocheck_run S hm digest cap p.zerocheck t t₁ zc wf first
  have run := lincheck_run S c zc _ p.lincheck t₁ realizes same t₂ lc second
  rw [rounds, k] at run
  exact ⟨product, run⟩

/-! ## An honest run in the deployed order, which the top order rejects -/

/-- At the first skip point the first skip weight is 1. -/
theorem lagrange_at (z : F128) (h : read z = FlockLevel3.nodeS 0) : lagrange z 0 = 1 := by
  have inj : Set.InjOn FlockLevel3.nodeS (Finset.univ : Finset (Fin 64)) := fun a _ b _ h =>
    FlockLevel3.nodeS_injective h
  have key := FlockLevel3.lagS_interp (Lagrange.basis Finset.univ FlockLevel3.nodeS 0)
    (by rw [Lagrange.natDegree_basis inj (Finset.mem_univ _)]; simp) (read z)
  rw [Finset.sum_eq_single 0 (fun s _ hs => by
    rw [Lagrange.eval_basis_of_ne (Ne.symm hs) (Finset.mem_univ s), mul_zero]) (by simp),
    Lagrange.eval_basis_self inj (Finset.mem_univ _), mul_one, h, Lagrange.eval_basis_self inj (Finset.mem_univ _),
    ← h] at key
  have weight : read (lagrange z 0) = FlockLevel3.lagS (read z) 0 := rfl
  exact read.injective ((weight.trans key).trans (map_one read).symm)

/-- **The counterexample**: 128 blocks of 128 bits, A and B the identity, bit 0 pinned. On some coins, the honest run
that binds bit 6 first passes both checks with the points in the order of the coins, and with `checkZerocheck`'s points
the zerocheck's product still holds and the lincheck's equation fails. -/
theorem top_order_rejected : ∃ (c : ZerocheckCoins F128 (identityConstraints 7))
    (l : LincheckCoins F128 (identityConstraints 7)),
    let S := identityConstraints 7
    let r := zerocheckLow lagrange skip pinned S (firstBits 7) c
    let q := (lincheck lagrange S (firstBits 7) r.1 l).2
    let low := checkZerocheckLow skip pinned S r.2 c
    let top := checkZerocheck skip pinned S r.2 c
    Satisfies S (firstBits 7) ∧ (low.2.Holds ∧ Hold (checkLincheck lagrange S low.1 q l).2) ∧
      top.2.Holds ∧ ¬ Hold (checkLincheck lagrange S top.1 q l).2 := by
  obtain ⟨first, at_first⟩ := read.surjective (FlockLevel3.nodeS 0)
  let c : ZerocheckCoins F128 (identityConstraints 7) :=
    ⟨fun _ => 0, first, fun i => if i.val = 0 then 1 else 0⟩
  let l : LincheckCoins F128 (identityConstraints 7) := ⟨0, 0, 0, fun _ => 0⟩
  refine ⟨c, l, firstBits_satisfies 7, ?_⟩
  obtain ⟨same, product, true_⟩ := zerocheck_low_correct lagrange skip pinned facts fixed (identityConstraints 7)
    (firstBits 7) c (firstBits_satisfies 7) fun _ => zero_ne_one
  have key := top_order_rejects 7 lagrange _ l true_
  have reversed : (checkZerocheck skip pinned (identityConstraints 7)
      (zerocheckLow lagrange skip pinned (identityConstraints 7) (firstBits 7) c).2 c).1 =
      (zerocheckLow lagrange skip pinned (identityConstraints 7) (firstBits 7) c).1.reversed := by
    rw [← same]
    exact (Evaluations.reversed_reversed _).symm
  refine ⟨⟨product, ?_⟩, product, ?_⟩
  · rw [same]
    exact key.1
  · rw [reversed, key.2]
    have point : (zerocheckLow lagrange skip pinned (identityConstraints 7) (firstBits 7) c).1.z = first := rfl
    rw [point, lagrange_at first at_first]
    have r₀ : l.rounds (0 : Fin 1) = 0 := rfl
    have a₀ : l.α = 0 := rfl
    have ρ₀ : (zerocheckLow lagrange skip pinned (identityConstraints 7) (firstBits 7) c).1.ρ (0 : Fin 8) = 1 := rfl
    have ρ₁ : (zerocheckLow lagrange skip pinned (identityConstraints 7) (firstBits 7) c).1.ρ (Fin.last 7) = 0 := rfl
    rw [r₀, a₀, ρ₀, ρ₁]
    simp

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

/-- **What `checkZerocheck`'s c claim says instead**: it is true of a table exactly when the claim the deployed verifier
opens, on the same messages and coins, is true of the table with address bits 6 to m - 1 reversed. The commitment packs
bits 0 to 6 into one element, so it does not commit to that table. -/
theorem top_order_claim {S : Constraints} (m : ZerocheckResponse F128 S) (c : ZerocheckCoins F128 S) (z : Table S) :
    ((checkZerocheck skip pinned S m c).1.cClaim lagrange).Holds z ↔
      extension (m := S.m) ((checkZerocheckLow skip pinned S m c).1.cClaim lagrange).skip
          ((checkZerocheckLow skip pinned S m c).1.cClaim lagrange).point (fun a => bit z (flipAddress (S.m - 6) a)) =
        ((checkZerocheckLow skip pinned S m c).1.cClaim lagrange).value := by
  rw [← extension_reversed]
  simp only [Claim.Holds, Evaluations.cClaim, checkZerocheckLow, Evaluations.reversed, Fin.rev_rev]

end Constructions.FlockTyped.Deployed
