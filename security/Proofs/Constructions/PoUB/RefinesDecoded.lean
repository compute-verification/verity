import Proofs.Core.QSort
import Proofs.Constructions.PoUB.RefinesSession

/-!
# PoUB: a decoded commitment's plan is canonical

`canonical_of_decoded` discharges the hypothesis of `refines`: the verifier's decoder takes a commitment's plan from the
runs its registration file states, through `Plan.make?`, or as every unit of the store.
-/

set_option autoImplicit false

namespace Verity.Constructions.PoUB.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session Properties.Poub
open _root_.Constructions

/-- A plan made of runs is made of its own runs. -/
theorem make_self {rs : Array (ℤ × ℤ)} {n : ℕ} {pl : Plan} (h : Plan.make? rs n = some pl) :
    Plan.make? (runsOf pl) n = some pl := by
  have hr : runsOf pl = rs := by
    unfold Plan.make? at h
    simp only [Bool.not_eq_true', Option.bind_eq_bind, Option.bind_none] at h
    split at h
    · cases h
    split at h
    · cases h
    split at h
    · cases h
    rename_i hin
    split at h
    · cases h
    split at h
    · cases h
    cases h
    unfold runsOf
    refine Array.ext (by simp) fun i h1 h2 => ?_
    have h' := Array.any_eq_false.1 (Bool.not_eq_true _ ▸ hin) i h2
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at h'
    obtain ⟨⟨h3, h4⟩, -⟩ := h'
    simp only [Array.getElem_map]
    exact Prod.ext (by dsimp only; omega) (by dsimp only; omega)
  rw [hr]; exact h

open private lexLt endsOf from Poub.Plan in
theorem make_whole {n : ℕ} (h : 1 ≤ n) (h' : n < 2 ^ 64) : Plan.make? (runsOf (Plan.whole n)) n = some (Plan.whole n) := by
  have q : #[((0 : ℕ), n)].qsort lexLt = #[(0, n)] := Verity.QSort.qsort_sorted _ _ fun i hi j hj => by
    obtain rfl : i = 0 := by simpa using hi
    obtain rfl : j = 0 := by simpa using hj
    simp [lexLt]
  have e : (runsOf (Plan.whole n)).map (fun (f, c) => (f.toNat, c.toNat)) = #[(0, n)] := by simp [runsOf, Plan.whole]
  have r : runsOf (Plan.whole n) = #[((0 : ℤ), (n : ℤ))] := by simp [runsOf, Plan.whole]
  unfold Plan.make?
  dsimp only
  rw [e, q, r]
  simp [storeBlocks, h]
  rw [show Array.range 0 = #[] from rfl]
  exact ⟨by norm_num at h'; exact h', by omega, by simp, by simp, by simp [Plan.whole, endsOf]⟩

theorem units_of_make {node : ByteArray} {w c0 : ℕ} {x : String} {b n : ℕ} {k s r : ByteArray} {rows : ℕ}
    {reg : P2.Registration} (h : P2.Registration.make? node w c0 x b n k s r rows = .ok reg) :
    1 ≤ reg.units ∧ reg.units < 2 ^ 64 := by
  unfold P2.Registration.make? at h
  simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at h
  repeat' split at h
  all_goals cases h
  rename_i h3 h2 h1 _ _ _ _
  unfold P2.Registration.units P2.Registration.blocks
  simp only [P2.UNIT_BLOCKS, Bool.or_eq_true, decide_eq_true_eq, not_or] at *
  have : b * n ≤ 2 ^ 16 * 2 ^ 32 := Nat.mul_le_mul (by omega) (by omega)
  omega

/-- **The verifier's decoder gives canonical commitments**: its plan is every unit, or made of the runs it states. -/
theorem canonical_of_decoded {b : ByteArray} {c : P2Protocol.Commitment} (h : P2Protocol.decodeCommitment b = .ok c) :
    Canonical c.held := by
  have hh : P2Session.heldOf b = .ok c.held := by
    unfold P2Protocol.decodeCommitment at h
    simp only [bind, Except.bind, pure, Except.pure] at h
    split at h
    · cases h
    split at h
    · cases h
    · rename_i k; cases h; exact k
  generalize c.held = held at hh
  unfold P2Session.heldOf at hh
  simp only [bind, Except.bind, throw, throwThe, MonadExceptOf.throw, pure, Except.pure] at hh
  repeat' split at hh
  all_goals cases hh
  all_goals first
    | exact make_self (by assumption)
    | (rename_i hm _ _ _ _ _ _ _
       exact make_whole (units_of_make hm).1 (units_of_make hm).2)
    | (rename_i hm _ _ _
       exact make_whole (units_of_make hm).1 (units_of_make hm).2)

/-- **`refines` on the verifier's own input**: a commitment it decoded. -/
theorem refines_decoded {b : ByteArray} {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence}
    {out : P2Protocol.Public} {prof : Lean.Json} (width : ℕ) (decoded : P2Protocol.decodeCommitment b = .ok c)
    (ok : verify p c e = .accept out prof) : ∃ s ms, P2Protocol.replay p c e = .ok s ∧ Decoded e s ms ∧
      PoUB.accepts (scheme c.held.reg c.held.plan width) (session c) ms = true :=
  refines p c e out prof width (canonical_of_decoded decoded) ok

end Verity.Constructions.PoUB.Library
