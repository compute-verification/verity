module

public import Proofs.Constructions.FlockTyped.VerifySession
public import Proofs.Flock.Soundness.Discharge.ZkExec.Statements

/-! **The deployed masked session's checks of a one-table session, one by one** (`zk_verify_one_iff`), as
`verify_one_iff` gives the plain session's; masked, the session's coins are the keyed tree's too. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock

/-- **The deployed masked verdict on a one-table session, check by check.** -/
theorem zk_verify_one_iff (spec : SessionSpec) (st : Setup) (text : String) (proofs : Array ByteArray) :
    Flock.Zk.verify spec #[st] text proofs = .ok () ↔ spec.tables.size = 1 ∧ spec.coinTree.isSome = true ∧
      ∃ sess sch tPad c, Record.decode spec text = .ok sess ∧ Zk.schedule st.wideLeaf st.m = .ok (sch, tPad) ∧
      (forIn (#[st].zip sess.publics) PUnit.unit fun x _ => do x.1.publics x.2; pure (ForInStep.yield PUnit.unit)) =
        (.ok PUnit.unit : Except String PUnit) ∧
      proofs.size = spec.repStreams.size ∧ sess.proofSha.size = spec.repStreams.size ∧
      (spec.repStreams.all fun x => sess.proofSha.any fun y => y.1 == x.2.2) = true ∧
      ((spec.repStreams.zip proofs).toList.all fun x =>
        !(Option.map (fun x => x.2) (Array.find? (fun y => y.1 == x.1.2.2) sess.proofSha) !=
          some (hexOf (spec.dg x.2)))) = true ∧
      Zk.verifyRep spec st sch tPad sess 0 0 proofs[0]! = .ok c ∧
      Zk.verifyRep spec st sch tPad sess 0 1 proofs[1]! = .ok c := by
  unfold Flock.Zk.verify
  dsimp only
  by_cases c0 : (#[st].size != spec.tables.size || #[st].size == 0) = true
  · rw [ite_eq_left c0]
    exact ⟨fun h => (by cases h), fun h => absurd c0 (by simp [h.1])⟩
  rw [ite_eq_right c0]
  have ht : spec.tables.size = 1 := by simp at c0; omega
  have tree : spec.coinTree.isNone = false ↔ spec.coinTree.isSome = true := by cases spec.coinTree <;> simp
  have one : (#[st] : Array Setup).size = 1 := rfl
  simp only [ht, true_and, Verity.Local.bind_eq_ok, ite_throw_ok, mapM_one_ok, punit_ok, forIn_ite_arr_ok, one, forIn_one_ok,
    bne_eq_false_iff_eq, Bool.or_eq_false_iff, Bool.not_eq_false', tree]
  constructor
  · rintro ⟨hc, sess, hd, hp, _, ⟨⟨sch, tPad⟩, hf, rfl⟩, hn, ⟨hs, ha⟩, hh, ⟨-, c₀, h₀, c₁, h₁, hc', -⟩, -⟩
    have hc' : c₀ = c₁ := FlockSoundness.Refine.bytes_eq_of_beq (by simpa [bne] using hc')
    subst hc'
    exact ⟨hc, sess, sch, tPad, c₀, hd, hf, hp, hn, hs, ha, hh, h₀, h₁⟩
  · rintro ⟨hc, sess, sch, tPad, c, hd, hf, hp, hn, hs, ha, hh, h₀, h₁⟩
    exact ⟨hc, sess, hd, hp, _, ⟨(sch, tPad), hf, rfl⟩, hn, ⟨hs, ha⟩, hh,
      ⟨_, c, h₀, c, h₁, by simp [bne, show (c == c) = true from beq_self_eq_true c.data], rfl⟩, rfl⟩
end Constructions.FlockTyped.Deployed
