module

public import Proofs.Constructions.FlockTyped.DeployedHiddenRows

/-! **Masked Flock's opening against the deployed verifier, forward** (`hidden_run`): at the deployed scheme and the
masked schedule, when `Flock.Zk.ligerito` accepts, the typed masked check on the deployed readings holds and returns
true, and the deployed lane phase's constraints are its hand-over's rows. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open _root_.Flock (F128 F256 LigeritoProof Round Transcript MerkleScheme)

/-- **The forward direction at the deployed scheme** (`hm96-sha512/v1`, its salts of 1536 bits): for 25 ≤ m ≤ 35 and
the deployed masked schedule, when the deployed masked opening accepts any prover's proof and level 0's hiding
messages, on the ring switch's T and basis (the switched claims of the deployed claims, which are the typed ones,
`same`, their points read from the record's rounds from round k₀, `seven`) and a record whose rounds are well formed:
the proof has the masked shape; the typed `checkHidden`, on the typed batched claim of total the clear T and the ring
switch's typed basis, holds its last equation and returns true; the record is `hiddenRec`; the deployed lane phase's
constraints are the check's hand-over rows; and the run ends at `hiddenEnd` on the same rounds. -/
theorem hidden_run (S : Constraints) (low : 25 ≤ S.m) (high : S.m ≤ 35) (sch : _root_.Flock.Schedule) (tPad : ℕ)
    (hsch : _root_.Flock.Zk.schedule false S.m = .ok (sch, tPad)) (claims : Array _root_.Flock.Claim)
    (cs : Fin S.claims → Claim F128 F128 S) (same : ∀ k : Fin S.claims, IsClaim S claims[k.val]! (cs k))
    (rounds : Array Round) (k₀ : ℕ) (seven : ∀ k : Fin S.claims, (rounds[k₀ + k.val]!).coins.size = 7) (T : F128)
    (cap : Array ByteArray) (p : LigeritoProof) (z : _root_.Flock.Zk.Level0Msgs) (r : ℕ) {t t' : Transcript}
    {rec : _root_.Flock.Zk.L0Rec} (hwf : FlockSoundness.Refine.RoundsWF t.rounds)
    (h : _root_.Flock.Zk.ligerito MerkleScheme.hm96Sha512 sch T cap p (_root_.Flock.basis (switched S claims rounds k₀))
      ⟨tPad, r, z⟩ t = .ok (rec, t')) :
    let b : Batched F128 (Affine F128 (padCount S)) S :=
      ⟨Affine.clear T, switchBasis packing S cs (ringSwitchCoins S rounds k₀)⟩
    let v := checkHidden omega packing.pack (fun c : F128 => c.lo.toNat) _root_.Flock.Zk.PAD_C hmNode hmLeaf 1536 S r
      cap.toList b ((hiddenResponse S.m p z).over (S := S) (fun s x => Affine.received x s.index) Affine.clear)
      (hiddenCoins S.m t.rounds t.k) (hiddenOpenings S.m word p)
    HiddenShape S.m cap p z ∧ Hold v.2.1 ∧ v.2.2 = true ∧ rec = hiddenRec S.m T p t.rounds t.k ∧
      (∃ lg, _root_.Flock.Zk.ligeritoConstraints (layoutOf S) rec p z = .ok lg ∧ RowsAre lg v.1) ∧
      t'.rounds = t.rounds ∧ t'.k = hiddenEnd S.m t.k := by
  intro b v
  have hH := hiddenMatches_of S.m low high sch tPad hsch
  obtain ⟨hs, hhold, hbit, hrec, hr, hk⟩ := hidden_check_forward hm96_hashes (by decide) pack_word S low high sch tPad
    hH b T cap p _ (fun initial levels hqe => basis_residual S claims cs same rounds k₀ seven initial levels _ hqe)
    ⟨tPad, r, z⟩ rfl hwf h
  refine ⟨hs, hhold, hbit, hrec, ?_, hr, hk⟩
  rw [hrec]
  have h3 := hH.1.2.2.2.2.2.1
  exact hidden_rows S b T rfl p z t.rounds t.k (by rw [hs.2.1, msgAt, ite_eq_right (by omega)]; omega) (by omega)

end Constructions.FlockTyped.Deployed
