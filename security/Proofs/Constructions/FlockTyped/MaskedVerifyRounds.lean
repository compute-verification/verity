module

public import Proofs.Constructions.FlockTyped.MaskedVerify
public import Proofs.Flock.Soundness.Discharge.ZkExec.RunsFrames

/-! **A masked repetition's program, piece by piece** (`maskedProg_parts`): the front, the masked opening, its
constraints and the inner check, with the frames the run emits at the front's batched value; and the converse
(`maskedProg_of`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup Round Switched)
open _root_.Flock.Zk (ZkProof)

section prog
variable (st : Setup) (sch : _root_.Flock.Schedule) (tPad r : ℕ) (extras : Array _root_.Flock.Claim) (zp : ZkProof)

/-- **A run of the masked repetition's program, piece by piece**, on rounds that retain their bytes, with its frames. -/
theorem maskedProg_parts (rounds : Array Round) (dom : ByteArray) (tr : _root_.Flock.Transcript)
    (hsch : _root_.Flock.Zk.schedule st.wideLeaf st.m = .ok (sch, tPad))
    (hrun : (Discharge.ZkExec.repProg st sch tPad r extras zp).run (_root_.Flock.Transcript.init rounds dom) = .ok ((), tr))
    (hret : AllRetained rounds) :
    ∃ rp T sws t₁ rec t₂ lg,
      frontProg st (.new st.m st.kLog sch.k0) zp.proof zp.inner.root extras (_root_.Flock.Transcript.init rounds dom) =
        .ok ((rp, T, sws), t₁) ∧
      _root_.Flock.Zk.ligerito st.merkle sch T zp.proof.cap zp.proof.ligerito (_root_.Flock.basis sws) ⟨tPad, r, zp.level0⟩ t₁ =
        .ok (rec, t₂) ∧
      _root_.Flock.Zk.ligeritoConstraints (.new st.m st.kLog sch.k0) rec zp.proof.ligerito zp.level0 = .ok lg ∧
      _root_.Flock.Zk.verifyInner (.new st.m st.kLog sch.k0) zp.inner zp.proof.zerocheck.finalC (frontRows rp zp.proof ++ lg) t₂ =
        .ok ((), tr) ∧
      Emitted ⟨rounds, 0, ByteArray.empty⟩ tr (repFramesZ st sch dom (2 + extras.size) zp T) := by
  obtain ⟨h25, -, -, hk0, -, hdim, hlv, -, -⟩ := zk_schedule_seams _ _ _ _ hsch
  unfold Discharge.ZkExec.repProg at hrun
  rw [StateT.run] at hrun
  try dsimp only at hrun
  obtain ⟨rp, t₁, h₁, hrun⟩ := bind_ok hrun
  try dsimp only at hrun
  obtain ⟨⟨T, sws⟩, t₂, h₂, hrun⟩ := bind_ok hrun
  obtain ⟨rc, t₃, h₃, hrun⟩ := bind_ok hrun
  cases hv : _root_.Flock.Zk.ligeritoConstraints (_root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0) rc zp.proof.ligerito zp.level0 with
  | error e =>
    rw [hv] at hrun
    try dsimp only at hrun
    obtain ⟨_, _, h₄, _⟩ := bind_ok hrun
    cases h₄
  | ok v =>
    rw [hv] at hrun
    try dsimp only at hrun
    obtain ⟨lg, t₄, h₄, hrun'⟩ := bind_ok hrun
    clear hrun
    obtain ⟨rfl, rfl⟩ := pure_ok h₄
    refine ⟨rp, T, sws, t₂, rc, t₄, lg, ?_, h₃, hv, hrun', ?_⟩
    · unfold frontProg
      refine (_root_.Flock.RecAlgebra.tbind_of h₁).trans ?_
      exact (_root_.Flock.RecAlgebra.tbind_of h₂).trans rfl
    have e₀ : Emitted ⟨rounds, 0, ByteArray.empty⟩ (_root_.Flock.Transcript.init rounds dom) [.dom dom] :=
      emitted_absorb rfl rfl rfl (by rw [init_enc]; rfl)
    have r₀ : AllRetained (_root_.Flock.Transcript.init rounds dom).rounds := hret
    obtain ⟨hcs, e₁⟩ := replay_emitted st _ zp.proof zp.inner.root (by omega) r₀ h₁
    have e₂ := ringSwitch_emitted _ _ _ (by rw [size_two_append]; omega) _ _ _ (e₁.retained r₀) h₂
    rw [size_two_append] at e₂
    have e₃ := zkLigerito_frames _ sch _ _ _ _ _ hdim hlv hk0 (e₂.retained (e₁.retained r₀)) h₃
    have e₄ := verifyInner_emitted _ _ _ _ (e₃.retained (e₂.retained (e₁.retained r₀))) hrun'
    rw [size_inner_cons _ _ _ _ hcs (ligeritoConstraints_size hv)] at e₄
    have e := e₀.trans (e₁.trans (e₂.trans (e₃.trans e₄)))
    simpa only [repFramesZ, restFramesZ, List.append_assoc, List.cons_append, List.nil_append,
      List.singleton_append] using e

/-- The pieces' runs make the program's. -/
theorem maskedProg_of {t t₁ t₂ t₃ : _root_.Flock.Transcript} {rp : _root_.Flock.Zk.Replayed} {T : F128} {sws : Array Switched}
    {rec : _root_.Flock.Zk.L0Rec} {lg : Array (String × _root_.Flock.Zk.Lin)}
    (front : frontProg st (.new st.m st.kLog sch.k0) zp.proof zp.inner.root extras t = .ok ((rp, T, sws), t₁))
    (opening : _root_.Flock.Zk.ligerito st.merkle sch T zp.proof.cap zp.proof.ligerito (_root_.Flock.basis sws)
      ⟨tPad, r, zp.level0⟩ t₁ = .ok (rec, t₂))
    (constraints : _root_.Flock.Zk.ligeritoConstraints (.new st.m st.kLog sch.k0) rec zp.proof.ligerito zp.level0 = .ok lg)
    (inner : _root_.Flock.Zk.verifyInner (.new st.m st.kLog sch.k0) zp.inner zp.proof.zerocheck.finalC
      (frontRows rp zp.proof ++ lg) t₂ = .ok ((), t₃)) :
    Discharge.ZkExec.repProg st sch tPad r extras zp t = .ok ((), t₃) := by
  unfold frontProg at front
  obtain ⟨rp', u₁, h₁, front⟩ := bind_ok front
  obtain ⟨⟨T', sws'⟩, u₂, h₂, front⟩ := bind_ok front
  obtain ⟨e, rfl⟩ := pure_ok front
  obtain ⟨rfl, rfl, rfl⟩ : rp = rp' ∧ T = T' ∧ sws = sws' := by simpa using e
  unfold Discharge.ZkExec.repProg
  refine (_root_.Flock.RecAlgebra.tbind_of h₁).trans ?_
  refine (_root_.Flock.RecAlgebra.tbind_of h₂).trans ?_
  refine (_root_.Flock.RecAlgebra.tbind_of opening).trans ?_
  rw [constraints]
  exact inner

end prog

end Constructions.FlockTyped.Deployed
