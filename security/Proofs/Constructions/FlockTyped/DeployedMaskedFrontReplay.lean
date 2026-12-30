import Proofs.Constructions.FlockTyped.DeployedMaskedFront
import Proofs.Flock.Claims.Complete.ZkTables.ReplayGo

/-! **The deployed masked replay runs on a record that fits a coin array** (`replay_runs`): on the bytes the replay
frames before each of its rounds (`maskedBytes`, the phases' frames with the pads' label and root before the first
coin), from any pending bytes, it returns past the lincheck's last round wherever the circuit fold returns 64 entries. -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Setup Round Transcript)
open _root_.Flock.RecAlgebra (Fits AnswersL label_eq absorbBytes_eq absorbSlice_eq absorbF_eq check_eq
  sampleVec_of_answers sample_of_answers)
open FlockComplete (OkV)

/-- The bytes the masked replay and the ring switch frame before each round, from round 0 with `pending` before the
    first: the phases' (`phaseBytes`), with the pads' label and root before the first coin. -/
def maskedBytes (m kLog n : ℕ) (digest cap root : ByteArray) (p : Flock.Proof) (pending : ByteArray) (j : ℕ) :
    ByteArray :=
  if j = 0 then ⟨(pending.data.toList ++ encs [.label "flock-r1cs-v0".toUTF8, .bytes digest, .bytes cap,
      .label "flock-zerocheck-v0".toUTF8, .label _root_.Flock.Zk.LABEL_PADS.toUTF8, .bytes root, .sq 2 6]).toArray⟩
  else phaseBytes m kLog n digest cap p 0 pending j

/-- A match on a fold that returns goes on with its value. -/
theorem okv_fold {β : Type} {x : Except String (Array F128)} {f : Array F128 → Flock.Transcript.TM β}
    {t : Transcript} {Q : β → Transcript → Prop} (w : Array F128) (hx : x = .ok w) (h : OkV (f w) t Q) :
    OkV ((match x with | .ok v => pure v | .error err => throw err) >>= f) t Q := by
  subst hx
  exact OkV.ok_then rfl h

section run
variable {κ : Array (Array F128)} {F : ℕ → ByteArray} {rs : Array Round} {K : ℕ}

theorem answers_at (fits : Fits κ F rs 0 K) {j : ℕ} (hj : j < K) {L : List UInt8} (hF : F j = ⟨L.toArray⟩) :
    AnswersL (rs[j]!) L :=
  answersL_of (hF ▸ (fits_round fits (Nat.zero_le j) hj).2.2.2)

theorem count_at (fits : Fits κ F rs 0 K) {j : ℕ} (hj : j < K) {N : ℕ} (hN : (κ[j]!).size = N) : (rs[j]!).n = N :=
  (fits_round fits (Nat.zero_le j) hj).2.1.trans hN

end run

/-- **The masked replay runs**, from round 0 and any pending bytes, on a record that fits a coin array of the phases'
    counts with the replay's frames, wherever the circuit fold returns 64 entries: it ends past the lincheck's rounds
    with nothing pending. -/
theorem replay_runs (st : Setup) (hm : 14 ≤ st.m) (hk : 6 ≤ st.kLog) (hkm : st.kLog ≤ st.m) (lay : _root_.Flock.Zk.PadLayout)
    (p : Flock.Proof) (root : ByteArray) (n : ℕ) (P : ByteArray) (κ : Array (Array F128)) (rs : Array Round)
    (counts : PhaseCoins st.m st.kLog n κ 0) (K : ℕ) (far : 0 + 3 + (st.m - 6) + 3 + (st.kLog - 6) ≤ K)
    (fits : Fits κ (maskedBytes st.m st.kLog n st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p P) rs 0 K)
    (folds : ∀ α β lw ρ ts, lw.size = 64 → ρ.size = st.kLog - 6 → ts.size = st.kLog - 6 →
      ∃ w, st.fold.folded α β lw ρ ts = .ok w ∧ w.size = 64) :
    ∃ rp, _root_.Flock.Zk.replay st lay p root ⟨rs, 0, P⟩ =
      .ok (rp, ⟨rs, 0 + 3 + (st.m - 6) + 3 + (st.kLog - 6), ByteArray.empty⟩) := by
  have pb : ∀ j, j ≠ 0 → maskedBytes st.m st.kLog n st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p P j =
      phaseBytes st.m st.kLog n st.digest (p.cap.foldl (· ++ ·) ByteArray.empty) p 0 P j := fun j hj => by
    unfold maskedBytes; rw [if_neg hj]
  suffices hO : OkV (_root_.Flock.Zk.replay st lay p root) ⟨rs, 0, P⟩
      fun _ t' => t' = ⟨rs, 0 + 3 + (st.m - 6) + 3 + (st.kLog - 6), ByteArray.empty⟩ by
    obtain ⟨a, t', e, rfl⟩ := hO
    exact ⟨a, e⟩
  unfold _root_.Flock.Zk.replay
  refine OkV.ok_then (label_eq _ _) ?_
  refine OkV.ok_then (absorbBytes_eq _ _) ?_
  refine OkV.ok_then (absorbBytes_eq _ _) ?_
  refine OkV.ok_then (label_eq _ _) ?_
  refine OkV.ok_then (label_eq _ _) ?_
  refine OkV.ok_then (absorbBytes_eq _ _) ?_
  refine OkV.ok_then (sampleVec_of_answers (by decide) (count_at fits (j := 0) (by omega) counts.first)
    ((answers_at fits (j := 0) (by omega) (by unfold maskedBytes; rw [if_pos rfl])).of_eq ?_)) ?_
  · dsimp only
    simp only [label_enc, absorbBytes_enc]
    simp [encs]
  refine OkV.ok_then (sampleVec_of_answers (by omega) (count_at fits (j := 0 + 1) (by omega) counts.outer)
    ((answers_at fits (j := 0 + 1) (L := encs [.sq 2 (st.m - 13)]) (by omega) ?_).of_eq ?_)) ?_
  · rw [pb _ (by omega)]; unfold phaseBytes; rw [if_neg (by omega), if_pos rfl]
  · dsimp only; simp [encs]
  refine OkV.ok_then (absorbSlice_eq _ _) ?_
  refine OkV.ok_then (absorbSlice_eq _ _) ?_
  refine OkV.ok_then (sample_of_answers (count_at fits (j := 0 + 2) (by omega) counts.z)
    ((answers_at fits (j := 0 + 2)
      (L := encs [.vec p.zerocheck.round1ab.toList, .vec p.zerocheck.round1c.toList, .sq 1 1]) (by omega) ?_).of_eq ?_)) ?_
  · rw [pb _ (by omega)]; unfold phaseBytes; rw [if_neg (by omega), if_neg (by omega), if_pos rfl]
  · dsimp only
    simp only [absorbSlice_enc]
    simp [encs]
  -- the zerocheck's rounds
  refine OkV.bind (OkV.mono (OkV.forIn_range _ _
    (fun j b u => u.rounds = rs ∧ u.k = 0 + 3 + j ∧ u.pending = ByteArray.empty ∧
      b.2 = FlockComplete.Replay.pushes (fun i => (rs[0 + 3 + i]!).coins.getD 0 0) j) ?_ _ _ ⟨rfl, rfl, rfl, rfl⟩)
    fun b₁ t₁ h₁ => ?_)
  · intro i b u hi ⟨hR, hk', hp, hb⟩
    refine OkV.ok_then (absorbF_eq _ _) ?_
    refine OkV.ok_then (absorbF_eq _ _) ?_
    refine OkV.ok_then (sample_of_answers ?_ ?_) ?_
    · dsimp only
      rw [hR, hk']
      exact count_at fits (j := 0 + 3 + i) (by omega) (counts.rounds i hi)
    · dsimp only
      rw [hR, hk', hp]
      refine (answers_at fits (j := 0 + 3 + i) (L := encs [.one (p.zerocheck.rounds[i]!).1,
        .one (p.zerocheck.rounds[i]!).2, .sq 1 1]) (by omega) ?_).of_eq ?_
      · rw [pb _ (by omega)]; unfold phaseBytes
        rw [if_neg (by omega), if_neg (by omega), if_neg (by omega), if_pos (by omega),
          show 0 + 3 + i - (0 + 3) = i by omega]
      · simp only [absorbF_enc]
        simp [encs]
    refine OkV.pure ⟨_, rfl, by dsimp only; exact hR, by dsimp only; rw [hk']; rfl, rfl, ?_⟩
    dsimp only
    rw [hb, hR, hk']
    rfl
  obtain ⟨hR₁, hk₁, hp₁, hb₁⟩ := h₁
  sorry

end Constructions.FlockTyped.Deployed
