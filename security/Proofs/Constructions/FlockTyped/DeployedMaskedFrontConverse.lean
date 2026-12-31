module

public import Proofs.Constructions.FlockTyped.DeployedMaskedFront
public import Proofs.Constructions.FlockTyped.DeployedMaskedFrontZerocheck

/-! **The deployed masked front runs where the typed one's clear equations hold** (`front_runs`), by its three spans
in turn (`replay_split`, `zcSpan_runs`, `lincheckSpan_runs`, `switchSpan_runs`), on a record that fits a coin array
with the bytes they frame (`maskedBytes`: the phases' frames, the pads' label and root before the first coin). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine _root_.Flock.Transcript
open _root_.Flock (F128 Stmt Setup Round Transcript)
open _root_.Flock.RecAlgebra (Fits AnswersL bind_of_ok)

/-- The bytes the masked front frames before each of its rounds, from round 0 with `pending` before the first: the
    phases' (`phaseBytes`), with the pads' label and root before the first coin. -/
def maskedBytes (m kLog n : ℕ) (digest cap root : ByteArray) (p : _root_.Flock.Proof) (pending : ByteArray) (j : ℕ) :
    ByteArray :=
  if j = 0 then ⟨(pending.data.toList ++ encs [.label "flock-r1cs-v0".toUTF8, .bytes digest, .bytes cap,
      .label "flock-zerocheck-v0".toUTF8, .label _root_.Flock.Zk.LABEL_PADS.toUTF8, .bytes root, .sq 2 6]).toArray⟩
  else phaseBytes m kLog n digest cap p 0 pending j

section answered
variable {m kLog n : ℕ} {digest cap root : ByteArray} {p : _root_.Flock.Proof} {P : ByteArray}
  {κ : Array (Array F128)} {rs : Array Round} {K : ℕ}
  (fits : Fits κ (maskedBytes m kLog n digest cap root p P) rs 0 K)
include fits

/-- Past round 0, a round answers the phases' frame. -/
theorem phase_at {j : ℕ} (lo : 0 < j) (hi : j < K) : (rs[j]!).answers (phaseBytes m kLog n digest cap p 0 P j) := by
  have := (fits_round fits (Nat.zero_le j) hi).2.2.2
  unfold maskedBytes at this
  rwa [ite_eq_right (by omega)] at this

theorem count_at {j : ℕ} (hi : j < K) {N : ℕ} (hN : (κ[j]!).size = N) : (rs[j]!).n = N :=
  (fits_round fits (Nat.zero_le j) hi).2.1.trans hN

variable (counts : PhaseCoins m kLog n κ 0) (far : 0 + 3 + (m - 6) + 3 + (kLog - 6) + n < K)
include counts far

/-- **The record answers the masked zerocheck's rounds.** -/
theorem masked_zerocheck_answered :
    MaskedZerocheckAnswered m digest cap root p.zerocheck ⟨rs, 0, P⟩ := by
  have at_ := fun j (lo : 0 < j) (hi : j < K) => phase_at fits lo hi
  refine ⟨⟨count_at fits (j := 0) (by omega) counts.first, answersL_of ?_⟩,
    ⟨count_at fits (j := 0 + 1) (by omega) counts.outer, answersL_of ?_⟩,
    ⟨count_at fits (j := 0 + 2) (by omega) counts.z, ?_⟩,
    fun i hi => ⟨count_at fits (j := 0 + 3 + i) (by omega) (counts.rounds i hi), ?_⟩⟩
  · have := (fits_round fits (Nat.zero_le 0) (by omega)).2.2.2
    unfold maskedBytes at this
    rwa [ite_eq_left rfl] at this
  · have := at_ (0 + 1) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_left rfl] at this
  · have := at_ (0 + 2) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl] at this
  · have := at_ (0 + 3 + i) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show 0 + 3 + i - (0 + 3) = i by omega] at this

/-- **The record answers the lincheck's rounds**, after the zerocheck's. -/
theorem masked_lincheck_answered :
    LcAnswered ⟨rs, 0 + 3 + (m - 6), ⟨(encs [.one p.zerocheck.finalA, .one p.zerocheck.finalB]).toArray⟩⟩ kLog
      p.lincheck := by
  have at_ := fun j (lo : 0 < j) (hi : j < K) => phase_at fits lo hi
  refine ⟨⟨count_at fits (j := 0 + 3 + (m - 6)) (by omega) counts.alpha, ?_⟩, ⟨count_at fits (j := 0 + 3 + (m - 6) + 1) (by omega) counts.beta, ?_⟩,
    fun j hj => ⟨count_at fits (j := 0 + 3 + (m - 6) + 2 + j) (by omega) (counts.lin j hj), ?_⟩,
    ⟨count_at fits (j := 0 + 3 + (m - 6) + 2 + (kLog - 6)) (by omega) counts.last, ?_⟩⟩
  · have := at_ (0 + 3 + (m - 6)) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left rfl] at this
  · have := at_ (0 + 3 + (m - 6) + 1) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_left rfl] at this
  · have := at_ (0 + 3 + (m - 6) + 2 + j) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left (by omega),
      show 0 + 3 + (m - 6) + 2 + j - (0 + 3 + (m - 6) + 2) = j by omega] at this
  · have := at_ (0 + 3 + (m - 6) + 2 + (kLog - 6)) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_left rfl] at this

/-- **The record answers the ring switch's rounds**, after the lincheck's. -/
theorem masked_switch_answered :
    let t : Transcript := ⟨rs, 0 + 3 + (m - 6) + 3 + (kLog - 6), ByteArray.empty⟩
    RsRounds t p.ringSwitches n (fun k => (t.rounds[t.k + k]!).coins) (t.rounds[t.k + n]!).coins := by
  intro t
  have at_ := fun j (lo : 0 < j) (hi : j < K) => phase_at fits lo hi
  refine ⟨(fits_round fits (Nat.zero_le _) far).1, fun i hi => count_at fits (j := 0 + 3 + (m - 6) + 3 + (kLog - 6) + i) (by omega) (counts.points i hi),
    fun i hi => rfl, fun i hi => ?_, count_at fits far counts.batch, rfl, ?_⟩
  · have := at_ (0 + 3 + (m - 6) + 3 + (kLog - 6) + i) (by omega) (by omega)
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_left (by omega), show 0 + 3 + (m - 6) + 3 + (kLog - 6) + i - (0 + 3 + (m - 6) + 3 + (kLog - 6)) = i by omega]
      at this
  · have := at_ (0 + 3 + (m - 6) + 3 + (kLog - 6) + n) (by omega) far
    rwa [phaseBytes, ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega), ite_eq_right (by omega),
      ite_eq_right (by omega)] at this

end answered

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- **The deployed masked front runs where the typed one's clear equations hold**: its zerocheck and lincheck spans owe
    rows, not checks, and its ring switch checks the masked claims against their own slices and the link claims by
    their equations. -/
theorem front_runs : FrontRuns st h wf := by
  intro p root points extras κ o oc S hm slots two size links counts count slices holds P
  have m : S.m = st.m := constraintsOf_m st h wf
  have ms : (Setup.ofCircuit st).m = S.m := m.symm
  have hm' : 14 ≤ S.m := by omega
  have hm7 : 7 ≤ S.m := by omega
  rw [← m] at counts
  refine ⟨maskedBytes S.m S.kLog S.claims (Setup.ofCircuit st).digest (p.cap.foldl (· ++ ·) ByteArray.empty) root p P,
    fun rs fits record => ?_⟩
  have far : 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims < switchStart S + S.claims + 1 := by
    unfold switchStart; omega
  obtain ⟨x, hz⟩ := zcSpan_runs S hm' (Setup.ofCircuit st) ms p root _
    (masked_zerocheck_answered fits counts far)
  obtain ⟨-, -, seam, -⟩ := zcSpan_run S hm' _ ms p root _ _ record x hz
  have realizes : FoldRealizes (Setup.ofCircuit st).fold S.model := constraints_fold st h _
  have returns : ∀ (α β : F128) (lw ρ ts : Array F128), lw.size = 64 → ρ.size = S.kLog - 6 →
      ∃ w, (Setup.ofCircuit st).fold.folded α β lw ρ ts = .ok w := fun α β lw ρ ts hlw hρ => by
    obtain ⟨v, hv⟩ := FlockComplete.JsonRT.fold_ok st h.hk6 slots α hlw hρ
    exact ⟨_, FlockLevel3.folded_ok st α β lw ρ ts v hv⟩
  obtain ⟨rp, hl⟩ := lincheckSpan_runs S _ ms rfl realizes returns p x seam.ρ_size _
    (masked_lincheck_answered fits counts far)
  obtain ⟨-, -, lin⟩ := lincheckSpan_run S _ ms rfl realizes p x _ _ seam _ _ rp hl
  obtain ⟨hx, hlk⟩ := statement_link st h wf points two size extras links
  obtain ⟨⟨T, sws⟩, hs⟩ := switchSpan_runs S hm7 _ _ (link S (linkPoints S points)) _ _ extras lin.ab lin.c hx hlk
    p.ringSwitches count slices _ (masked_switch_answered fits counts far) (by simpa only [frontAt, maskedFront_eq, linkEquations] using holds)
  have hs' : switchSpan (Setup.ofCircuit st).m rp.claims[0]! rp.claims[1]! extras p.ringSwitches
      ⟨rs, 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6), ByteArray.empty⟩ =
      .ok ((T, sws), ⟨rs, 0 + 3 + (S.m - 6) + 3 + (S.kLog - 6) + S.claims + 1, ByteArray.empty⟩) := by
    rw [ms]; exact hs
  refine ⟨(rp, T, sws), ?_⟩
  unfold frontProg
  rw [replay_split]
  exact (bind_of_ok ((bind_of_ok hz).trans hl)).trans ((bind_of_ok hs').trans rfl)

end statement

end Constructions.FlockTyped.Deployed
