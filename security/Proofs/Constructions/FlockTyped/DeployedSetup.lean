import Proofs.Constructions.FlockTyped.DeployedRepetition

/-! **What the deployed setup checks of the ranges the lincheck folds**: each has its circuit's slot type
(`setup_slots`), so at a statement either row path returned the two linchecks accept the same messages with nothing
assumed of the statement (`setup_lincheck_iff`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open FlockComplete.JsonRT (SlotOk hm_check_kinds)
open _root_.Flock (Stmt ZcOut F128)

variable {tags : _root_.Flock.Tags} {circuit pub : ByteArray} {coins : _root_.Flock.Coins}
  {tables : List (String × ByteArray)} {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

theorem parseCommit_kinds {c : _root_.Flock.Circuit}
    (h : _root_.Flock.HmOut.parseCommit tags circuit tables = .ok c) : ∀ r ∈ c.ranges.toList, SlotOk c r := by
  cases hi : tags.isTmpl
  · rw [_root_.FlockSoundness.parseCommit_flat hi] at h
    obtain ⟨-, ⟨-, hc⟩ | ⟨k, b, tm, c₀, hc, he⟩ | ⟨k, unit, c₀, hc, he⟩⟩ := Discharge.Hidden.parse_cases h
    · obtain ⟨_, checked⟩ := hm_parse_check_none hc
      exact hm_check_kinds checked
    · obtain ⟨_, checked⟩ := hm_parse_check_some hc
      have := hm_check_kinds checked
      rw [he]
      exact this
    · obtain ⟨_, checked⟩ := hm_parse_check_none hc
      have := hm_check_kinds checked
      rw [he]
      exact this
  · rw [_root_.FlockSoundness.parseCommit_tmpl hi] at h
    obtain ⟨tu, c₀, hp, -, -, rfl⟩ := TmplValue.parseTmpl_cases h
    obtain ⟨_, checked⟩ := hm_parse_checkPre hp
    have := hm_check_kinds checked
    exact this

/-- **The deployed setup checks every range's slot type**, on both row paths. -/
theorem setup_slots (built : Stmt.setupH tags circuit pub coins tables draw partition program = .ok st ∨
      Stmt.setupHidden tags circuit pub coins tables draw partition program = .ok st) :
    ∀ r ∈ st.c.ranges.toList, SlotOk st.c r := by
  rcases built with h | h
  · obtain ⟨_, checked⟩ : ∃ ls, _root_.Flock.HmRow.check st.c tags ls = .ok () := by
      cases typed : tags.typed
      · exact hm_parse_check (setupH_spec typed h).1
      · exact hm_parseTyped_check (setupH_spec_typed typed h).1
    exact hm_check_kinds checked
  · exact parseCommit_kinds (Discharge.Hidden.setupHidden_parseCommit h)

/-- **The two linchecks accept the same messages** at a statement the deployed setup returned, from the same
    evaluations, on a record that answers them. -/
theorem setup_lincheck_iff (built : Stmt.setupH tags circuit pub coins tables draw partition program = .ok st ∨
      Stmt.setupHidden tags circuit pub coins tables draw partition program = .ok st) (zc : ZcOut) :
    let S := constraintsOf st (setup_wf built).1 (setup_wf built).2
    ∀ (ev : Evaluations F128 F128 S) (p : _root_.Flock.LincheckProof) (t : _root_.Flock.Transcript),
      Outputs S zc ev → LcAnswered t st.c.kLog p →
      ((∃ out t', _root_.Flock.lincheck st.circuitFold zc p t = .ok (out, t')) ↔
        Hold (checkLincheck lagrange S ev (lincheckResponse S p) (lincheckCoins S t.rounds t.k)).2) :=
  fun ev p t same answered =>
    statement_lincheck_iff st (setup_wf built).1 (setup_wf built).2 (setup_slots built) zc ev p t same answered

end Constructions.FlockTyped.Deployed
