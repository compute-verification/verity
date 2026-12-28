import evidence.Constructions.Flock.Verifier.Decision
import evidence.Constructions.Flock.Verifier.LinkClaims

/-! The decision's graph evaluates to the deployed decision, on every input:
    the same acceptance and the same refusal. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local
open Lean (Json)

variable (v : Variant)

/-- The work of one repetition, as Core lists a graph's operations. -/
theorem rep_names (links : Nat) (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    Flow.names (rep v links spec st sch r) =
      ["stream","link claims","decode","admit","start"] ++ Flow.names (sumcheckFlow v (v.held st sch.1) (v.reducing st)) ++
      ["claims"] ++ Flow.names (ringSwitchFlow v (2 + links)) ++ Flow.names (openingFlow v st.merkle sch r) ++ ["close","consumed","root"] := by
  simp only [rep,names_bind,names_sub,names_ret,Step.unary,Step.binary,Step.ternary,List.append_assoc,List.cons_append,
    List.nil_append]

/-- One repetition's check as the steps in sequence. -/
def repCheck (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat)
    (sess : RunRecord) (files : Array ByteArray) : V ByteArray := do
  let stream ← streamOf spec r sess
  let extras ← st.extra sess.points
  let p ← v.decode (shapeOf v st sch.1 extras) files[r]!
  v.admit st sch.1 p
  let red ← (sumchecks (v.held st sch.1) (v.reducing st) (v.pads p) (v.inner p)).run (startOf spec r stream)
  let sw ← (ringSwitch st.m (sumcheckClaims v st p red.1 ++ extras) (v.inner p).ringSwitches).run red.2
  let op ← (opening (v.hide sch.2 r p) st.merkle sch.1 sw.1.1 (v.inner p).cap (ligeritoOf v p) (basis sw.1.2)).run sw.2
  let tr ← (·.2) <$> (v.close st sch.1 p red.1 op.1).run op.2
  consumed spec r stream tr
  rootOk v spec r p sess

theorem rep_eval (links : Nat) (spec : SessionSpec) (st : Setup)
    (sch : _root_.Flock.Schedule × Nat) (r : Nat) (sess : RunRecord) (files : Array ByteArray)
    (x : RepWire → Val (Kind.type v)) (hs : x .session = ⟨.session,sess⟩) (hf : x .files = ⟨.files,files⟩)
    (count : ∀ e, st.extra sess.points = .ok e → e.size = links) :
    Flow.eval (truth v) (rep v links spec st sch r) x =
      (fun cap _ => (⟨.bytes,cap⟩ : Val (Kind.type v))) <$> repCheck v spec st sch r sess files := by
  evaluate [rep,repCheck,Flow.eval_sub,hs,hf]
  refine bind_congr fun stream => bind_congr_ok fun extras linked => bind_congr fun p => bind_congr fun _ => ?_
  rw [sumcheckFlow_eval v (truth v) _ _ p (startOf spec r stream) _ rfl rfl]
  evaluate [Flow.eval_sub,hs,sumcheckLeaves,settled]
  refine bind_congr fun red => ?_
  rw [ringSwitchFlow_eval v (truth v) st.m (2 + links) (sumcheckClaims v st p red.1 ++ extras) p red.2
    (by rw [Array.size_append,count extras linked]; rfl) _ (by rfl) (by rfl) (by rfl)]
  evaluate [Flow.eval_sub,hs,switchedLeaves,sumcheckLeaves,settled]
  refine bind_congr fun sw => ?_
  rw [openingFlow_eval v st.merkle sch r p sw _ (by rfl) (by rfl)]
  evaluate [hs,openingLeaves,switchedLeaves,sumcheckLeaves,settled]
  rfl

/-- The session's checks as the steps in sequence. -/
def sessionCheck (spec : SessionSpec) (st : Setup) (record : String) (proofs : Array ByteArray) : V Unit := do
  oneTable spec st
  v.coins spec
  let sess ← Record.decode spec record
  publicsOk st sess
  let sch ← v.schedule st
  countOk spec proofs
  listedOk spec sess
  receivedOk spec sess proofs
  let c0 ← repCheck v spec st sch 0 sess proofs
  let c1 ← repCheck v spec st sch 1 sess proofs
  sameCap spec c0 c1

theorem session_eval {O : Type} (links : Nat) (spec : SessionSpec) (st : Setup)
    (record : String) (proofs : Array ByteArray) (rest : Flow (Kind.type v) Wire O)
    (k : V (O → Val (Kind.type v))) (x : Wire → Val (Kind.type v))
    (hr : x .record = ⟨.text,record⟩) (hp : x .proofs = ⟨.files,proofs⟩)
    (count : ∀ sess, Record.decode spec record = .ok sess → ∀ e, st.extra sess.points = .ok e → e.size = links)
    (after : ∀ y, y .record = ⟨.text,record⟩ → Flow.eval (truth v) rest y = k) :
    Flow.eval (truth v) (session v links spec st rest) x = sessionCheck v spec st record proofs >>= fun _ => k := by
  unfold session sessionCheck
  cases h : v.schedule st with
  | error e =>
    evaluate [hr,error_bind]
  | ok sch =>
    evaluate [Flow.eval_loop,hr,hp,ok_bind]
    refine bind_congr fun _ => bind_congr fun _ => bind_congr_ok fun sess read => bind_congr fun _ => bind_congr fun _ =>
      bind_congr fun _ => bind_congr fun _ => ?_
    simp only [Dataflow.iterateM,item_eval,Function.comp_def,Sum.elim_inr,bind_assoc,pure_bind]
    rw [rep_eval v links spec st sch _ sess proofs _ (by simp [repReads]) (by simp [repReads,hp]) (count sess read),
      rep_eval v links spec st sch _ sess proofs _ (by simp [repReads]) (by simp [repReads,hp]) (count sess read)]
    simp only [repRoots,map_eq_pure_bind,bind_assoc,pure_bind,Sum.elim_inr,Val.as_mk,id,Fin.val_zero,Fin.val_succ,
      Nat.zero_add]
    refine bind_congr fun _ => bind_congr fun _ => bind_congr fun _ => ?_
    exact after _ (by simp [bound,hr])

/-- The decision as the steps in sequence. -/
def decisionCheck (s : Setting) (messages : List Rounds.Message) : V Unit := do
  let m ← wholeBytes messages
  let proofs ← readFrames s m
  let text ← record s m proofs
  sameDraw s text
  let (spec,t) ← Plain.setupWith v.zk v.tags s.profile s.sample
  sessionCheck v spec (Setup.ofCircuit t) text proofs
  after v s.profile s.sample t text

theorem decide_eq_check (s : Setting) (messages : List Rounds.Message) :
    decide v s messages = decisionCheck v s messages := by
  unfold decide decision decisionCheck
  evaluate [Flow.eval_sub,start]
  refine bind_congr fun m => ?_
  rw [framesFlow_eval v s (truth v) m _ (by rfl)]
  evaluate [framesLeaves]
  refine bind_congr fun proofs => bind_congr fun text => bind_congr fun _ => ?_
  cases h : Plain.setupWith v.zk v.tags s.profile s.sample with
  | error e =>
    simp only [Flow.eval_bind,error_bind]
  | ok r =>
    obtain ⟨spec,t⟩ := r
    simp only [ok_bind]
    rw [session_eval v _ spec _ text proofs _
      (after v s.profile s.sample t text >>= fun u => pure fun _ => ⟨.unit,u⟩)]
    · simp only [bind_assoc,pure_bind]
      refine bind_congr fun _ => ?_
      exact bind_pure _
    · rfl
    · rfl
    · intro sess read e linked
      rw [extraClaims_size linked,decode_points read]
    · intro y hy
      simp only [Flow.eval_bind,Flow.eval_ret,Function.comp_def,hy,Val.as_mk,get_one,bind_assoc,
        pure_bind,bound_self]
      rfl

/-- The steps in sequence are the deployed decision of any profile whose
    verifier is the shared one over a check that, on one table, is the
    session's steps. -/
theorem check_eq_deployed (o : Ops)
    (check : SessionSpec → Array Setup → String → Array ByteArray → V Unit)
    (verifies : o.verify = Plain.verifyWith v.zk v.tags check v.files)
    (one : ∀ spec st record proofs, check spec #[st] record proofs = sessionCheck v spec st record proofs)
    (s : Setting) (messages : List Rounds.Message) :
    decisionCheck v s messages = decisionWith o s messages := by
  unfold decisionCheck decisionWith wholeBytes
  cases bytes messages with
  | none => rfl
  | some m =>
    simp only [pure_bind,readFrames]
    split
    · refine bind_congr fun proofs => bind_congr fun text => ?_
      rw [verifies]
      unfold Plain.verifyWith sameDraw after
      simp only [one]
      cases Plain.sameSample (Witness.recordDraw text) (some (norm s.sample)) <;> rfl
    · rfl

end Verity.Flock.Argument.Verifier
