import evidence.Constructions.Flock.Verifier.Decision

/-! The decision's graph evaluates to the deployed decision, on every input:
    the same acceptance and the same refusal. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local
open Lean (Json)

variable (v : Variant)

/-- The work of one repetition, as Core lists a graph's operations. -/
theorem rep_names (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat) :
    Flow.names (rep v spec st sch r) =
      ["stream","link claims","decode","admit","sumchecks","ring switch","opening","close","consumed","root"] := by
  simp [Flow.names,rep,Flow.bind,Dataflow.operations,Dataflow.operations_rewire,Step.unary,Step.binary,Step.ternary]

/-- One repetition's check as the steps in sequence. -/
def repCheck (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule × Nat) (r : Nat)
    (sess : RunRecord) (files : Array ByteArray) : V ByteArray := do
  let stream ← streamOf spec r sess
  let extras ← st.extra sess.points
  let p ← v.decode (shapeOf v st sch.1 extras) files[r]!
  v.admit st sch.1 p
  let red ← (v.reduce st sch.1 p).run (Transcript.init stream.rounds (spec.domain spec.tables[0]! r).toUTF8)
  let sw ← (ringSwitch st.m (v.claims st p red.1 ++ extras) (v.switches p)).run red.2
  let op ← (v.opening st sch r p sw.1).run sw.2
  let tr ← (·.2) <$> (v.close st sch.1 p red.1 op.1).run op.2
  consumed spec r stream tr
  rootOk v spec r p sess

theorem rep_eval (truth : Val (Kind.type v) → Option Bool) (spec : SessionSpec) (st : Setup)
    (sch : _root_.Flock.Schedule × Nat) (r : Nat) (sess : RunRecord) (files : Array ByteArray)
    (x : RepWire → Val (Kind.type v)) (hs : x .session = ⟨.session,sess⟩) (hf : x .files = ⟨.files,files⟩) :
    Flow.eval truth (rep v spec st sch r) x =
      (fun cap _ => (⟨.bytes,cap⟩ : Val (Kind.type v))) <$> repCheck v spec st sch r sess files := by
  simp only [rep,Flow.eval_bind,Flow.eval_ret,Step.unary,Step.binary,Step.ternary,Function.comp_def,
    bound,hs,hf,Val.as_mk,repCheck,get_one,get_two_first,get_two_second,get_three_first,get_three_second,
    get_three_third,reduceCtorEq,↓reduceIte,bind_assoc,pure_bind,map_eq_pure_bind]
  rfl

theorem item_eval {X Y : Type} (truth : Val (Kind.type v) → Option Bool) (p : Flow (Kind.type v) X Y)
    (y : Empty ⊕ X → Val (Kind.type v)) :
    Flow.eval truth (item v p) y =
      Flow.eval truth p (y ∘ Sum.inr) >>= fun z => pure (z ∘ Sum.elim Empty.elim id) := by
  simp only [item,Flow.eval,Dataflow.foldM_pipe,Dataflow.foldM_rewire]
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

theorem session_eval {O : Type} (truth : Val (Kind.type v) → Option Bool) (spec : SessionSpec) (st : Setup)
    (record : String) (proofs : Array ByteArray) (rest : Flow (Kind.type v) Wire O)
    (k : V (O → Val (Kind.type v))) (x : Wire → Val (Kind.type v))
    (hr : x .record = ⟨.text,record⟩) (hp : x .proofs = ⟨.files,proofs⟩)
    (after : ∀ y, y .record = ⟨.text,record⟩ → Flow.eval truth rest y = k) :
    Flow.eval truth (session v spec st rest) x = sessionCheck v spec st record proofs >>= fun _ => k := by
  unfold session sessionCheck
  cases h : v.schedule st with
  | error e =>
    simp only [Flow.eval_bind,Step.unary,Step.const,Function.comp_def,bound,hr,Val.as_mk,get_one,
      reduceCtorEq,↓reduceIte,bind_assoc,pure_bind,map_eq_pure_bind,error_bind]
  | ok sch =>
    simp only [Flow.eval_bind,Flow.eval_loop,Step.unary,Step.binary,Step.const,Function.comp_def,bound,hr,hp,Val.as_mk,get_one,
      get_two_first,get_two_second,ok_bind,
      reduceCtorEq,↓reduceIte,bind_assoc,pure_bind,map_eq_pure_bind]
    refine bind_congr fun _ => bind_congr fun _ => bind_congr fun sess => bind_congr fun _ => bind_congr fun _ =>
      bind_congr fun _ => bind_congr fun _ => ?_
    simp only [Dataflow.iterateM,item_eval,Function.comp_def,Sum.elim_inr,bind_assoc,pure_bind]
    rw [rep_eval v truth spec st sch _ sess proofs _ (by simp [repReads]) (by simp [repReads,hp]),
      rep_eval v truth spec st sch _ sess proofs _ (by simp [repReads]) (by simp [repReads,hp])]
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
  simp only [Flow.eval_bind,Step.unary,Step.binary,Function.comp_def,bound,start,Val.as_mk,get_one,
    get_two_first,get_two_second,reduceCtorEq,↓reduceIte,bind_assoc,pure_bind,map_eq_pure_bind]
  refine bind_congr fun m => bind_congr fun proofs => bind_congr fun text => bind_congr fun _ => ?_
  cases h : Plain.setupWith v.zk v.tags s.profile s.sample with
  | error e =>
    simp only [Flow.eval_bind,Step.const,map_eq_pure_bind,error_bind]
  | ok r =>
    obtain ⟨spec,t⟩ := r
    simp only [ok_bind]
    rw [session_eval v _ spec _ text proofs _
      (after v s.profile s.sample t text >>= fun u => pure fun _ => ⟨.unit,u⟩)]
    · simp only [bind_assoc,pure_bind]
      refine bind_congr fun _ => ?_
      exact bind_pure _
    · simp [bound]
    · simp [bound]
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
