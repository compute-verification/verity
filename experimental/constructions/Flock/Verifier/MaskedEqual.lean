module

public import constructions.Flock.Masked
public import constructions.Flock.Verifier.FlockEqual

/-! Masked Flock on the same graph: the variant, and its deployed verifier,
    on one table, as the session's steps. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Lean (Json)
open Verity.Local

/-- The end of a masked file: the layout's. -/
def maskedEnd (file : ByteArray) (p : _root_.Flock.Zk.ZkProof) (stop : Nat) : V _root_.Flock.Zk.ZkProof :=
  if stop = file.size then pure p
  else throw s!"zk proof: the file has {file.size} bytes and its encoding ends at byte {stop}"

@[reducible] def masked : Variant where
  zk := true
  tags := Masked.tags
  files := fun c i => PortRoots.checkOf c (Masked.tags i) i.publicFile
  coins := fun spec =>
    if spec.coinTree.isNone then throw "zk: the session's coins are not the keyed coin tree" else pure ()
  schedule := fun st => _root_.Flock.Zk.schedule st.wideLeaf st.m
  Proof := _root_.Flock.Zk.ZkProof
  saltLen := fun st => if st.merkle.saltBytes = 0 then none else some st.merkle.saltBytes
  item := .masked
  layout := maskedLayout
  finish := maskedEnd
  admit := fun st sch zp => do
    if zp.proof.params != pcsParams st.merkle sch then
      throw "R7/F2: the proof's PCS parameters are not the pinned fast100 parameters"
    if zp.inner.root.size != 64 then throw "zk: the pads' root is not 64 bytes"
  inner := fun zp => zp.proof
  pads := fun zp => some zp.inner.root
  reducing := maskedReducing
  Value := _root_.Flock.Zk.Lin
  inhabited := inferInstance
  held := fun st sch => behind (_root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0)
  claimed := fun _ claim s => _root_.Flock.Zk.claimCheck claim s
  blinding := some fun zp => zp.level0
  closing := some {
    layout := fun st sch => _root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0
    inner := fun zp => zp.inner
    level0 := fun zp => zp.level0
    constraints := fun st _ zp red =>
      let rp := red.replayed st.m st.kLog
      rp.cons ++ #[("ring switch ab",rp.abValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]!)),
        ("ring switch c",rp.cValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]!))] }

/-- Masked Flock's deployed decoder is its layout's. -/
theorem masked_decode (sh : Shape) (file : ByteArray) : masked.decode sh file = _root_.Flock.Zk.decode sh file := by
  unfold _root_.Flock.Zk.decode Reader.runAll Variant.decode
  rw [masked_run]
  dsimp only [masked]
  cases (maskedLayout sh).run.run ⟨file,0⟩ with
  | error e => rfl
  | ok a =>
    by_cases stop : a.2.pos = file.size <;> simp only [ok_bind,maskedEnd,stop,↓reduceIte] <;> rfl

theorem masked_rep (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (pad r : Nat) (sess : RunRecord)
    (files : Array ByteArray) :
    _root_.Flock.Zk.verifyRep spec st sch pad sess 0 r files[r]! =
      repCheck masked spec st (sch,pad) r sess files := by
  unfold _root_.Flock.Zk.verifyRep repCheck streamOf repName consumed rootOk shapeOf
  simp only [← masked_decode]
  simp only [masked,Variant.close,throw_bind,ite_bind,StateT.run_bind,masked_sumchecks,masked_opening,bind_assoc,pure_bind,map_eq_pure_bind]
  cases Array.find? _ sess.streams with
  | none => rfl
  | some stream =>
    refine bind_congr fun extras => bind_congr fun p => ite_congr rfl (fun _ => rfl) fun _ =>
      ite_congr rfl (fun _ => rfl) fun _ => bind_congr fun rp => bind_congr fun sw => bind_congr fun op => ?_
    cases _root_.Flock.Zk.ligeritoConstraints _ op.1 _ _ <;> rfl

theorem masked_one (spec : SessionSpec) (st : Setup) (record : String) (proofs : Array ByteArray) :
    _root_.Flock.Zk.verify spec #[st] record proofs = sessionCheck masked spec st record proofs := by
  unfold _root_.Flock.Zk.verify sessionCheck oneTable publicsOk countOk listedOk receivedOk sameCap
  simp only [throw_bind,refuse_bind,List.size_toArray,List.length_cons,List.length_nil,Nat.zero_add,pure_bind,bind_assoc,mapM_one]
  simp [masked_rep]
  repeat' first | same_step | (split <;> rfl)

/-- Masked Flock's decision is the evaluation of the same graph. -/
theorem masked_decide (s : Setting) (messages : List Rounds.Message) :
    decide masked s messages = decisionWith Masked.ops s messages :=
  (decide_eq_check masked s messages).trans
    (check_eq_deployed masked Masked.ops _root_.Flock.Zk.verify rfl masked_one s messages)

theorem masked_graph (s : Setting) : graphWith Masked.ops s (decide masked) = graphWith Masked.ops s := by
  rw [show decide masked = decisionWith Masked.ops from funext fun s => funext (masked_decide s)]

end Verity.Flock.Argument.Verifier
