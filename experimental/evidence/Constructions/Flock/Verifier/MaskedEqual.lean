import evidence.Constructions.Flock.Zk
import evidence.Constructions.Flock.Verifier.PlainEqual

/-! Masked Flock on the same graph: the variant, and its deployed verifier,
    on one table, as the session's steps. -/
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
    constraints := fun st sch zp red rec => do
      let rp := red.replayed st.m st.kLog
      let lg ← _root_.Flock.Zk.ligeritoConstraints (_root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0) rec
        zp.proof.ligerito zp.level0
      return rp.cons ++ #[("ring switch ab",rp.abValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]!)),
        ("ring switch c",rp.cValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]!))] ++ lg }

/-- Masked Flock's deployed decoder is its layout's. -/
theorem masked_decode (sh : Shape) (file : ByteArray) : masked.decode sh file = _root_.Flock.Zk.decode sh file := by
  unfold _root_.Flock.Zk.decode Reader.runAll Variant.decode
  rw [masked_run]
  dsimp only [masked]
  cases (maskedLayout sh).run.run ⟨file,0⟩ with
  | error e => rfl
  | ok a =>
    by_cases stop : a.2.pos = file.size <;> simp only [ok_bind,maskedEnd,stop,↓reduceIte] <;> rfl

/-- Both decoders as one graph: the layout is the variant's. -/
theorem plain_decode_flow (sh : Shape) (file : ByteArray) (x : FileWire → Val (Kind.type plain)) (h : x .file = ⟨.bytes,file⟩) :
    Flow.eval (truth plain) (decodeFlow plain sh) x =
      (fun p _ => (⟨.proof,p⟩ : Val (Kind.type plain))) <$> _root_.Flock.decodeProof sh file := by
  rw [decode_flow plain sh file x h,plain_decode]

theorem masked_decode_flow (sh : Shape) (file : ByteArray) (x : FileWire → Val (Kind.type masked)) (h : x .file = ⟨.bytes,file⟩) :
    Flow.eval (truth masked) (decodeFlow masked sh) x =
      (fun p _ => (⟨.proof,p⟩ : Val (Kind.type masked))) <$> _root_.Flock.Zk.decode sh file := by
  rw [decode_flow masked sh file x h,masked_decode]

open _root_.Flock.Transcript in
theorem lift_through {α β : Type} (x : V α) (g : α → β) (k : β → TM Unit) :
    (match x with
      | .ok a => (pure a : TM α) >>= fun a => k (g a)
      | .error e => (throw e : TM α) >>= fun a => k (g a)) =
      liftM (x >>= fun a => pure (g a)) >>= k := by
  cases x <;> rfl

open _root_.Flock.Transcript in
/-- The end of the deployed repetition: the opening's constraints beside the
    sumchecks' and the ring switch's, then the inner proof. -/
theorem masked_close (st : Setup) (sch : _root_.Flock.Schedule) (zp : _root_.Flock.Zk.ZkProof)
    (red : Reduced _root_.Flock.Zk.Lin) (rec : _root_.Flock.Zk.L0Rec) :
    (do
      let rp := red.replayed st.m st.kLog
      let lay := _root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0
      let lg ← match _root_.Flock.Zk.ligeritoConstraints lay rec zp.proof.ligerito zp.level0 with
        | .ok v => pure v
        | .error e => throw e
      _root_.Flock.Zk.verifyInner lay zp.inner zp.proof.zerocheck.finalC
        (rp.cons ++ #[("ring switch ab",rp.abValue.addConst
            (_root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]!)),
          ("ring switch c",rp.cValue.addConst
            (_root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]!))] ++ lg) : TM Unit) =
      masked.close st sch zp red rec := by
  let lay := _root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0
  let rp := red.replayed st.m st.kLog
  refine Eq.trans ?_ ((lift_through (_root_.Flock.Zk.ligeritoConstraints lay rec zp.proof.ligerito zp.level0)
    (fun lg => rp.cons ++ #[("ring switch ab",rp.abValue.addConst
        (_root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]!)),
      ("ring switch c",rp.cValue.addConst (_root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]!))] ++ lg)
    (_root_.Flock.Zk.verifyInner lay zp.inner zp.proof.zerocheck.finalC)).trans ?_)
  · dsimp only [lay,rp]
    cases _root_.Flock.Zk.ligeritoConstraints (_root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0) rec
      zp.proof.ligerito zp.level0 <;> rfl
  · rfl

theorem masked_rep (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (pad r : Nat) (sess : RunRecord)
    (files : Array ByteArray) :
    _root_.Flock.Zk.verifyRep spec st sch pad sess 0 r files[r]! =
      repCheck masked spec st (sch,pad) r sess files := by
  unfold _root_.Flock.Zk.verifyRep repCheck streamOf repName consumed rootOk shapeOf
  simp only [← masked_decode]
  simp only [masked,throw_bind,refuse_bind]
  split
  · rename_i stream found
    simp only [found,pure_bind]
    refine bind_congr fun extras => bind_congr fun p => ?_
    split
    · rfl
    · split
      · rfl
      · simp only [StateT.run_bind,masked_sumchecks,masked_opening,bind_assoc,pure_bind,map_eq_pure_bind]
        refine bind_congr fun rp => bind_congr fun sw => bind_congr fun op => ?_
        exact congrArg (fun x : _root_.Flock.Transcript.TM Unit => x.run op.2 >>= _) (masked_close st sch p rp.1 op.1)
  · rename_i none
    cases h : Array.find? (fun x => x.name == toString spec.tables[0]! ++ toString "/rep" ++ toString r) sess.streams with
    | none => rfl
    | some stream => exact absurd h (none stream)

theorem masked_one (spec : SessionSpec) (st : Setup) (record : String) (proofs : Array ByteArray) :
    _root_.Flock.Zk.verify spec #[st] record proofs = sessionCheck masked spec st record proofs := by
  unfold _root_.Flock.Zk.verify sessionCheck oneTable publicsOk countOk listedOk receivedOk sameCap
  simp only [throw_bind,refuse_bind,List.size_toArray,List.length_cons,List.length_nil,Nat.zero_add,pure_bind,
    bind_assoc,mapM_one]
  split
  · rfl
  · split
    · rfl
    · refine bind_congr fun sess => bind_congr fun _ => bind_congr fun sch => ?_
      split
      · rfl
      · split
        · rfl
        · refine bind_congr fun _ => ?_
          simp
          rw [masked_rep spec st sch.1 sch.2 0 sess proofs,masked_rep spec st sch.1 sch.2 1 sess proofs]
          refine bind_congr fun c0 => bind_congr fun c1 => ?_
          split <;> rfl

/-- Masked Flock's decision is the evaluation of the same graph. -/
theorem masked_decide (s : Setting) (messages : List Rounds.Message) :
    decide masked s messages = decisionWith Masked.ops s messages :=
  (decide_eq_check masked s messages).trans
    (check_eq_deployed masked Masked.ops _root_.Flock.Zk.verify rfl masked_one s messages)

theorem masked_graph (s : Setting) : graphWith Masked.ops s (decide masked) = graphWith Masked.ops s := by
  have same : decide masked = decisionWith Masked.ops := by
    funext s messages
    exact masked_decide s messages
  rw [same]

end Verity.Flock.Argument.Verifier
