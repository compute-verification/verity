import evidence.Constructions.Flock.Zk
import evidence.Constructions.Flock.Verifier.PlainEqual

/-! Masked Flock on the same graph: the variant, and its deployed verifier,
    on one table, as the session's steps. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Lean (Json)

/-- The two masked claims with the ring switch's checks as their values. -/
def maskedClaims (zp : _root_.Flock.Zk.ZkProof) (rp : _root_.Flock.Zk.Replayed) : Array Claim :=
  #[{ rp.claims[0]! with value := _root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]! },
    { rp.claims[1]! with value := _root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]! }]

@[reducible] def masked : Variant where
  zk := true
  tags := Masked.tags
  files := fun c i => PortRoots.checkOf c (Masked.tags i) i.publicFile
  coins := fun spec =>
    if spec.coinTree.isNone then throw "zk: the session's coins are not the keyed coin tree" else pure ()
  schedule := fun st => _root_.Flock.Zk.schedule st.wideLeaf st.m
  Proof := _root_.Flock.Zk.ZkProof
  saltLen := fun st => if st.merkle.saltBytes = 0 then none else some st.merkle.saltBytes
  decode := _root_.Flock.Zk.decode
  admit := fun st sch zp => do
    if zp.proof.params != pcsParams st.merkle sch then
      throw "R7/F2: the proof's PCS parameters are not the pinned fast100 parameters"
    if zp.inner.root.size != 64 then throw "zk: the pads' root is not 64 bytes"
  cap := fun zp => zp.proof.cap
  Reduced := _root_.Flock.Zk.Replayed
  Opened := _root_.Flock.Zk.L0Rec
  reduce := fun st sch zp =>
    _root_.Flock.Zk.replay st (_root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0) zp.proof zp.inner.root
  claims := fun _ zp rp => maskedClaims zp rp
  switches := fun zp => zp.proof.ringSwitches
  opening := fun st sch r zp sw =>
    _root_.Flock.Zk.ligerito st.merkle sch.1 sw.1 zp.proof.cap zp.proof.ligerito (basis sw.2) ⟨sch.2,r,zp.level0⟩
  close := fun st sch zp rp rec => do
    let lay := _root_.Flock.Zk.PadLayout.new st.m st.kLog sch.k0
    let lg ← match _root_.Flock.Zk.ligeritoConstraints lay rec zp.proof.ligerito zp.level0 with
      | .ok v => pure v
      | .error e => throw e
    _root_.Flock.Zk.verifyInner lay zp.inner zp.proof.zerocheck.finalC
      (rp.cons ++ #[("ring switch ab",rp.abValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[0]! zp.proof.ringSwitches[0]!)),
        ("ring switch c",rp.cValue.addConst
          (_root_.Flock.Zk.claimCheck rp.claims[1]! zp.proof.ringSwitches[1]!))] ++ lg)

theorem masked_rep (spec : SessionSpec) (st : Setup) (sch : _root_.Flock.Schedule) (pad r : Nat) (sess : RunRecord)
    (files : Array ByteArray) :
    _root_.Flock.Zk.verifyRep spec st sch pad sess 0 r files[r]! =
      repCheck masked spec st (sch,pad) r sess files := by
  unfold _root_.Flock.Zk.verifyRep repCheck streamOf repName consumed rootOk shapeOf
  simp only [masked,throw_bind,refuse_bind]
  split
  · rename_i stream found
    simp only [found,pure_bind]
    refine bind_congr fun extras => bind_congr fun p => ?_
    split
    · rfl
    · split
      · rfl
      · simp only [StateT.run_bind,bind_assoc,pure_bind,map_eq_pure_bind]
        refine bind_congr fun rp => bind_congr fun sw => bind_congr fun op => ?_
        rfl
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
