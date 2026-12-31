module

public import Proofs.Constructions.FlockTyped.DeployedMaskedOpeningContract
public import Proofs.Constructions.FlockTyped.VerifyCounts
public import Proofs.Flock.Soundness.Discharge.ZkExec.RunsStatements

/-! **The typed masked verifier at the wire** (`maskedVerifyBytes`), as `verifyBytes` is the plain one: the record and
the two proof files decoded by the deployed codec, the facts the typed check cannot see each by a decidable test, and
the typed masked repetition's check on the response, coins and openings read from them. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine FlockSoundness.Discharge.Exec FlockSoundness.Discharge.ZkExec Verity
open _root_.Flock (F128 Stmt Setup RunRecord StreamRec Round Schedule)
open _root_.Flock.Zk (ZkProof)

/-! ## What the typed check reads -/

/-- The round the inner argument's coins start from: after the masked opening's. -/
def innerStart (S : Constraints) : ℕ := hiddenEnd S.m (openingStart S)

/-- **A decoded masked proof, as the typed response.** -/
def maskedResponse (S : Constraints) (zp : ZkProof) : MaskedResponse ByteArray F128 S :=
  ⟨zp.inner.root, ⟨zerocheckResponse S zp.proof.zerocheck, lincheckResponse S zp.proof.lincheck,
    ringSwitchResponse S zp.proof.ringSwitches, hiddenResponse S.m zp.proof.ligerito zp.level0⟩,
    innerResponse zp.inner zp.proof.zerocheck.finalC⟩

/-- **The coins a masked repetition reads** from its stream's rounds. -/
def maskedCoins (S : Constraints) (rounds : Array Round) : MaskedCoins F128 S :=
  let o := hiddenCoins S.m rounds (openingStart S)
  ⟨repetitionCoins S rounds o.opening, o.pair, innerCoins rounds (innerStart S)⟩

/-- What the proof owes until after the session's last coin. -/
def maskedOpenings (S : Constraints) (zp : ZkProof) : MaskedOpenings ByteArray F128 :=
  ⟨hiddenOpenings S.m word zp.proof.ligerito, innerOpenings zp.inner⟩

/-- **The typed check of repetition r**, at the deployed data and the statement's link claims, against a cap. The pads'
    tree is hashed as the table's is: the deployed one is always `hm96-sha512/v1`, and the statements covered here
    commit their tables so. `parts` and `keep` are `checkMaskedRepetition`'s. -/
def maskedCheckAt (S : Constraints) (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (rounds : Array Round) (parts : CheckParts F128 S := plainParts lagrange packing S)
    (keep : Wide (Affine F128 (padCount S)) → Wide (Affine F128 (padCount S)) := id) : List (Equation F128) × Bool :=
  checkMaskedRepetition lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C hmNode hmLeaf hmTau 1536 innerPoint low S r
    cap.toList (link S (linkPoints S points)) (maskedResponse S zp) (maskedCoins S rounds) (maskedOpenings S zp)
    parts keep

/-! ## The decode -/

/-- What the deployed codec decodes of a masked session. -/
structure MaskedDecoded where
  sess : RunRecord
  sch : Schedule
  tPad : ℕ
  extras : Array _root_.Flock.Claim
  s₀ : StreamRec
  s₁ : StreamRec
  p₀ : ZkProof
  p₁ : ZkProof

/-- **The decode**, by the deployed codec: the record, the masked schedule, which serves m from 25 to 35, the extra
    claims, the two streams, and `Zk.decode` at the shape `Zk.verifyRep` decodes with. -/
def maskedDecode (st : Stmt) (text : String) (proofs : Array ByteArray) : Option MaskedDecoded := do
  let sess ← (_root_.Flock.Record.decode st.spec text).toOption
  let (sch, tPad) ← (_root_.Flock.Zk.schedule st.wideLeaf st.m).toOption
  let extras ← (st.extraClaims sess.points).toOption
  let s₀ ← streamOf st sess 0
  let s₁ ← streamOf st sess 1
  let p₀ ← (_root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) sch extras) proofs[0]!).toOption
  let p₁ ← (_root_.Flock.Zk.decode (shapeZK (Setup.ofCircuit st) sch extras) proofs[1]!).toOption
  pure ⟨sess, sch, tPad, extras, s₀, s₁, p₀, p₁⟩

/-! ## The tests -/

/-- The session's coins are the keyed tree's. -/
def coinsKeyed (st : Stmt) : Bool := st.spec.coinTree.isSome

/-- The pads' root is 64 bytes. -/
def rootSized (zp : ZkProof) : Bool := zp.inner.root.size == 64

/-- The proof holds exactly the numbers the run reads: a ring switch slice of 128 numbers for each claim, the masked
    opening's lists (`HiddenShape`) and the inner argument's column salts (`InnerWidths`), which the reader fixes. -/
def MaskedShaped (S : Constraints) (zp : ZkProof) (cap : Array ByteArray) : Prop :=
  zp.proof.ringSwitches.size = S.claims ∧ (∀ k < S.claims, (zp.proof.ringSwitches[k]!).size = 128) ∧
    HiddenShape S.m cap zp.proof.ligerito zp.level0 ∧ InnerWidths zp.inner

instance instDecidableMaskedShaped (S : Constraints) (zp : ZkProof) (cap : Array ByteArray) :
    Decidable (MaskedShaped S zp cap) := by unfold MaskedShaped; infer_instance

/-- The frames of repetition r, at the batched value of the typed ring switch. -/
def maskedFrames (st : Stmt) (sch : Schedule) (S : Constraints) (zp : ZkProof) (r : ℕ) (rounds : Array Round) :
    List Frame :=
  repFramesZ (Setup.ofCircuit st) sch (st.spec.domain st.spec.tables[0]! r).toUTF8 S.claims zp
    (totalAt S zp.proof rounds)

/-- Every round of the stream issues as many coins as the squeeze that closes it asks for and answers the bytes the
    verifier frames before them, and the stream has no round left over. -/
def maskedFramed (st : Stmt) (sch : Schedule) (S : Constraints) (zp : ZkProof) (r : ℕ) (s : StreamRec) : Bool :=
  let fs := maskedFrames st sch S zp r s.rounds
  (coinsOf s).toList.map (·.size) == sizes fs && (chunks fs).1.length == s.rounds.size &&
    (List.range s.rounds.size).all fun j => decide ((s.rounds[j]!).answers ⟨(encs ((chunks fs).1.getD j [])).toArray⟩)

/-- One masked repetition's tests the typed check cannot see, against the cap of the session's first proof. -/
def maskedRepetitionPasses (st : Stmt) (sch : Schedule) (S : Constraints) (cap : Array ByteArray)
    (zp : ZkProof) (r : ℕ) (s : StreamRec) : Bool :=
  paramsPinned st sch zp.proof && rootSized zp && decide (MaskedShaped S zp cap) && maskedFramed st sch S zp r s

/-- The typed check of one repetition: every equation holds, and every length, path and commitment is right. -/
def maskedAccepts (S : Constraints) (points : Array (Array F128)) (cap : Array ByteArray) (zp : ZkProof) (r : ℕ)
    (s : StreamRec) (parts : CheckParts F128 S := plainParts lagrange packing S)
    (keep : Wide (Affine F128 (padCount S)) → Wide (Affine F128 (padCount S)) := id) : Bool :=
  let v := maskedCheckAt S points cap zp r s.rounds parts keep
  v.2 && decide (Hold v.1)

/-- **The typed masked verifier, run from the bytes on the wire**: the deployed codec's decode, the tests the typed
    check cannot see, and both repetitions' typed checks. Beside the plain verifier's refusals (`verifyBytes`), whose
    tests it shares, each refusal of the deployed `Zk.verify` is one of these:
    - coins that are not the keyed tree's: `coinsKeyed`;
    - an m below 25, which the masked schedule does not serve: `maskedDecode`;
    - a proof file without level 0's hiding messages: `maskedDecode`, by the deployed `Zk.decode`;
    - a pads' root of another size: `rootSized`;
    - an equation of the pads, level 0's hand-over, the inner argument or a path that fails: `maskedAccepts`. The
      repeated evaluation of C is one of those equations, so the plain `repeats` has no twin. -/
def maskedVerifyBytes (st : Stmt) (h : StmtWF st) (wf : RegionsWF st) (text : String) (proofs : Array ByteArray) : Bool :=
  let S := constraintsOf st h wf
  match maskedDecode st text proofs with
  | none => false
  | some d =>
    let cap := d.p₀.proof.cap
    oneTable st && coinsKeyed st && publicsAccepted st d.sess && proofsHashed st d.sess proofs &&
      maskedRepetitionPasses st d.sch S cap d.p₀ 0 d.s₀ && capCommitted d.sess d.p₀.proof &&
      maskedRepetitionPasses st d.sch S cap d.p₁ 1 d.s₁ && sameCap d.p₀.proof d.p₁.proof &&
      maskedAccepts S d.sess.points cap d.p₀ 0 d.s₀ && maskedAccepts S d.sess.points cap d.p₁ 1 d.s₁

end Constructions.FlockTyped.Deployed
