import Proofs.Constructions.FlockTyped.DeployedSessionConverse
import Proofs.Constructions.FlockTyped.MaskedRepetitionLaw
import Proofs.Flock.Soundness.Discharge.ZkExec.Statements

/-! **What the masked session takes of the deployed masked front**, its replay and ring switch: that an accepting run
gives the typed front's clear equations and its rows (`FrontRun`), and that it runs where the clear equations hold
(`FrontRuns`). The front's total and basis are the plain ring switch's (`frontAt_total`, `frontAt_batched`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine Verity
open _root_.Flock (F128 Stmt Setup Round Transcript Switched)
open _root_.Flock.RecAlgebra (Fits)

/-- The deployed layout of a repetition's pads. -/
def layoutOf (S : Constraints) : _root_.Flock.Zk.PadLayout := .new S.m S.kLog (firstLanes S.m)

-- `layoutOf`, `FormIs` and `RowsAre` are to be replaced by the shared ones of `DeployedForms.lean`.

/-- A deployed form is a typed one. -/
structure FormIs {k : ℕ} (x : _root_.Flock.Zk.Lin) (a : Affine F128 k) : Prop where
  const : x.c = a.const
  size : x.a.size = k
  coeff : ∀ i : Fin k, x.a[i.val]! = a.coeff i

/-- Deployed constraints, each zero where it holds, are the typed rows in order. -/
def RowsAre {k : ℕ} (cons : Array (String × _root_.Flock.Zk.Lin)) (rows : List (Equation (Affine F128 k))) : Prop :=
  List.Forall₂ (fun c e => FormIs c.2 (e.1 + e.2)) cons.toList rows

theorem RowsAre.append {k : ℕ} {c d : Array (String × _root_.Flock.Zk.Lin)} {l m : List (Equation (Affine F128 k))}
    (a : RowsAre c l) (b : RowsAre d m) : RowsAre (c ++ d) (l ++ m) := by
  unfold RowsAre
  rw [Array.toList_append]
  exact List.rel_append a b

/-- The typed masked front on a decoded proof and a record's rounds; no part of it reads the opening. -/
def frontAt (S : Constraints) (points : Array (Array F128)) (p : _root_.Flock.Proof) (o : HiddenResponse ByteArray F128 F128)
    (oc : OpeningCoins F128) (R : Array Round) :=
  maskedFront lagrange skip pinned packing S (link S (linkPoints S points))
    (⟨zerocheckResponse S p.zerocheck, lincheckResponse S p.lincheck, ringSwitchResponse S p.ringSwitches, o⟩ :
      MaskedMessages ByteArray F128 F128 S) p.zerocheck.finalC (repetitionCoins S R oc)

theorem frontAt_opening (S : Constraints) (points : Array (Array F128)) (p : _root_.Flock.Proof)
    (o o' : HiddenResponse ByteArray F128 F128) (oc oc' : OpeningCoins F128) (R : Array Round) :
    frontAt S points p o oc R = frontAt S points p o' oc' R := rfl

/-- The deployed masked front: the replay, then the ring switch on the two masked claims at their slices' values. -/
def frontProg (st : Setup) (lay : _root_.Flock.Zk.PadLayout) (p : _root_.Flock.Proof) (root : ByteArray)
    (extras : Array _root_.Flock.Claim) : Transcript.TM (_root_.Flock.Zk.Replayed × F128 × Array Switched) := do
  let rp ← _root_.Flock.Zk.replay st lay p root
  let ab := rp.claims[0]!
  let c := rp.claims[1]!
  let (T, sws) ← _root_.Flock.ringSwitch st.m
    (#[{ ab with value := _root_.Flock.Zk.claimCheck ab p.ringSwitches[0]! },
      { c with value := _root_.Flock.Zk.claimCheck c p.ringSwitches[1]! }] ++ extras) p.ringSwitches
  pure (rp, T, sws)

/-- The five rows the deployed front owes: the replay's three and the ring switch's two. -/
def frontRows (rp : _root_.Flock.Zk.Replayed) (p : _root_.Flock.Proof) : Array (String × _root_.Flock.Zk.Lin) :=
  rp.cons ++ #[("ring switch ab", rp.abValue.addConst (_root_.Flock.Zk.claimCheck rp.claims[0]! p.ringSwitches[0]!)),
    ("ring switch c", rp.cValue.addConst (_root_.Flock.Zk.claimCheck rp.claims[1]! p.ringSwitches[1]!))]

section statement
variable (st : Stmt) (h : StmtWF st) (wf : RegionsWF st)

/-- What a run of the deployed masked front gives, from round 0. -/
def FrontRun : Prop := ∀ (p : _root_.Flock.Proof) (root P : ByteArray) (rs : Array Round) (points : Array (Array F128))
  (extras : Array _root_.Flock.Claim) (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128)
  (rp : _root_.Flock.Zk.Replayed) (T : F128) (sws : Array Switched) (t' : Transcript),
  let S := constraintsOf st h wf
  14 ≤ st.m → RoundsWF rs → points.size = 2 → (∀ q ∈ points.toList, q.size = st.mPts) →
  st.extraClaims points = .ok extras →
  frontProg (Setup.ofCircuit st) (layoutOf S) p root extras ⟨rs, 0, P⟩ = .ok ((rp, T, sws), t') →
    let f := frontAt S points p o oc rs
    Hold f.2.1 ∧ RowsAre (frontRows rp p) f.2.2 ∧ T = (rsAt S p points rs).1.total ∧
      sws = switched S (claimsOf (claimsAt S p points rs)) rs (switchStart S) ∧
      (∀ k < S.claims, (rs[switchStart S + k]!).coins.size = 7) ∧ t'.rounds = rs ∧ t'.k = switchStart S + S.claims + 1

/-- That the deployed masked front runs where the typed one's clear equations hold: over a coin array of the phases'
    counts, from any pending bytes, on every record that fits it with some bytes. -/
def FrontRuns : Prop := ∀ (p : _root_.Flock.Proof) (root : ByteArray) (points : Array (Array F128))
  (extras : Array _root_.Flock.Claim) (κ : Array (Array F128)) (o : HiddenResponse ByteArray F128 F128)
  (oc : OpeningCoins F128),
  let S := constraintsOf st h wf
  14 ≤ st.m → (∀ r ∈ st.c.ranges.toList, FlockComplete.JsonRT.SlotOk st.c r) → points.size = 2 →
  (∀ q ∈ points.toList, q.size = st.mPts) → st.extraClaims points = .ok extras →
  PhaseCoins st.m st.c.kLog S.claims κ 0 → p.ringSwitches.size = S.claims →
  (∀ k < S.claims, (p.ringSwitches[k]!).size = 128) → Hold (frontAt S points p o oc (Converse.roundsOf κ)).2.1 →
    ∀ P : ByteArray, ∃ F : ℕ → ByteArray, ∀ rs, Fits κ F rs 0 (switchStart S + S.claims + 1) → RoundsWF rs →
      ∃ out, frontProg (Setup.ofCircuit st) (layoutOf S) p root extras ⟨rs, 0, P⟩ =
        .ok (out, ⟨rs, switchStart S + S.claims + 1, ByteArray.empty⟩)

end statement

/-- The masked front's total and basis are the plain ring switch's on the same numbers: neither reads a claim's value. -/
theorem frontAt_batched (S : Constraints) (points : Array (Array F128)) (p : _root_.Flock.Proof)
    (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128) (R : Array Round) :
    (frontAt S points p o oc R).1.basis = (rsAt S p points R).1.basis ∧
      ∀ hp, (frontAt S points p o oc R).1.total.eval hp = (rsAt S p points R).1.total := by
  constructor
  · have points : ∀ {A : Type} [Sent F128 A] (cs : Fin S.claims → Claim F128 A S) (cs' : Fin S.claims → Claim F128 F128 S)
        (c : RingSwitchCoins F128 S), (∀ k, (cs k).point = (cs' k).point) →
        switchBasis packing S cs c = switchBasis packing S cs' c := fun cs cs' c e => by
      have t : ∀ k, (cs k).tail = (cs' k).tail := fun k => by unfold Claim.tail; rw [e k]
      simp only [switchBasis, t]
    simp only [frontAt, maskedFront, rsAt, checkRingSwitch_eq]
    exact points _ _ _ fun k => by unfold claimsAt gather; split_ifs <;> rfl
  · intro hp
    simp only [frontAt, maskedFront, rsAt, checkRingSwitch_eq, eval_hadd]
    exact (congrArg (· + _) (eval_zero hp)).trans rfl

/-- The masked front's total is a number in the clear, as a form. -/
theorem frontAt_total (S : Constraints) (points : Array (Array F128)) (p : _root_.Flock.Proof)
    (o : HiddenResponse ByteArray F128 F128) (oc : OpeningCoins F128) (R : Array Round) :
    (frontAt S points p o oc R).1.total = Affine.clear (rsAt S p points R).1.total := by
  simp only [frontAt, maskedFront, rsAt, checkRingSwitch_eq]
  show (⟨0 + _, fun _ => 0⟩ : Affine F128 (padCount S)) = ⟨_, fun _ => 0⟩
  congr 1

end Constructions.FlockTyped.Deployed
