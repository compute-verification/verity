import evidence.Constructions.Flock.Prover.RingSwitch
import evidence.Constructions.Flock.Prover.OpenMasked
import evidence.Constructions.Flock.Prover.Inner
import evidence.Constructions.Flock.Verifier.MaskedSumchecks
import Flock.Verify

/-! One repetition of the honest prover, one program for plain and masked
    Flock: the reduce phase, the ring switch, the opening, and what masked
    Flock proves of its pads. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (Level0Msgs L0Rec PadLayout Lin ZkProof)
open Verifier (maskedReducing)

/-- The batched claim's weight on the packed table. -/
def basisOf (l : Nat) (sws : Array Switched) : Array F128 :=
  let tabs := sws.map fun sw => (sw.gamma,eqTable sw.z,eqTable sw.rpp)
  (Array.range (2 ^ l)).map fun y => tabs.foldl (fun acc (g,ez,er) =>
    let v := ez[y]!
    acc + g * sumF 128 fun u => if v.bit u then er[u]! else 0) 0

def flatCap (cm : Committed) : ByteArray := cm.cap.foldl (· ++ ·) ByteArray.empty

/-- What the ring switch passes on: the vectors sent, the batched claim, and what it is about. -/
abbrev Batched := Array (Array F128) × F128 × Array Switched

/-- The proof both variants send of a repetition. -/
def proofFrom (ms : MerkleScheme) (sch : _root_.Flock.Schedule) (cm : Committed) (r : Reduced) (s : Batched)
    (lg : LigeritoProof) : _root_.Flock.Proof :=
  { cap := cm.cap, params := pcsParams ms sch, zerocheck := r.zerocheck, lincheck := r.lincheck, ringSwitches := s.1,
    ligerito := lg }

/-- **What a variant of Flock fixes of its repetition**: how it sends, the
    pads' root it binds, its rank test, its opening, and what it adds to the
    proof. E is what the opening leaves for that, P the variant's proof. -/
structure Side (C E P : Type) where
  send : Sends
  root : Option ByteArray
  test : RankTest
  opens : F128 → Committed → Array F128 → Array F128 → OM C (LigeritoProof × E)
  ends : _root_.Flock.Proof → E → PM C P

variable {C E P : Type} (ch : Channel C) (st : Setup) (sch : _root_.Flock.Schedule)

/-- The phases before the opening. -/
def phases (side : Side C E P) (cap : ByteArray) (tr : Table) (prior : Array (List F128)) (extras : Array Claim) :
    PM C (Reduced × Batched) := do
  let r ← reduce ch side.send (maskedReducing st) side.root cap tr
  let s ← switchPhase ch side.send (maskedReducing st) side.test prior tr r extras
  return (r,s)

/-- **One repetition of the prover**, on the trace `tr`, its packed table g committed as cm. -/
def repetition (side : Side C E P) (tr : Table) (g : Array F128) (cm : Committed) (prior : Array (List F128))
    (extras : Array Claim) : PM C P := do
  let d ← phases ch st side (flatCap cm) tr prior extras
  let l ← bare (side.opens d.2.2.1 cm g (basisOf (st.m - 7) d.2.2.2))
  side.ends (proofFrom st.merkle sch cm d.1 d.2 l.1) l.2

variable (salts : Array (Array ByteArray))

/-- **Flock.** -/
def plainSide : Side C Unit _root_.Flock.Proof where
  send := clear
  root := none
  test := none
  opens := fun T cm g basis => do return (← opening ch st.merkle sch salts T cm g basis,())
  ends := fun p _ => pure p

/-- The constraints on the pads: the verifier's own replay of the rounds so
    far, the two switched claims' checks, and level 0's lane phase. -/
def constraintsOf (lay : PadLayout) (root dom : ByteArray) (rounds : Array Round) (p : _root_.Flock.Proof) (zl : Level0Msgs)
    (rec : L0Rec) : V (Array (String × Lin)) := do
  let r ← (Zk.replay st lay p root).run (Transcript.init rounds dom)
  let lanes ← Zk.ligeritoConstraints lay rec p.ligerito zl
  return r.1.cons ++ #[("ring switch ab",r.1.abValue.addConst (Zk.claimCheck r.1.claims[0]! p.ringSwitches[0]!)),
    ("ring switch c",r.1.cValue.addConst (Zk.claimCheck r.1.claims[1]! p.ringSwitches[1]!))] ++ lanes

/-- Masked Flock proves that its pads satisfy the constraints. -/
def closing (lay : PadLayout) (dom : ByteArray) (pads : Pads) (ic : Padded) (p : _root_.Flock.Proof)
    (e : Level0Msgs × L0Rec) : PM C ZkProof := do
  let t ← get
  let cons ← liftM (constraintsOf st lay ic.root dom t.rounds p e.1 e.2)
  let inner ← innerOf ch lay pads ic p.zerocheck.finalC cons
  return ⟨p,e.1,inner⟩

/-- **Masked Flock**, with the pads `pads` committed as `ic`, its transcript
    started at `dom`. -/
def maskedSide (mk : Masking) (words : Array (List F128) → Bool) (dom : ByteArray) (pads : Pads) (ic : Padded) :
    Side C (Level0Msgs × L0Rec) ZkProof where
  send := behind mk.lay mk.h
  root := some ic.root
  test := some words
  opens := maskedOpening mk ch sch st.merkle salts
  ends := closing ch st mk.lay dom pads ic

end Verity.Flock.Argument.Prover
