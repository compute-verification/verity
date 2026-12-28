import evidence.Constructions.Flock.Prover.Stages

/-! The honest prover's reduce stage, the zerocheck then the lincheck, as one
    program for plain and masked Flock: the prover computes every message on
    the trace and sends it as `send` says. Its rounds are one body at two
    arguments, as the verifier's are (`Sumcheck`). -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local
open Verity.Flock.Argument.Verifier (Slot Reducing)

variable {C : Type} (ch : Channel C) (send : Sends)

/-- One sumcheck from the prover's side: the message it computes on its
    tables `T` at the coordinates, where each half is sent, and the fold. -/
structure Sumcheck (T : Type) where
  message : Nat → Array F128 → T → F128 × F128
  slot : Nat → Nat → Slot
  fold : F128 → T → T

/-- What a sumcheck's rounds pass on: the tables, the coins, the messages sent. -/
abbrev Rounds (T : Type) := T × Array F128 × Array (F128 × F128)

/-- Send a round's message, then draw its coin. -/
def challenge (g : F128 × F128) : PM C F128 := do
  liftTM (absorbF g.1)
  liftTM (absorbF g.2)
  sample ch

/-- One round: compute the message, send it, draw the coin, fold. -/
def Sumcheck.round {T : Type} (s : Sumcheck T) (coordinates : Array F128) (i : Nat) (now : Rounds T) :
    PM C (Rounds T) := do
  let g := s.message i coordinates now.1
  let g' := (send.one (s.slot i 0) g.1,send.one (s.slot i 1) g.2)
  let r ← challenge ch g'
  return (s.fold r now.1,now.2.1.push r,now.2.2.push g')

/-- The zerocheck's rounds on the tables `a`, `b`, the low variable first. -/
def zerocheckRounds (m : Nat) : Sumcheck (Array F128 × Array F128) where
  message := fun i r t =>
    let a := t.1
    let b := t.2
    let h := a.size / 2
    let eqT := eqTable (r.extract (i + 1) (m - 6))
    (sumF h fun k => eqT[k]! * (a[2 * k + 1]! * b[2 * k + 1]!),
      sumF h fun k => eqT[k]! * ((a[2 * k]! + a[2 * k + 1]!) * (b[2 * k]! + b[2 * k + 1]!)))
  slot := .zerocheck
  fold := fun r t => (foldLow r t.1,foldLow r t.2)

/-- The lincheck's rounds on the circuit's fold and the trace's columns, the top bit first. -/
def lincheckRounds : Sumcheck (Array F128 × Array F128) where
  message := fun _ _ t =>
    let comb := t.1
    let zr := t.2
    let h := comb.size / 2
    (sumF h fun i => comb[i + h]! * zr[i + h]!,
      sumF h fun i => (comb[i]! + comb[i + h]!) * (zr[i]! + zr[i + h]!))
  slot := .lincheck
  fold := fun r t => (halve r t.1,halve r t.2)

/-- Bind the statement, and the pads' root when there is one. -/
def bindStatement (st : Reducing) (pads : Option ByteArray) (cap : ByteArray) : PM C Unit := do
  liftTM (label "flock-r1cs-v0")
  liftTM (absorbBytes st.digest)
  liftTM (absorbBytes cap)
  liftTM (label "flock-zerocheck-v0")
  match pads with
  | none => pure ()
  | some root => do
    liftTM (label _root_.Flock.Zk.LABEL_PADS)
    liftTM (absorbBytes root)

def outerPoint (st : Reducing) : PM C (Array F128) := do
  let _ ← sampleVec ch 6
  let outer ← sampleVec ch (st.m - 13)
  return pinned ++ outer

/-- The first round's 64 values of `Â·B̂` and of `Ĉ` on the coset. -/
def firstRows (st : Reducing) (tr : Table) (r : Array F128) : Array F128 × Array F128 :=
  let nx := 2 ^ (st.m - 6)
  let eqR := eqTable r
  ((Array.range 64).map fun i =>
    let w := skipWeights (phi8 (64 + i))
    sumF nx fun x => eqR[x]! * (skipHat tr.az w x * skipHat tr.bz w x),
   (Array.range 64).map fun i =>
    let w := skipWeights (phi8 (64 + i))
    sumF nx fun x => eqR[x]! * skipHat tr.z w x)

def firstCoin (rows : Array F128 × Array F128) : PM C F128 := do
  liftTM (absorbSlice rows.1)
  liftTM (absorbSlice rows.2)
  sample ch

/-- The tables at z, from which the residual sumcheck starts. -/
def zerocheckTables (st : Reducing) (tr : Table) (z : F128) : Array F128 × Array F128 :=
  let nx := 2 ^ (st.m - 6)
  let wz := skipWeights z
  ((Array.range nx).map (skipHat tr.az wz),(Array.range nx).map (skipHat tr.bz wz))

def finals (fs : F128 × F128) : PM C Unit := do
  liftTM (absorbF fs.1)
  liftTM (absorbF fs.2)

/-- The zerocheck: its proof part, as sent, and its point and true values. -/
def zerocheck (st : Reducing) (pads : Option ByteArray) (cap : ByteArray) (tr : Table) :
    PM C (ZerocheckProof × ZcOut) := do
  bindStatement st pads cap
  let r ← outerPoint ch st
  let rows := firstRows st tr r
  let rows' := (send.row .ab rows.1,send.row .c rows.2)
  let z ← firstCoin ch rows'
  let pc := dot (lagrange nodesL den6Inv z) rows.2
  let (tabs,rho,rounds) ← steps ((zerocheckRounds st.m).round ch send r) (st.m - 6) (zerocheckTables st tr z,#[],#[])
  let fa := tabs.1[0]!
  let fb := tabs.2[0]!
  let fs' := (send.one .finalA fa,send.one .finalB fb)
  finals fs'
  return (⟨rows'.1,rows'.2,rounds,fs'.1,fs'.2,send.one .finalC pc⟩,{ z, rho, rRest := r, vA := fa, vB := fb, vC := pc })

def lincheckCoins : PM C (F128 × F128) := do
  liftTM (label "flock-lincheck-v0")
  let alpha ← sample ch
  let beta ← sample ch
  return (alpha,beta)

/-- The circuit's fold at the zerocheck's point, and the trace's columns. -/
def lincheckTables (st : Reducing) (tr : Table) (zc : ZcOut) (coins : F128 × F128) :
    V (Array F128 × Array F128) := do
  let kLog := st.fold.kLog
  let rhoIn := zc.rho.extract 0 (kLog - 6)
  let eOut := eqTable (zc.rho.extract (kLog - 6) (st.m - 6))
  let full ← st.fold.fold coins.1 (skipWeights zc.z) rhoIn
  let nb := 2 ^ kLog
  return (full.modify st.fold.pin (· + coins.2),
    (Array.range nb).map fun col => sumF eOut.size fun o => if tr.z[col + nb * o]! then eOut[o]! else 0)

def lastCoin (zp : Array F128) : PM C F128 := do
  liftTM (absorbSlice zp)
  sample ch

/-- The lincheck: its proof part, as sent, and its point and value. -/
def lincheck (st : Reducing) (tr : Table) (zc : ZcOut) : PM C (LincheckProof × LcOut) := do
  let coins ← lincheckCoins ch
  let tabs ← liftM (lincheckTables st tr zc coins)
  let (tabs,ts,rounds) ← steps (lincheckRounds.round ch send #[]) (st.fold.kLog - 6) (tabs,#[],#[])
  let zp' := send.row .zPartial tabs.2
  let rPrime ← lastCoin ch zp'
  return (⟨rounds,zp'⟩,{ w := dot (skipWeights rPrime) tabs.2, rPrime, rIn := ts.reverse })

/-- What the reduce stage leaves: the proof's two parts as sent, and the
    true values the ring switch's claims are made of. -/
structure Reduced where
  zerocheck : ZerocheckProof
  lincheck : LincheckProof
  zc : ZcOut
  lc : LcOut

/-- **The reduce stage**: the zerocheck, then the lincheck. -/
def reduce (st : Reducing) (pads : Option ByteArray) (cap : ByteArray) (tr : Table) : PM C Reduced := do
  let (zp,zc) ← zerocheck ch send st pads cap tr
  let (lp,lc) ← lincheck ch send st tr zc
  return ⟨zp,lp,zc,lc⟩

end Verity.Flock.Argument.Prover
