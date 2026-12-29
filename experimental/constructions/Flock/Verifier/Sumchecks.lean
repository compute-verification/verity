import constructions.Flock.Verifier.Held
import evidence.Constructions.Flows.Carry

/-! The zerocheck and the lincheck as one program over held numbers: the
    statement is bound, two sumchecks run, and three equations are tied. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Local

variable {A : Type} (h : Held A)

/-- What the sumchecks read of a statement and of the variant. -/
structure Reducing where
  m : Nat
  kLog : Nat
  digest : ByteArray
  fold : CircuitFold

/-- The zerocheck's coins: its first, the rounds', and the point it checks at. -/
structure ZerocheckPoint where
  z : F128
  rounds : Array F128
  coordinates : Array F128

/-- The lincheck's coins: its last, and the rounds' in reverse. -/
structure LincheckPoint where
  skip : F128
  rounds : Array F128

/-- What the two sumchecks leave: their coins, the claims' values as held,
    and the constraints not yet checked. -/
structure Reduced (A : Type) where
  zerocheck : ZerocheckPoint
  lincheck : LincheckPoint
  w : A
  c : A
  constraints : Array (String × A)

/-- The claim after a zerocheck round at its coordinate z: the prover sends
    (g(1), g(∞)) of the round's quadratic g, g(0) is derived from the claim,
    and the claim becomes g(r). -/
def nextZerocheckClaim (z : F128) (claim : A) (g : A × A) (r : F128) : A :=
  let g₀ := h.times (h.add claim (h.times g.1 z)) (1 + z).inv
  h.add (h.add (h.times g₀ (1 + r)) (h.times g.1 r)) (h.times g.2 (r * (1 + r)))

/-- The claim after a lincheck round: the prover sends (q(1), q(∞)) of the
    round's quadratic q, q(0) is the claim plus q(1), and the claim becomes q(r). -/
def nextLincheckClaim (claim : A) (q : A × A) (r : F128) : A :=
  let e₀ := h.add claim q.1
  let e₁ := h.add (h.add e₀ q.1) q.2
  h.add (h.add (h.times q.2 (r * r)) (h.times e₁ r)) e₀

/-- A round's message as held: each of its two numbers at its slot. -/
def heldMessage (slot : Nat → Slot) (g : F128 × F128) : A × A := (h.one g.1 (slot 0),h.one g.2 (slot 1))

variable [Inhabited A]

/-- One sumcheck: which messages it reads, and how a round moves the claim. -/
structure Sumcheck (A : Type) where
  message : _root_.Flock.Proof → Nat → F128 × F128
  next : Nat → Array F128 → A → F128 × F128 → F128 → A

/-- Send a round's message, then draw its coin. -/
def challenge (g : F128 × F128) : TM F128 := do
  absorbF g.1
  absorbF g.2
  sample

/-- One round on the claim, the coins so far and the transcript: the message
    as sent goes to the transcript, and the claim moves on it as held. -/
def Sumcheck.round (s : Sumcheck A) (coordinates : Array F128) (p : _root_.Flock.Proof) (i : Nat)
    (now : A × Array F128) : TM (A × Array F128) := do
  let r ← challenge (s.message p i)
  return (s.next i coordinates now.1 (s.message p i) r,now.2.push r)

def zerocheckRounds : Sumcheck A where
  message := fun p i => p.zerocheck.rounds[i]!
  next := fun i coordinates claim g => nextZerocheckClaim h coordinates[i]! claim (heldMessage h (.zerocheck i) g)

def lincheckRounds : Sumcheck A where
  message := fun p i => p.lincheck.rounds[i]!
  next := fun i _ claim q => nextLincheckClaim h claim (heldMessage h (.lincheck i) q)

/-- Bind the statement, and the pads' root when there is one. -/
def bindStatement (st : Reducing) (pads : Option ByteArray) (p : _root_.Flock.Proof) : TM Unit := do
  label "flock-r1cs-v0"
  absorbBytes st.digest
  absorbBytes (p.cap.foldl (· ++ ·) ByteArray.empty)
  label "flock-zerocheck-v0"
  match pads with
  | none => pure ()
  | some root => do
    label _root_.Flock.Zk.LABEL_PADS
    absorbBytes root

def outerPoint (st : Reducing) : TM (Array F128) := do
  let _ ← sampleVec 6
  let outer ← sampleVec (st.m - 13)
  return pinned ++ outer

def firstCoin (p : _root_.Flock.Proof) : TM F128 := do
  absorbSlice p.zerocheck.round1ab
  absorbSlice p.zerocheck.round1c
  sample

/-- The third polynomial at z, from its 64 values. -/
def valueC (p : _root_.Flock.Proof) (z : F128) : A :=
  h.combine (lagrange nodesL den6Inv z) (h.row p.zerocheck.round1c .c)

def finalC (p : _root_.Flock.Proof) : A := h.one p.zerocheck.finalC .finalC

def zerocheckClaim (p : _root_.Flock.Proof) (z : F128) : A :=
  let ab := h.row p.zerocheck.round1ab .ab
  let c := h.row p.zerocheck.round1c .c
  h.add (h.combine (combWeights z) ((Array.range 64).map fun i => h.add ab[i]! c[i]!)) (valueC h p z)

def lincheckCoins (p : _root_.Flock.Proof) : TM (F128 × F128) := do
  absorbF p.zerocheck.finalA
  absorbF p.zerocheck.finalB
  label "flock-lincheck-v0"
  let alpha ← sample
  let beta ← sample
  return (alpha,beta)

def lincheckClaim (p : _root_.Flock.Proof) (coins : F128 × F128) : A :=
  h.shift (h.add (h.times (h.one p.zerocheck.finalA .finalA) coins.1) (h.one p.zerocheck.finalB .finalB)) coins.2

def foldedCircuit (st : Reducing) (z : F128) (point : Array F128) (coins : F128 × F128) (ts : Array F128) :
    V (Array F128) := do
  let comb ← st.fold.folded coins.1 coins.2 (skipWeights z) (point.extract 0 (st.kLog - 6)) ts
  if comb.size == 64 then pure comb else throw "lincheck: the circuit fold has the wrong width"

def partials (p : _root_.Flock.Proof) : Array A := h.row p.lincheck.zPartial .zPartial

def lastCoin (p : _root_.Flock.Proof) : TM F128 := do
  absorbSlice p.lincheck.zPartial
  sample

def reduced (p : _root_.Flock.Proof) (zc : ZerocheckPoint) (lc : LincheckPoint) (constraints : Array (String × A)) :
    Reduced A :=
  { zerocheck := zc, lincheck := lc, w := h.combine (skipWeights lc.skip) (partials h p), c := finalC h p, constraints }

/-- The two sumchecks. -/
def sumchecks (st : Reducing) (pads : Option ByteArray) (p : _root_.Flock.Proof) : TM (Reduced A) := do
  bindStatement st pads p
  let coordinates ← outerPoint st
  let z ← firstCoin p
  let first ← h.tie .cEval (valueC h p z) (finalC h p)
  let (claim,point) ← steps ((zerocheckRounds h).round coordinates p) (st.m - 6) (zerocheckClaim h p z,#[])
  let second ← h.tie .zerocheckFinal claim (h.product p.zerocheck.finalA p.zerocheck.finalB)
  let coins ← lincheckCoins p
  let (claim,ts) ← steps ((lincheckRounds h).round coordinates p) (st.kLog - 6) (lincheckClaim h p coins,#[])
  let comb ← foldedCircuit st z point coins ts
  let third ← h.tie .lincheckFinal claim (h.combine comb (partials h p))
  let skip ← lastCoin p
  return reduced h p ⟨z,point,coordinates⟩ ⟨skip,ts.reverse⟩ (first ++ second ++ third)

section Refusals
theorem element_beq_comm (a b : F128) : (a == b) = (b == a) := by
  change (a.lo == b.lo && a.hi == b.hi) = (b.lo == a.lo && b.hi == a.hi)
  rw [BEq.comm (a := a.lo),BEq.comm (a := a.hi)]

theorem lift_refuse {α : Type} (b : Bool) (x : α) (why : String) :
    (liftM (if b = true then pure x else throw why : V α) : TM α) = check b why >>= fun _ => pure x := by
  cases b <;> rfl

theorem lift_fold {α : Type} (x : V α) (b : α → Bool) (why : String) :
    (liftM (x >>= fun a => if b a = true then pure a else throw why : V α) : TM α) =
      (match x with | .ok a => pure a | .error e => throw e) >>= fun a => check (b a) why >>= fun _ => pure a := by
  cases x with
  | error e => rfl
  | ok a => cases h : b a <;> simp [ok_bind,h] <;> rfl

/-- Absorbing never refuses, so a test may come before it. -/
theorem absorb_check {α : Type} (xs : Array F128) (b : Bool) (why : String) (f : Unit → TM α) :
    (absorbSlice xs >>= fun _ => check b why >>= f) = check b why >>= fun _ => absorbSlice xs >>= fun _ => f () := by
  cases b <;> rfl
end Refusals

end Verity.Flock.Argument.Verifier
