module

public import constructions.Flock.Prover.ReduceGraph
public import constructions.Flock.Verifier.SumcheckGraph
public import constructions.Flock.Verifier.MaskedEqual
meta import constructions.Flock.Prover.ReduceGraph
meta import constructions.Flock.Verifier.SumcheckGraph
meta import constructions.Flock.Verifier.MaskedEqual

/-! The reduce phase's graph against the verifier's, at the smallest size the
    phase admits: m = 13, in blocks of 128 columns of an identity circuit, so
    the trace holds a·b = c with a = b = c. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.Check
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Flock.Argument.Verifier (Reducing Slot)

/-- A channel that answers round n with fixed coins, none 0 or 1. -/
def coins : Channel Nat where
  link := fun _ _ n => pure (fun j => ⟨0x2545f4914f6cdd1d * (n.toUInt64 + 1),j.toUInt64⟩,n + 1)
  round := fun _ n => pure (fun j => ⟨0x9e3779b97f4a7c15 * (n.toUInt64 + 3) + 0x632be59bd9b4e019 * j.toUInt64,
    0x2545f4914f6cdd1d * (n.toUInt64 + 7) + j.toUInt64⟩,n + 1)

def kLog : Nat := 7
def pin : Nat := 5

/-- `A = B = I` on each block: `α·Aᵀe + Bᵀe = (α + 1)·e`. -/
def identity : CircuitFold :=
  let fold := fun (alpha : F128) (lw rhoIn : Array F128) =>
    let e := eqTable rhoIn
    (pure ((Array.range (2 ^ kLog)).map fun c => (alpha + (1 : F128)) * (lw[c % 64]! * e[c / 64]!)) : V (Array F128))
  { kLog, pin, fold,
    folded := fun alpha beta lw rhoIn ts => do
      let full ← fold alpha lw rhoIn
      pure (ts.foldl (fun c t => halve t c) (full.modify pin (· + beta))) }

def st : Reducing := { m := 13, kLog, digest := ByteArray.mk #[1,2,3], fold := identity }

def bits : Array Bool :=
  (Array.range (2 ^ 13)).map fun a => a % (2 ^ kLog) == pin || (a * 2654435761) % 7 < 3

def honest : Trace := ⟨bits,bits,bits⟩

/-- The trace with one bit of `c` flipped, off the pin. -/
def flipped : Trace := { honest with z := bits.modify 300 (!·) }

def cap : ByteArray := ByteArray.mk #[7,7,7,7]
def dom : ByteArray := "flock/check/rep0".toUTF8

def lay : _root_.Flock.Zk.PadLayout := .new st.m kLog 0

/-- Pads of a layout, with `h_ab = h_a·h_b` as the masked product reads. -/
def padsOf (lay : _root_.Flock.Zk.PadLayout) : Array F128 :=
  let h := (Array.range lay.len).map fun i => (⟨0x51afd7ed558ccd * (i.toUInt64 + 1),0x4cf5ad432745937f + i.toUInt64⟩ : F128)
  h.set! lay.hab (h[lay.fa]! * h[lay.fb]!)

def pads : Array F128 := padsOf lay

def root : ByteArray := ByteArray.mk #[9,9]

/-- **The prover's graph** from a fresh transcript: what it sent, and what it holds after. -/
def reduceP (st : Reducing) (send : Sends) (pads : Option ByteArray) (tr : Trace) : V (Reduced × Talk Nat) := do
  let out ← Verity.Local.Flow.eval (fun _ => none) (reduceFlow coins send st pads.isSome) fun
    | .table => ⟨.table,tr⟩
    | .cap => ⟨.bytes,cap⟩
    | .root => ⟨.bytes,pads.getD ByteArray.empty⟩
    | .talk => ⟨.talk,(Transcript.init #[] dom,0)⟩
    | _ => ⟨.element,0⟩
  pure (← (out .reduced).as Kind.reduced,← (out .talk).as Kind.talk)

def proofOf (r : Reduced) : _root_.Flock.Proof :=
  { (default : _root_.Flock.Proof) with cap := #[cap], zerocheck := r.zerocheck, lincheck := r.lincheck }

def maskedOf (proof : _root_.Flock.Proof) : _root_.Flock.Zk.ZkProof :=
  { proof, level0 := default, inner := { (default : _root_.Flock.Zk.InnerProof) with root } }

open Verity.Flock.Argument.Verifier in
/-- **The verifier's graph** on a proof and the recorded rounds: the reduced
    claims, and its transcript after them. -/
def sumchecksV (st : Reducing) (v : Variant) (h : Held v.Value) (p : v.Proof) (t : Transcript) :
    V (Verity.Flock.Argument.Verifier.Reduced v.Value × Transcript) := do
  let out ← Verity.Local.Flow.eval (truth v) (sumcheckFlow v h st) fun
    | .proof => ⟨.proof,p⟩
    | .transcript => ⟨.transcript,Transcript.init t.rounds dom⟩
    | _ => ⟨.element,0⟩
  pure (← (out .reduced).as Verity.Flock.Argument.Verifier.Kind.reduced,
    ← (out .transcript).as Verity.Flock.Argument.Verifier.Kind.transcript)

/-- What a verifier leaves, once it has read every recorded round. -/
def allRead {α : Type} (t : Transcript) (r : α × Transcript) : V α :=
  if r.2.k == t.rounds.size then pure r.1 else throw "rounds left unread"

/-- In the clear an equation refuses. -/
def clearAccepts (tr : Trace) : V Unit := do
  let (r,t,_) ← reduceP st clear none tr
  discard ((sumchecksV st Verity.Flock.Argument.Verifier.plain Verity.Flock.Argument.Verifier.clear (proofOf r) t) >>= allRead t)

def holds (h : Array F128) (l : _root_.Flock.Zk.Lin) : Bool := (l.c + dot l.a h).isZero

/-- Behind the pads an equation is a constraint, which must hold on them. -/
def maskedAccepts (tr : Trace) : V Unit := do
  let (r,t,_) ← reduceP st (behind lay pads) (some root) tr
  let red ← sumchecksV st Verity.Flock.Argument.Verifier.masked (Verity.Flock.Argument.Verifier.behind lay) (maskedOf (proofOf r)) t
    >>= allRead t
  unless red.constraints.size == 3 && red.constraints.all (holds pads ·.2) do throw "a constraint fails on the pads"

#guard (clearAccepts honest).toBool
#guard !(clearAccepts flipped).toBool
#guard (maskedAccepts honest).toBool
#guard !(maskedAccepts flipped).toBool

end Verity.Flock.Argument.Prover.Check
