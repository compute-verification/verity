module

public import constructions.Flock.Prover.InnerGraph
public import constructions.Flock.Prover.OpenMaskedCheck
meta import constructions.Flock.Prover.InnerGraph
meta import constructions.Flock.Prover.OpenMaskedCheck

/-! The inner proof run at the tiny schedule's layout: pads that satisfy one
    constraint and the triple's, the prover's graph answering live coins,
    and the verifier's inner check replaying the rounds it recorded. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.InnerCheck
open _root_.Flock
open _root_.Flock.Transcript
open _root_.Flock.Zk (InnerProof Lin K_PAD)
open Verity.Local
open OpenCheck (coins domain saltOf value)

def lay : Zk.PadLayout := OpenMaskedCheck.mk.lay

/-- The two products the triple checks are in their slots. -/
def pads : PadsZk where
  h :=
    let h := (Array.range lay.len).map (value 9 4)
    (h.set! lay.hab (h[lay.fa]! * h[lay.fb]!)).set! lay.tw (h[lay.tx]! * h[lay.ty]!)
  mu := (Array.range lay.len).map (value 5 8)
  padH := (Array.range K_PAD).map (value 3 1)
  padMu := (Array.range K_PAD).map (value 7 2)
  tauSalt := saltOf 5 6

def padded : InnerCommit := padsCommitted pads (saltOf 3)

/-- A form in the first two pads that is zero on them, moved by `off`. -/
def cons (off : F128) : Array (String × Lin) :=
  let a := ((Array.replicate lay.len (0 : F128)).set! 0 1).set! 1 ⟨3,0⟩
  #[("pads",⟨dot a pads.h + off,a⟩)]

def finalC : F128 := value 2 3 4

def proved (off : F128) : V (InnerProof × Transcript) := do
  let out ← Flow.eval (truth (C := Nat)) (innerFlow coins lay) fun
    | .talk => ⟨.talk,(Transcript.init #[] domain,0)⟩
    | .pads => ⟨.pads,pads⟩
    | .padded => ⟨.padded,padded⟩
    | .finalC => ⟨.element,finalC⟩
    | .constraints => ⟨.constraints,cons off⟩
    | _ => ⟨.elements,#[]⟩
  let p ← (out .proof).as Kind.innerProof
  let s ← (out .talk).as Kind.talk
  return (p,s.1)

/-- The verifier's check, replaying the rounds the prover's sends recorded. -/
def accepts (p : InnerProof) (t : Transcript) : Bool :=
  ((Zk.verifyInner lay p finalC (cons 0)).run (Transcript.init t.rounds domain)).toOption.isSome

/-- The verifier accepts, and refuses a changed column; the prover refuses
    pads that fail a constraint. One guard, so the pads are encoded once. -/
def holds : Bool :=
  match proved 0,proved 1 with
  | .ok (p,t),.error _ => accepts p t && !accepts { p with opened := p.opened.modify 0 fun c => (c.1 + 1,c.2) } t
  | _,_ => false

#guard holds

end Verity.Flock.Argument.Prover.InnerCheck
