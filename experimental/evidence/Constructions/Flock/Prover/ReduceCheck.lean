import evidence.Constructions.Flock.Prover.Reduce

/-! The reduce stage against the verifier's, at the smallest size the stage
    admits: m = 13, two blocks of 128 columns of an identity circuit, so the
    trace holds a·b = c with a = b = c. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Prover.Check
open _root_.Flock
open _root_.Flock.Transcript
open Verity.Flock.Argument.Verifier (Reducing Slot)

/-- A channel that answers round n with fixed coins, none 0 or 1. -/
def coins : Channel Nat where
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

def honest : Table := ⟨bits,bits,bits⟩

/-- The trace with one bit of `c` flipped, off the pin. -/
def flipped : Table := { honest with z := bits.modify 300 (!·) }

def cap : ByteArray := ByteArray.mk #[7,7,7,7]
def dom : ByteArray := "flock/check/rep0".toUTF8

def lay : _root_.Flock.Zk.PadLayout := .new st.m kLog 0

/-- Pads, with `h_ab = h_a·h_b` as the masked product reads. -/
def pads : Array F128 :=
  let h := (Array.range lay.len).map fun i => (⟨0x51afd7ed558ccd * (i.toUInt64 + 1),0x4cf5ad432745937f + i.toUInt64⟩ : F128)
  h.set! lay.hab (h[lay.fa]! * h[lay.fb]!)

def root : ByteArray := ByteArray.mk #[9,9]

/-- Run the prover from a fresh transcript. -/
def proved (send : Sends) (pads : Option ByteArray) (tr : Table) : V (Reduced × Transcript) := do
  let r ← go (reduce coins send st pads cap tr) (Transcript.init #[] dom,0)
  pure (r.1.1,r.1.2)

def proofOf (r : Reduced) : _root_.Flock.Proof :=
  { (default : _root_.Flock.Proof) with cap := #[cap], zerocheck := r.zerocheck, lincheck := r.lincheck }

/-- The verifier's sumchecks on the prover's proof and recorded rounds; in
    the clear an equation refuses, behind the pads it is a constraint that
    must hold on them. -/
def clearAccepts (tr : Table) : Bool :=
  match proved clear none tr with
  | .error _ => false
  | .ok (r,t) =>
    match (Verity.Flock.Argument.Verifier.sumchecks Verity.Flock.Argument.Verifier.clear st none (proofOf r)).run
        (Transcript.init t.rounds dom) with
    | .ok (_,t') => t'.k == t.rounds.size
    | .error _ => false

def holds (h : Array F128) (l : _root_.Flock.Zk.Lin) : Bool := (l.c + dot l.a h).isZero

def maskedAccepts (tr : Table) : Bool :=
  match proved (behind lay pads) (some root) tr with
  | .error _ => false
  | .ok (r,t) =>
    match (Verity.Flock.Argument.Verifier.sumchecks (Verity.Flock.Argument.Verifier.behind lay) st (some root)
        (proofOf r)).run (Transcript.init t.rounds dom) with
    | .ok (red,t') => t'.k == t.rounds.size && red.constraints.size == 3 && red.constraints.all (holds pads ·.2)
    | .error _ => false

#guard clearAccepts honest
#guard !clearAccepts flipped
#guard maskedAccepts honest
#guard !maskedAccepts flipped

end Verity.Flock.Argument.Prover.Check
