module

public import constructions.Flock.Verifier.Variant
public import evidence.Constructions.Flows.Loops

/-! The verifier's lists of a length the message says, read by `Flow.loopUpTo`. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open Verity.Local

/-- The wires of a graph that reads a list. -/
inductive PartWire where
  | from_ | first | second | bit | count | list | got
  deriving DecidableEq

variable (v : Variant) (k : Kind) (usual : Nat) {a : Nat} (last : Step (Kind.type v) a) (reads : Vector PartWire a)
  (body : Nat → Flow (Kind.type v) PartWire Unit) (rest : Flow (Kind.type v) PartWire Unit)

/-- Repeat a body on wire `list` as often as wire `count` says. -/
def upToFlow : Flow (Kind.type v) PartWire Unit :=
  Flow.loopUpTo k .list .bit .count (fun i => .unary "one more" .index .bit fun n => pure (decide (i < n))) usual last reads
    body rest

theorem upToFlow_eval (step : Nat → Kind.type v k → V (Kind.type v k)) (n : Nat) (s : Kind.type v k)
    (x : PartWire → Val (Kind.type v)) (hc : x .count = ⟨.index,n⟩) (hs : x .list = ⟨k,s⟩)
    (each : ∀ i s b, Flow.eval (truth v) (body i) (bound (bound x .list ⟨k,s⟩) .bit b) = (fun s _ => ⟨k,s⟩) <$> step i s)
    (left : ∀ s, last.run (bound x .list ⟨k,s⟩ ∘ reads.get) = Sigma.mk k <$> surplus step usual n s) :
    Flow.eval (truth v) (upToFlow v k usual last reads body rest) x =
      steps step n s >>= fun s => Flow.eval (truth v) rest (bound x .list ⟨k,s⟩) :=
  Flow.eval_loopUpTo k _ _ _ _ (by decide) _ _ _ _ step _ _ n (fun b => ⟨.bit,b⟩) (fun _ => rfl) s x hs
    (fun i => by simp only [Step.unary,hc,Val.as_mk,pure_bind]; rfl) each left

end Verity.Flock.Argument.Verifier
