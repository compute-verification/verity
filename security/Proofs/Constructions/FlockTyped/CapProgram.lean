module

public import Proofs.Constructions.FlockTyped.WireCaps

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity.Circuit Constructions.FlockTyped.Frame
open scoped Program

variable {n : Nat}

abbrev CapReader (n : Nat) :=
  Program BoolGate (buffer n) ((Shape.axis 1).sum (fieldsOutput n (buffer n)))

def readCap (n : Nat) : CapReader n :=
  let valid : Program BoolGate (cursor n) (Shape.axis 1) :=
    .branch (.inl 0) (Frame.verdict _ false)
      (.ret (.ofFn fun _ => .inr (source flag 0)) ≫ .prim .not)
  (withFields 512 (n := n) (O := buffer n) (.ret (.id _))) ≫
    .let valid (.right _ (.id _)) (.ret (.append (.right _ (.id _)) (.left _ (.id _))))

def capResult (p : CapReader n) (x : (buffer n).Pos → Bool) : Option (Block n) :=
  let out := p.run @BoolGate.eval id x
  if out (.inl 0) then some (out ∘ Sum.inr) else none

theorem readCap_eq (x : (buffer n).Pos → Bool) :
    capResult (n := n) (readCap n) x = finalBlock n 512 x := by
  unfold capResult readCap
  dsimp only
  rw [Program.run_seq, Program.run_let, Program.run_ret, Program.inputs_pair,
    Program.inputs_left, Program.inputs_right]
  simp only [Program.inputs_id, Program.inputs_right, Function.comp_def, Sum.elim_inl,
    Sum.elim_inr, Program.run_branch, id_eq, finalBlock, fields, remaining]
  split <;> simp_all [exhausted, verdict_eq, Program.run_seq, Program.run_ret, Program.feed,
    Program.run_prim, BoolGate.eval]

def skipToCap (p : Program BoolGate (buffer n) (cursor n)) (r : CapReader n) : CapReader n :=
  p ≫ .branch (.inl 0)
    (.let (Frame.verdict _ false) (.id _)
      (.ret (.append (.right _ (.id _)) (.ofFn fun _ => .inl (.inl 0)))))
    (.ret (.right _ (.id _)) ≫ r)

theorem skipToCap_eq (p : Program BoolGate (buffer n) (cursor n)) (r : CapReader n)
    (x : (buffer n).Pos → Bool) :
    capResult (n := n) (skipToCap (n := n) p r) x =
      afterPrefix p (capResult (n := n) r) x := by
  unfold capResult skipToCap afterPrefix remaining
  rw [Program.run_seq, Program.run_branch]
  simp only [id_eq]
  split
  · simp only [Program.run_let, Program.run_ret, Program.inputs_pair, Program.inputs_right,
      Program.inputs_id, Sum.elim_inl, Sum.elim_inr, verdict_eq, Bool.false_eq_true, ↓reduceIte, Option.bind_none]
  · simp only [Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id,
      Option.bind_some, Function.comp_def]

def readFoldCap (n : Nat) (maskedFirst : Bool) : CapReader n :=
  skipToCap (block n 512) <| if maskedFirst then
    skipToCap (Frame.fixed n 256) <| skipToCap (block n 256) <|
      skipToCap (Frame.fixed n 512) (readCap n)
  else readCap n

theorem readFoldCap_eq (maskedFirst : Bool) (x : (buffer n).Pos → Bool) :
    capResult (n := n) (readFoldCap n maskedFirst) x =
      (if maskedFirst then firstMaskedCap n else foldCap n) x := by
  have endEq : capResult (n := n) (readCap n) = finalBlock n 512 := funext readCap_eq
  have step (p : Program BoolGate (buffer n) (cursor n)) (r : CapReader n) :
      capResult (n := n) (skipToCap (n := n) p r) = afterPrefix p (capResult (n := n) r) :=
    funext (skipToCap_eq p r)
  cases maskedFirst <;> simp only [readFoldCap, Bool.false_eq_true, ↓reduceIte, step, endEq] <;> rfl

end Constructions.FlockTyped.Deployed
