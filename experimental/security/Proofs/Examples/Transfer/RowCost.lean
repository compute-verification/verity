module

public import security.Proofs.Examples.Transfer.RowCircuit

/-! Honest computation of the checked table and the ordinary
    matrix product, including application and removal of the masks. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (width wires xor_two)
open EdgeProducts (X)
variable {t m n b h : Nat}
variable (code : Code m b) (port : Layout t m n h)

def work := Complexity.joint (core code port) (corrections code port)

def answer := Complexity.joint (output code port) (fun w i => dot port w.1 i n)

theorem finish : work code port ⟶[BitOp.eval,fun _ => True,20*width (Cell t m)]
    answer code port := by
  let W := work code port
  have state := wires W (fun i : Cell t m => .inl (.inr i))
  have init := wires W (fun i : Cell t m => .inr (.inr i))
  have get (s d : Bool) := wires W (fun i : Cell t m => .inr (.inl (row code i s d)))
  have q := xor_two (xor_two (xor_two (xor_two (xor_two state init) (get false false))
    (get false true)) (get true false)) (get true true)
  have prod : W ⟶[BitOp.eval,fun _ => True,20*width (Cell t m)]
      (fun w i => dot port w.1 i n) := by
    obtain ⟨C,size,f,r,ok⟩ := q
    refine ⟨C,by omega,f,r,?_⟩
    intro w _
    rw [ok w trivial]
    funext i
    exact result code port w i
  have pair := Complexity.together BitOp.eval _ (wires W (fun p => .inl (.inl p))) prod
  rw [Nat.zero_add] at pair
  exact pair

theorem seed_width : width (Source t n b) = t * (2 * (2 * (b * (n + 1)))) := by
  change (pairs (List.finRange t) (pairs FullHash.bits (pairs FullHash.bits
    (pairs (List.finRange b)
      ((List.finRange n).map (Sum.inl (β := Unit)) ++ [Sum.inr ()]))))).length = _
  simp [show FullHash.bits.length = 2 by decide]

def cost (t m n b : Nat) :=
  8*(t*(2*(m*n))) + (4*(t*(2*m)) + 4*(t*(m*m))) +
    (n*(5*(t*(m*m))) + n*(5*(t*(2*(2*(m*b)))))) + 20*(t*(m*m))

/-- This includes recovery of all m² original dot products per matrix.
    The table is available on fixed wires. No commitment is counted. -/
theorem honest : X ⟶[BitOp.eval,fun _ => True,cost t m n b] answer code port := by
  have inputs : width (Line t m n) = t*(2*(m*n)) := by
    change (pairs (List.finRange t) (pairs FullHash.bits
      (pairs (List.finRange m) (List.finRange n)))).length = _
    simp [show FullHash.bits.length = 2 by decide]
  have tags : width (Index t m) = t*(2*m) := by
    change (pairs (List.finRange t) (pairs FullHash.bits (List.finRange m))).length = _
    simp [show FullHash.bits.length = 2 by decide]
  have cells : width (Cell t m) = t*(m*m) := by
    change (pairs (List.finRange t) (pairs (List.finRange m) (List.finRange m))).length = _
    simp
  have rows : width (Row t m b) = t*(2*(2*(m*b))) := by
    change (pairs (List.finRange t) (pairs FullHash.bits (pairs FullHash.bits
      (pairs (List.finRange m) (List.finRange b))))).length = _
    simp [show FullHash.bits.length = 2 by decide]
  unfold cost
  rw [← inputs,← tags,← cells,← rows]
  exact Complexity.compose_direct BitOp.eval _
    (Complexity.compose_direct BitOp.eval _ (prepare code port)
      (Complexity.together BitOp.eval _ (main code port) (correct code port)))
    (finish code port)

end Verity.Transfer.LongDot.Shared
