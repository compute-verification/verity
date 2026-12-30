module

public import security.Proofs.Examples.Transfer.RowMasks
public import security.Proofs.Examples.Transfer.LongCorrect

/-! Correct the masked product with four rectangular products.
    Write A' = A + L and B' = B + R. Then
      AB = A'B' + LB' + AR
    over the binary field. L and R each use two banks of b vectors.
    Compute every vector product once and reuse it across cells. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical
open FullHash (raw nand)
open EdgeProducts (Draw X Ports)
variable {t m n b h : Nat}

abbrev Row (t m b : Nat) := Fin t × Bool × Bool × Fin m × Fin b
abbrev Event (t n b h : Nat) := Draw (Source t n b) h

def row (code : Code m b) (i : Cell t m) (side part : Bool) : Row t m b :=
  (i.1,side,part,axis i (!side),code (axis i side) part)

def vector (w : Event t n b h) (p : Row t m b) (k : Fin n) :=
  w.2 (p.1,p.2.1,p.2.2.1,p.2.2.2.2,.inl k)

def parity : Nat → Bool
  | 0 => false
  | l+1 => !(parity l)

/-- One of the four terms starts with the parity correction for the
    negated products. This is a literal for each inner dimension. -/
def initial (n : Nat) (p : Row t m b) :=
  if p.2.1 || p.2.2.1 then false else parity n

variable (code : Code m b) (port : Layout t m n h)

def operand (w : Event t n b h) (p : Row t m b) (k : Fin n) : Bool :=
  if p.2.1 then raw w.1 (port (p.1,false,p.2.2.2.1,k))
  else tape code port w.1 w.2 (p.1,.inl (true,p.2.2.2.1,k))

def aux (w : Event t n b h) (p : Row t m b) : Nat → Bool
  | 0 => initial n p
  | l+1 => if ok : l < n then
      aux w p l ^^ nand (vector w p ⟨l,ok⟩) (operand code port w p ⟨l,ok⟩)
    else aux w p l

def join (w : Event t n b h) (i : Cell t m) (l : Nat) :=
  let term := fun s d => aux code port w (row code i s d) l
  state (tape code port w.1 w.2) i l ^^ startBit code w.2 i ^^
    term false false ^^ term false true ^^ term true false ^^ term true true

private theorem expand_term : ∀ a b u v y z : Bool,
    (nand (a ^^ (u ^^ v)) (b ^^ (y ^^ z)) ^^
      nand u (b ^^ (y ^^ z)) ^^ nand v (b ^^ (y ^^ z)) ^^
      nand y a ^^ nand z a) = ((a && b) ^^ true) := by decide

private theorem sum_step (a b x y p q r g l u v : Bool) :
    ((a ^^ g) ^^ b ^^ (x ^^ l) ^^ (y ^^ u) ^^ (p ^^ v) ^^ (q ^^ r)) =
    ((a ^^ b ^^ x ^^ y ^^ p ^^ q) ^^ (g ^^ l ^^ u ^^ v ^^ r)) := by
  simp only [Bool.xor_left_comm,Bool.xor_comm]

theorem update (w : Event t n b h) (i : Cell t m) (k : Fin n) :
    join code port w i (k.val+1) =
      (join code port w i k.val ^^ ((A port w.1 i k && B port w.1 i k) ^^ true)) := by
  unfold join
  simp only [next,aux,k.isLt,dite_true]
  rw [sum_step]
  apply congrArg (join code port w i k.val ^^ ·)
  exact expand_term (A port w.1 i k) (B port w.1 i k)
    (vector w (row code i false false) k) (vector w (row code i false true) k)
    (vector w (row code i true false) k) (vector w (row code i true true) k)

theorem result (w : Event t n b h) (i : Cell t m) :
    join code port w i n = dot port w.1 i n := by
  have eq (l : Nat) (ok : l ≤ n) :
      join code port w i l = (dot port w.1 i l ^^ parity n ^^ parity l) := by
    induction l with
    | zero =>
      simp [join,aux,initial,row,state,sum,tape,applyMask,bias,expand,dot,parity]
    | succ l ih =>
      rw [update code port w i ⟨l,ok⟩,ih (by omega)]
      simp only [dot,show l < n from ok,dite_true,parity]
      exact (show ∀ x a b z : Bool, (x ^^ a ^^ b ^^ (z ^^ true)) =
        (x ^^ z ^^ a ^^ (!b)) by decide) _ _ _ _
  simpa using eq n (Nat.le_refl n)

end Verity.Transfer.LongDot.Shared
