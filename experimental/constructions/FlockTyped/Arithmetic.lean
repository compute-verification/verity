module

public import constructions.Common.Program

/-! Scalar arithmetic in a finite circuit. The gate codes fix the operations.
The evaluator supplies the field. One port carries one field element. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Arithmetic
open Verity.Circuit
open Shape (axis prod batch)
open scoped Program

inductive Gate : Nat → Type where
  | zero : Gate 0
  | add : Gate 2
  | mul : Gate 2

instance : GateCodec Gate where
  id := 0x464c4b
  encode g := match g with
    | .zero => 0
    | .add => 1
    | .mul => 2
  decode
    | 0, 0 => some .zero
    | 2, 1 => some .add
    | 2, 2 => some .mul
    | _, _ => none
  decode_encode := by intro n g; cases g <;> rfl

abbrev Scalar := axis 1
abbrev Pair := Scalar.sum Scalar
abbrev Circuit := Program Gate

def add := Program.binary Gate.add
def mul := Program.binary Gate.mul

def zero (I : Shape) : Circuit I Scalar :=
  .let (.prim .zero) (.ofFn Fin.elim0) (.ret (.right _ (.id Scalar)))

variable {E : Type} [Zero E] [Add E] [Mul E] {I O A B S X Y : Shape}
def eval : ∀ {n}, Gate n → (Fin n → E) → E
  | _, .zero, _ => 0
  | _, .add, x => x 0 + x 1
  | _, .mul, x => x 0 * x 1

def run (p : Circuit I O) (x : I.Pos → E) := p.run eval (fun _ => false) x

theorem runAdd (x : Pair.Pos → E) (i : Fin 1) :
    run add x i = x (.inl 0) + x (.inr 0) := by
  simp [add, Program.binary, run, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, eval]

theorem runMul (x : Pair.Pos → E) (i : Fin 1) :
    run mul x i = x (.inl 0) * x (.inr 0) := by
  simp [mul, Program.binary, run, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, eval]

theorem runZero (x : I.Pos → E) (i : Fin 1) :
    run (zero I) x i = 0 := by
  simp [zero, run, Program.run_let, Program.run_ret, Program.feed, Program.run_prim, eval]


/-- Run a reduction in the order of a right fold. -/
def backwards (n : Nat) (s : S.Pos → E) (f : Nat → X.Pos → E) :
    (batch n S X).Pos → E :=
  Sum.elim s fun (i,j) => f (n - (i.val + 1)) j

theorem reduce (p : Circuit (S.sum X) (S.sum Y)) (f : Nat → X.Pos → E)
    (n : Nat) (s : S.Pos → E) (j : S.Pos) (term : Nat → E)
    (step : ∀ (v : S.Pos → E) i,
      run p (Sum.elim v (f i)) (.inl j) = term i + v j) :
    run (.scan n p) (backwards (S := S) (X := X) n s f) (.inl j) =
      (List.range n).foldr (fun i a => term i + a) (s j) := by
  induction n generalizing s with
  | zero => rfl
  | succ n ih =>
    let first := run p (Sum.elim s (f n))
    rw [List.range_succ, List.foldr_append, List.foldr_cons, List.foldr_nil, ← step s n]
    let u := backwards (S := S) (X := X) (n+1) s f
    let a := Sum.elim (fun k => u (.inl k)) (fun k => u (.inr (0,k)))
    let t : (batch n S X).Pos → E :=
      Sum.elim (fun k => run p a (.inl k)) (fun v => u (.inr (v.1.succ,v.2)))
    change run (.scan n p) t (.inl j) = _
    have ht : t = backwards (S := S) (X := X) n (fun k => first (.inl k)) f := by
      funext i
      cases i <;> simp [t, a, u, backwards, first, Nat.succ_sub_succ_eq_sub]
    rw [ht]
    exact ih (fun k => first (.inl k))

end Constructions.FlockTyped.Arithmetic
