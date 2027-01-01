module

public import verity.circuits.Combinators
public import verity.runtime.Circuit
public import verity.circuits.Serialization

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

def mulAdd : Circuit (Scalar.sum Pair) Pair :=
  program (s,x,y) do
    let t ← mul (x,y)
    let v ← add (s,t)
    return (v,v)

def zero (I : Shape) : Circuit I Scalar :=
  .let (.prim .zero) (.ofFn Fin.elim0) (.ret (.right _ (.id Scalar)))

variable {E : Type} [Zero E] [Add E] [Mul E] {I O A B S X Y : Shape}
def eval : ∀ {n}, Gate n → (Fin n → E) → E
  | _, .zero, _ => 0
  | _, .add, x => x 0 + x 1
  | _, .mul, x => x 0 * x 1

def run (p : Circuit I O) (x : I.Pos → E) := p.run eval (fun _ => false) x

/-- Evaluate a circuit and read all its outputs together. Keeping the effect
abstract prevents the compiler from repeating the scan at each output. -/
@[noinline, nospecialize] def collect {M : Type → Type} [Monad M] {A : Type}
    (p : Circuit I O) (x : I.Pos → E) (read : (O.Pos → E) → A) : M A := do
  let out ← Program.runGates eval (fun _ => false) p x
  return read out

theorem collect_eq {A : Type} (p : Circuit I O) (x : I.Pos → E) (read : (O.Pos → E) → A) :
    collect (M := Id) p x read = read (run p x) := by
  rw [collect, run, Program.run_eq_evaluate]
  rfl

theorem runAdd (x : Pair.Pos → E) (i : Fin 1) :
    run add x i = x (.inl 0) + x (.inr 0) := by
  simp [add, Program.binary, run, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, eval]

theorem runMul (x : Pair.Pos → E) (i : Fin 1) :
    run mul x i = x (.inl 0) * x (.inr 0) := by
  simp [mul, Program.binary, run, Program.run_seq, Program.run_ret, Program.feed, Program.run_prim, eval]

theorem runZero (x : I.Pos → E) (i : Fin 1) :
    run (zero I) x i = 0 := by
  simp [zero, run, Program.run_let, Program.run_ret, Program.feed, Program.run_prim, eval]

/-- Apply one scalar calculation to each row, sharing the left input. -/
def mapScalar {S X : Shape} (p : Circuit (S.sum X) Scalar) (n : Nat) :
    Circuit (S.sum (prod (axis n) X)) (axis n) :=
  p.mapWith n ≫ .ret (.ofFn fun i => (i,0))

theorem mapScalar_eq {S X : Shape} (p : Circuit (S.sum X) Scalar) (n : Nat)
    (s : S.Pos → E) (x : Fin n → X.Pos → E) (i : Fin n) :
    run (mapScalar p n) (Sum.elim s fun (i,j) => x i j) i =
      run p (Sum.elim s (x i)) 0 := by
  unfold mapScalar run
  erw [Program.run_seq,Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply,Wiring.get_ofFn,Program.run_mapWith]
  rfl

end Constructions.FlockTyped.Arithmetic

namespace Constructions.FlockTyped.Linear
open Arithmetic
variable {E : Type}

def scalar (x : E) : Scalar.Pos → E := fun _ => x
def pair (x y : E) : Pair.Pos → E := Sum.elim (scalar x) (scalar y)

theorem assoc {W X Y Z : Type} (f : Y → Z) (g : X → Y) (h : W → X) :
    f ∘ (g ∘ h) = (f ∘ g) ∘ h := rfl

end Constructions.FlockTyped.Linear
