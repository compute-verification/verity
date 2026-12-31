module

public import constructions.Common.MatrixProgram
public import constructions.PearlPlus.Matmul

/-! Arithmetic gates for the modular example. Every multiplication and addition
    in a dot product is explicit. These gates carry words, with no NAND price. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.PearlPlus.Modular
open Verity.Circuit Shape
open scoped Verity.Circuit.Program
open Common (Matrix)

inductive Op : Nat → Type where
  | zero : Op 0
  | add : Op 2
  | sub : Op 2
  | mul : Op 2

instance : GateCodec Op where
  id := 16
  encode := fun {n} g => match n,g with
    | _, .zero => 0
    | _, .add => 1
    | _, .sub => 2
    | _, .mul => 3
  decode
    | 0, 0 => some .zero
    | 2, 1 => some .add
    | 2, 2 => some .sub
    | 2, 3 => some .mul
    | _, _ => none
  decode_encode := by intro n g; cases g <;> rfl

def eval : ∀ {n}, Op n → (Fin n → UInt16) → UInt16
  | _, .zero, _ => 0
  | _, .add, x => x 0 + x 1
  | _, .sub, x => x 0 - x 1
  | _, .mul, x => x 0 * x 1

abbrev pair := sum scalar scalar

theorem binary_eq (g : Op 2) (x y : UInt16) :
    (Program.binary g).run eval (fun _ => false) (Sum.elim (fun _ => x) (fun _ => y)) =
      fun _ => eval g (fun i => if i == 0 then x else y) := by
  unfold Program.binary
  rw [Program.run_seq, Program.run_prim, Program.run_ret]
  cases g <;> simp [eval, Program.feed]

def accumulate : Program Op (sum scalar pair) (sum scalar scalar) :=
  program (acc, x, y) do
    let prod ← Program.binary Op.mul (x, y)
    let next ← Program.binary Op.add (acc, prod)
    return (next, next)

variable {m k n : Nat}

def factors (x y : Fin k → UInt16) : Fin k × pair.Pos → UInt16 :=
  fun (i,a) => Sum.elim (fun _ => x i) (fun _ => y i) a

private theorem step_eq (a x y : UInt16) :
    accumulate.run eval (fun _ => false)
        (Sum.elim (fun _ => a) (Sum.elim (fun _ => x) (fun _ => y))) =
      Sum.elim (fun _ => a + x*y) (fun _ => a + x*y) := by
  unfold accumulate
  refine Program.run_call (binary_eq .mul x y) ?_
  refine Program.run_call (binary_eq .add a (x*y)) ?_
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_right, Program.inputs_id, Sum.elim_inr]
  rfl

private theorem sum_eq (x y : Fin k → UInt16) (a : UInt16) (z : Fin 1) :
    (Program.scan k accumulate).run eval (fun _ => false)
      (Sum.elim (fun _ => a) (factors x y)) (.inl z) = a + dot x y := by
  erw [Program.run_scan]
  induction k generalizing a with
  | zero => simp [dot, Verity.Dataflow.iterateM]; rfl
  | succ k ih =>
    change Verity.Dataflow.iterateM (m := Id) (n := k)
      (fun _ => accumulate.run eval (fun _ => false))
      (Sum.elim (fun s => accumulate.run eval (fun _ => false)
        (Sum.elim (fun _ => a) (Sum.elim (fun _ => x 0) (fun _ => y 0))) (.inl s))
        (factors (x ∘ Fin.succ) (y ∘ Fin.succ))) (.inl z) = _
    rw [step_eq]
    erw [ih (x ∘ Fin.succ) (y ∘ Fin.succ) (a + x 0 * y 0)]
    simp [dot, List.finRange_succ, Function.comp_def, UInt16.add_assoc]

/-- The scan starts at zero, including for a zero-length reduction. -/
def inner (k : Nat) : Program Op (sum (vector k) (vector k)) scalar :=
  .let (.prim .zero) (.ofFn fun i => Fin.elim0 i) <|
    .let (.scan k accumulate)
      (.append (.right _ (.id scalar))
        (.left scalar (Wiring.ofFn (O := prod (axis k) pair) fun (i,b) =>
          Sum.map (fun j => (i,j)) (fun j => (i,j)) b)))
      (.ret (.right _ (.left _ (.id scalar))))

theorem inner_eq (x y : Fin k → UInt16) :
    (inner k).run eval (fun _ => false) (Sum.elim (row x) (row y)) = fun _ => dot x y := by
  have inp : Program.feed (Wiring.ofFn (I := sum (vector k) (vector k)) (O := prod (axis k) pair) fun (i,b) =>
        Sum.map (fun j => (i,j)) (fun j => (i,j)) b) (Sum.elim (row x) (row y)) = factors x y := by
    unfold Program.feed
    funext ⟨i,b⟩
    erw [Function.comp_apply, Wiring.get_ofFn]
    cases b <;> rfl
  unfold inner
  erw [Program.run_let, Program.run_prim, Program.run_let]
  erw [Program.inputs_pair, Program.inputs_right, Program.inputs_id, Program.inputs_left]
  simp only [Sum.elim_inr, Sum.elim_inl]
  erw [inp, Program.run_ret, Program.inputs_right]
  funext z
  unfold Program.feed
  erw [Function.comp_apply, Wiring.get_left, Wiring.get_id]
  exact (sum_eq x y 0 z).trans (UInt16.zero_add _)

/-- The caller supplies masks for the full product or its selected tile. -/
def masked {G : Nat → Type} [GateCodec G] (add sub : Program G pair scalar)
    (reduce : Program G (sum (vector k) (vector k)) scalar) :
    Program G (sum (matrix m k) (sum (matrix k n) (sum (matrix m k) (matrix k n))))
      (sum (matrix m n) (matrix m n)) :=
  program (L, R, A, B) do
    let A' ← Program.zipMatrix add (A, L)
    let B' ← Program.zipMatrix add (B, R)
    let T ← Program.matmul reduce (A', B')
    let AR ← Program.matmul reduce (A, R)
    let LB ← Program.matmul reduce (L, B')
    let correction ← Program.zipMatrix add (AR, LB)
    let Y ← Program.zipMatrix sub (T, correction)
    return (Y, T)

theorem masked_eq {G : Nat → Type} [GateCodec G]
    {runGate : ∀ {i}, G i → (Fin i → UInt16) → UInt16} {test : UInt16 → Bool}
    {add sub : Program G pair scalar} {reduce : Program G (sum (vector k) (vector k)) scalar}
    (ha : ∀ x y, add.run @runGate test (Sum.elim (fun _ => x) (fun _ => y)) = fun _ => x + y)
    (hs : ∀ x y, sub.run @runGate test (Sum.elim (fun _ => x) (fun _ => y)) = fun _ => x - y)
    (hd : ∀ x y, reduce.run @runGate test (Sum.elim (row x) (row y)) = fun _ => dot x y)
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (masked add sub reduce).run @runGate test
        (Sum.elim (entries L) (Sum.elim (entries R) (Sum.elim (entries A) (entries B)))) =
      Sum.elim (entries (values L R A B).1) (entries (values L R A B).2) := by
  let addM := fun {r s} => Program.zipMatrix_correct (m := r) (n := s) (· + ·) ha
  let mulM := Program.matmul_correct (m := m) (n := n) dot hd
  let A' := fun i j => A i j + L i j
  let B' := fun i j => B i j + R i j
  let T := Common.matmul dot A' B'
  let AR := Common.matmul dot A R
  let LB := Common.matmul dot L B'
  unfold masked
  refine Program.run_call (addM A L) ?_
  refine Program.run_call (addM B R) ?_
  refine Program.run_call (mulM A' B') ?_
  refine Program.run_call (mulM A R) ?_
  refine Program.run_call (mulM L B') ?_
  refine Program.run_call (addM AR LB) ?_
  refine Program.run_call (Program.zipMatrix_correct (· - ·) hs T (fun i j => AR i j + LB i j)) ?_
  have recover : (fun i j => T i j - (AR i j + LB i j)) = Common.matmul dot A B := by
    funext i j
    exact unmask (L i) (fun t => R t j) (A i) (fun t => B t j)
  rw [recover]
  rw [Program.run_ret]
  simp only [Program.inputs_pair, Program.inputs_left, Program.inputs_right, Program.inputs_id,
    Sum.elim_inl, Sum.elim_inr]
  rfl

/-- Tag 1 records one complete scalar reduction. -/
def product : Program Op (sum (matrix m k) (sum (matrix k n) (sum (matrix m k) (matrix k n))))
    (sum (matrix m n) (matrix m n)) :=
  masked (Program.binary Op.add) (Program.binary Op.sub) (.annotate 1 (inner k))

theorem product_eq (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    product.run eval (fun _ => false)
        (Sum.elim (entries L) (Sum.elim (entries R) (Sum.elim (entries A) (entries B)))) =
      Sum.elim (entries (values L R A B).1) (entries (values L R A B).2) := by
  unfold product
  apply masked_eq
  · exact fun x y => binary_eq .add x y
  · exact fun x y => binary_eq .sub x y
  · intro x y
    rw [Program.run_annotate]
    exact inner_eq x y

def multiply (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) : Matrix UInt16 m n × Matrix UInt16 m n :=
  let out := product.run eval (fun _ => false)
    (Sum.elim (entries L) (Sum.elim (entries R) (Sum.elim (entries A) (entries B))))
  (fun i j => out (.inl (i,j,0)), fun i j => out (.inr (i,j,0)))

/-- Word evaluation agrees with the authored program at every dimension. -/
@[csimp] theorem multiply_eq : @multiply = @values := by
  funext m k n L R A B
  rw [multiply, product_eq]
  rfl

theorem multiply_correct (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    (multiply L R A B).1 = Common.matmul dot A B := by
  rw [multiply_eq]
  rfl

theorem multiply_tile {r s : Nat} (I : Fin r → Fin m) (J : Fin s → Fin n)
    (L : Matrix UInt16 m k) (R : Matrix UInt16 k n)
    (A : Matrix UInt16 m k) (B : Matrix UInt16 k n) :
    Prod.map (Common.tile I J) (Common.tile I J) (multiply L R A B) =
      multiply (Common.rows I L) (Common.cols J R) (Common.rows I A) (Common.cols J B) := by
  rw [multiply_eq]
  rfl

end Constructions.PearlPlus.Modular
