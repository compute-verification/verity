module

public import constructions.Common.Program
public import constructions.Common.Matmul

/-! Each matrix entry is a single wire. Its value type and the evaluation of
    each scalar operation are parameters of the correctness theorems. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Circuit
open Shape
open Constructions.Common (Matrix)
variable {m k n : Nat} {V : Type}

abbrev scalar := axis 1
abbrev vector (k : Nat) := prod (axis k) scalar
abbrev matrix (m n : Nat) := prod (axis m) (vector n)

def entries (x : Matrix V m n) : (matrix m n).Pos → V := fun (i,j,_) => x i j
def row (x : Fin k → V) : (vector k).Pos → V := fun (i,_) => x i

namespace Program
variable {Op : Nat → Type} [GateCodec Op]
  {eval : ∀ {k}, Op k → (Fin k → V) → V} {test : V → Bool}

def zipMatrix (op : Program Op (sum scalar scalar) scalar) :
    Program Op (sum (matrix m n) (matrix m n)) (matrix m n) :=
  .ret (Wiring.ofFn (O := prod (axis m) (prod (axis n) (sum scalar scalar))) fun (i,j,b) =>
    Sum.map (fun z => (i,j,z)) (fun z => (i,j,z)) b) ≫ (op.map n).map m

theorem zipMatrix_correct {op : Program Op (sum scalar scalar) scalar} (f : V → V → V)
    (correct : ∀ x y, op.run @eval test (Sum.elim (fun _ => x) (fun _ => y)) = fun _ => f x y)
    (x y : Matrix V m n) :
    (zipMatrix op).run @eval test (Sum.elim (entries x) (entries y)) =
      entries (fun i j => f (x i j) (y i j)) := by
  funext ⟨i,j,z⟩
  unfold zipMatrix
  rw [run_seq, run_map, run_map, run_ret]
  refine Eq.trans ?_ (congrFun (correct (x i j) (y i j)) z)
  apply congrArg (fun a => op.run @eval test a z)
  funext b
  unfold Verity.Circuit.Program.feed
  erw [Function.comp_apply, Wiring.get_ofFn]
  cases b <;> rfl

/-- Share the columns across all rows, then share a row across its columns.
    Only the transpose lists individual input positions. -/
def matmul (dot : Program Op (sum (vector k) (vector k)) scalar) :
    Program Op (sum (matrix m k) (matrix k n)) (matrix m n) :=
  let cols : Wiring (matrix k n) (matrix n k) := .ofFn fun (j,l,z) => (l,j,z)
  let byRow : Program Op (sum (matrix n k) (vector k)) (vector n) :=
    .ret (.append (.right _ (.id _)) (.left _ (.id _))) ≫ dot.mapWith n
  .ret (.append (.right _ cols) (.left _ (.id _))) ≫ byRow.mapWith m

theorem matmul_correct {dot : Program Op (sum (vector k) (vector k)) scalar}
    (f : (Fin k → V) → (Fin k → V) → V)
    (correct : ∀ x y, dot.run @eval test (Sum.elim (row x) (row y)) = fun _ => f x y)
    (x : Matrix V m k) (y : Matrix V k n) :
    (matmul dot).run @eval test (Sum.elim (entries x) (entries y)) =
      entries (Constructions.Common.matmul f x y) := by
  funext ⟨i,j,z⟩
  simp only [matmul]
  erw [run_seq, run_mapWith, run_seq, run_mapWith]
  erw [run_ret, run_ret]
  simp only [inputs_pair, inputs_left, inputs_right, inputs_id, Sum.elim_inl, Sum.elim_inr]
  refine Eq.trans ?_ (congrFun (correct (x i) (fun l => y l j)) z)
  apply congrArg (fun a => dot.run @eval test a z)
  funext b
  rcases b with ⟨l,b⟩ | ⟨l,b⟩
  · rfl
  · unfold Verity.Circuit.Program.feed
    erw [Sum.elim_inr, Function.comp_apply, Wiring.get_ofFn]
    rfl

end Program
end Verity.Circuit
