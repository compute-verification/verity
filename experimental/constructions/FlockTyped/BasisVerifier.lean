module

public import constructions.FlockTyped.SwitchVerifier
public import constructions.FlockTyped.Session

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- A claim as the basis reads it: its point's tail, the byte tables of its seven coins, and its batching coin. -/
structure SwitchedClaim (E : Type) where (tail : Nat → E) (tables : Vector E (16 * 256)) (batch : E)

/-- **The basis summed against eq(point, ·)** over the slice at y, `sums` each claim's `columnSum` at the point: column j's
    weight is the claim's at element j times eq(x's last coordinates, y). -/
def basisSum [Extension E] (p : Packing E) (len ext : Nat) (sums : List (SwitchedClaim E × Vector (Wide E) 128)) (y : Nat) : Wide E :=
  sums.foldl (fun acc (cl, a) =>
    let high := eqAt (fun j : Fin ext => cl.tail (len + j.val)) y
    acc + Fin.foldl 128 (fun acc j => acc + a[j] * p.weigh cl.tables (p.basis j * high)) (0 : Wide E) * cl.batch) 0

end Constructions.FlockTyped

namespace Constructions.FlockTyped.Switch
open Verity.Circuit Arithmetic Linear
open Shape (axis prod)
open scoped Program

abbrev Groups (k : Nat) := prod (axis k) (Tables 128)

def groupProducts (k : Nat) : Circuit (Groups k) (axis k) :=
  (innerProduct 128).map k ≫ .ret (.ofFn fun i => (i,0))

def weighted (k : Nat) : Circuit ((Groups k).sum (axis k)) Scalar :=
  program (groups,batch) do
    let values ← groupProducts k groups
    let y ← innerProduct k (values,batch)
    return y

variable {E : Type} [Zero E] [Add E] [Mul E]

theorem groupProducts_eq (k : Nat) (x y : Fin k → Fin 128 → E) :
    run (groupProducts k) (fun (i,j) => Sum.elim (x i) (y i) j) =
      fun i => Fin.foldl 128 (fun a j => a + x i j * y i j) 0 := by
  funext i
  unfold groupProducts run
  erw [Program.run_seq,Program.run_ret]
  unfold Program.feed
  erw [Function.comp_apply,Wiring.get_ofFn,Program.run_map]
  rw [Fin.foldl_eq_finRange_foldl]
  exact congrFun (innerProduct_eq 128 (x i) (y i)) 0

theorem weighted_eq {T : Type} (ts : List T) (x y : T → Fin 128 → E) (b : T → E) :
    run (weighted ts.length) (Sum.elim (fun (i,j) => Sum.elim (x (ts.get i)) (y (ts.get i)) j)
      (b ∘ ts.get)) =
      scalar (ts.foldl (fun a t => a + Fin.foldl 128 (fun v j => v + x t j * y t j) 0 * b t) 0) := by
  have h := groupProducts_eq ts.length (x ∘ ts.get) (y ∘ ts.get)
  unfold weighted run
  refine Program.run_call h ?_
  refine Program.run_call (innerProduct_eq ts.length
    (fun i => Fin.foldl 128 (fun a j => a + x (ts.get i) j * y (ts.get i) j) 0) (b ∘ ts.get)) ?_
  rw [Program.run_ret,Program.inputs_right,Program.inputs_id]
  simp only [Sum.elim_inr]
  have back : (List.finRange ts.length).map ts.get = ts := by
    apply List.ext_getElem <;> simp
  conv => rhs; rw [← back, List.foldl_map]
  rfl

variable [OfNat E 1] [Extension E] (p : Packing E) (len ext : Nat)
  (ts : List (SwitchedClaim E × Vector (Wide E) 128)) (y : Nat)

def weightAt (cl : SwitchedClaim E) (j : Fin 128) :=
  let high := eqAt (fun i : Fin ext => cl.tail (len + i.val)) y
  p.weigh cl.tables (p.basis j * high)

def component (f : Wide E → E) : E :=
  let x := Sum.elim (fun (i,j) => Sum.elim (fun v => f ((ts.get i).2[v.val]))
    (weightAt p len ext y (ts.get i).1) j) (fun i => (ts.get i).1.batch)
  collect (M := Id) (weighted ts.length) x (fun r => r 0)

theorem component_eq (f : Wide E → E) (hz : f 0 = 0)
    (h : ∀ a b : Wide E, ∀ r : E, f a + f b * r = f (a + b * r)) :
    component p len ext ts y f = f (basisSum p len ext ts y) := by
  unfold component
  rw [collect_eq]
  erw [weighted_eq ts (fun t j => f (t.2[j.val])) (fun t => weightAt p len ext y t.1)
    (fun t => t.1.batch)]
  unfold scalar basisSum
  simp only [Fin.foldl_eq_finRange_foldl]
  rw [← hz]
  apply List.foldl_hom f (init := (0 : Wide E))
  intro a t
  rw [← h]
  congr 2
  apply List.foldl_hom f (init := (0 : Wide E))
  intro s j
  exact h _ _ _

def sumColumns : Wide E :=
  ⟨component p len ext ts y Wide.c0, component p len ext ts y Wide.c1⟩

theorem sumColumns_eq : sumColumns p len ext ts y = basisSum p len ext ts y := by
  rw [sumColumns, component_eq p len ext ts y Wide.c0 rfl (by intros; rfl),
    component_eq p len ext ts y Wide.c1 rfl (by intros; rfl)]

end Constructions.FlockTyped.Switch
