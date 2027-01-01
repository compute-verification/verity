module

public import constructions.FlockTyped.Arithmetic

/-! The same subspace polynomial recurrence builds the public normalizers
and evaluates the novel basis at a queried row. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

section domain
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]

/-- The first k subspace polynomials' steps from y: y ← y² + sv[j]·y. -/
def sIter (sv : List E) : Nat → E → E
  | 0, y => y
  | k + 1, y => let z := sIter sv k y; z * z + sv.getD k 0 * z

/-- The normalisers s_i(v_i), i < n; `ω q` is the domain's q-th point, `ω (2^i)` the basis vector v_i. -/
def svTable (ω : Nat → E) : Nat → List E
  | 0 => []
  | n + 1 => let sv := svTable ω n; sv ++ [sIter sv n (ω (2 ^ n))]

def whatsGo (sv : List E) : Nat → Nat → E → List E → List E
  | 0, _, _, out => out
  | fuel + 1, i, s, out => whatsGo sv fuel (i + 1) (s * s + sv.getD i 0 * s) (out ++ [s * (sv.getD i 0)⁻¹])

/-- Ŵ_i(ω_q), i < n. -/
def whats (ω : Nat → E) (sv : List E) (q n : Nat) : List E := whatsGo sv n 0 (ω q) []
end domain

namespace Subspace
open Verity.Circuit Arithmetic Linear
open scoped Program

def advance : Circuit Pair Pair :=
  program (s,a) do
    let sq ← mul (s,s)
    let next ← mulAdd (sq,a,s)
    return next

/-- Advance one subspace polynomial and emit its normalized value.
The public domain supplies each normalizer and its inverse. -/
def step : Circuit (Scalar.sum Pair) Pair :=
  program (s,a,d) do
    let (carry,also) ← advance (s,a)
    let value ← mul (s,d)
    return (carry,value)

variable {E : Type} [Add E] [Mul E] [OfNat E 0]
local instance : Zero E := ⟨0⟩

theorem step_eq (s a d : E) :
    run step (Sum.elim (scalar s) (pair a d)) = pair (s*s + a*s) (s*d) := by
  funext j
  cases j <;> simp only [step,advance,mulAdd,run,Program.run_let,Program.run_ret,Program.feed] <;>
    simp -index [← run.eq_def,runMul,runAdd,scalar,pair]

theorem advance_eq (s a : E) :
    run advance (pair s a) ∘ Sum.inl = scalar (s*s + a*s) := by
  funext j
  simp only [advance,mulAdd,run,Function.comp_apply,Program.run_let,Program.run_ret,Program.feed]
  simp -index [← run.eq_def,runMul,runAdd,scalar,pair]

def evaluate (sv : List E) (n : Nat) (s : E) : E :=
  let is := List.range n
  collect (M := Id) (.scan is.length advance)
    (Sum.elim (scalar s) fun (i,_) => sv.getD (is.get i) 0) fun out => out (.inl 0)

@[csimp] theorem sIter_eq : @sIter = @evaluate := by
  funext E _ _ _ sv n s
  let f := fun (z : E) (i : Nat) => z*z + sv.getD i 0*z
  have h := Program.run_scan_foldl (eval := @eval E ⟨0⟩ _ _) (test := fun _ => false)
    advance scalar (fun i => scalar (sv.getD i 0)) f
    (fun z i => advance_eq z (sv.getD i 0)) (List.range n) s
  have acc : (List.range n).foldl f s = sIter sv n s := by
    clear h
    induction n with
    | zero => rfl
    | succ n ih =>
      rw [List.range_succ,List.foldl_append,ih,sIter]
      rfl
  rw [acc] at h
  unfold evaluate
  erw [collect_eq]
  exact (congrFun h 0).symm

def inputs (n : Nat) (sv : List E) (i : Nat) (s : E) (inv : E → E) :
    (Shape.batch n Scalar Pair).Pos → E :=
  Sum.elim (scalar s) fun (j,k) =>
    let a := sv.getD (i+j.val) 0
    pair a (inv a) k

def values [Inv E] (sv : List E) (n i : Nat) (s : E) : List E :=
  collect (M := Id) (.scan n step) (inputs n sv i s Inv.inv)
    fun out => List.ofFn fun j => out (.inr (j,0))

theorem values_cons [Inv E] (sv : List E) (n i : Nat) (s : E) :
    values sv (n+1) i s =
      s * (sv.getD i 0)⁻¹ :: values sv n (i+1) (s*s + sv.getD i 0*s) := by
  let a := sv.getD i 0
  let result := run step (Sum.elim (scalar s) (pair a a⁻¹))
  let tail : (Shape.batch n Scalar Pair).Pos → E :=
    Sum.elim (fun j => result (.inl j)) (fun (j,k) => inputs (n+1) sv i s Inv.inv (.inr (j.succ,k)))
  have h : tail = inputs n sv (i+1) (s*s + a*s) Inv.inv := by
    funext j
    rcases j with j|⟨j,k⟩
    · exact congrFun (step_eq s a a⁻¹) (.inl j)
    · simp [tail,inputs,Nat.add_assoc,Nat.add_comm 1]
  unfold values
  erw [collect_eq,collect_eq,List.ofFn_succ]
  change result (.inr 0) :: (List.ofFn fun j => run (.scan n step) tail (.inr (j,0))) = _
  rw [h]
  exact congrArg (· :: _) (congrFun (step_eq s a a⁻¹) (.inr 0))

def appendValues [Inv E] (sv : List E) (n i : Nat) (s : E) (out : List E) :=
  out ++ values sv n i s

@[csimp] theorem whatsGo_eq : @whatsGo = @appendValues := by
  funext E _ _ _ _ sv n
  induction n with
  | zero =>
    funext i s out
    simp [whatsGo,appendValues,values,collect_eq]
  | succ n ih =>
    funext i s out
    rw [whatsGo,ih,appendValues,appendValues,values_cons,List.append_assoc]
    rfl

end Subspace

end Constructions.FlockTyped
