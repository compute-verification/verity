import verity.Dataflow
import security.Proofs.Dataflow

/-! A local computation as a Core dataflow: every node is a named pure
    function that may refuse, every wire carries a value of a declared kind,
    and Core's `foldM` evaluates it in `Except String`, so a refusal ends the
    evaluation with its reason at the node that raised it. -/
set_option autoImplicit false
namespace Verity.Local
universe u

/-- A wire's value: its kind, then a value of that kind's type. -/
abbrev Val {K : Type} (ty : K → Type) := Σ k, ty k

variable {K : Type} {ty : K → Type}

section Kinds
variable [DecidableEq K]

/-- Read a wire at a kind. A wire of another kind refuses. -/
def Val.as (k : K) (v : Val ty) : Except String (ty k) :=
  if h : v.1 = k then pure (h ▸ v.2) else throw "wire kind"

@[simp] theorem Val.as_mk (k : K) (x : ty k) : Val.as k (⟨k,x⟩ : Val ty) = pure x := by
  simp [Val.as]

/-- A named pure function of n wires. -/
structure Step {K : Type} (ty : K → Type) (n : Nat) where
  name : String
  run : (Fin n → Val ty) → Except String (Val ty)

namespace Step

def const (name : String) (b : K) (f : Except String (ty b)) : Step ty 0 :=
  ⟨name,fun _ => Sigma.mk b <$> f⟩

def unary (name : String) (a b : K) (f : ty a → Except String (ty b)) : Step ty 1 :=
  ⟨name,fun x => do let u ← (x 0).as a; Sigma.mk b <$> f u⟩

def binary (name : String) (a₁ a₂ b : K) (f : ty a₁ → ty a₂ → Except String (ty b)) : Step ty 2 :=
  ⟨name,fun x => do let u ← (x 0).as a₁; let v ← (x 1).as a₂; Sigma.mk b <$> f u v⟩

def ternary (name : String) (a₁ a₂ a₃ b : K)
    (f : ty a₁ → ty a₂ → ty a₃ → Except String (ty b)) : Step ty 3 :=
  ⟨name,fun x => do
    let u ← (x 0).as a₁; let v ← (x 1).as a₂; let w ← (x 2).as a₃; Sigma.mk b <$> f u v w⟩

end Step
end Kinds

theorem ok_bind {ε α β : Type} (a : α) (f : α → Except ε β) : (Except.ok a >>= f) = f a := rfl
theorem error_bind {ε α β : Type} (e : ε) (f : α → Except ε β) : (Except.error e >>= f) = .error e := rfl

section Arguments
variable {α : Type} (a b c : α)
@[simp] theorem get_one : (#v[a]).get 0 = a := rfl
@[simp] theorem get_two_first : (#v[a,b]).get 0 = a := rfl
@[simp] theorem get_two_second : (#v[a,b]).get 1 = b := rfl
@[simp] theorem get_three_first : (#v[a,b,c]).get 0 = a := rfl
@[simp] theorem get_three_second : (#v[a,b,c]).get 1 = b := rfl
@[simp] theorem get_three_third : (#v[a,b,c]).get 2 = c := rfl
end Arguments

/-- A local computation: Core's dataflow over named steps. Every computation
    is a step, so `operations` lists all the work there is. -/
abbrev Flow {K : Type} (ty : K → Type) := Dataflow (Step ty) GatesOnly

variable {I O S X Y : Type}

/-- Core's evaluation with refusals. `truth` reads a conditional's test. -/
def Flow.eval (truth : Val ty → Option Bool) (p : Flow ty I O) (x : I → Val ty) :
    Except String (O → Val ty) :=
  p.foldM (m := Except String) (fun s a => s.run a) (fun h => h.elim)
    (fun _ b yes no => match truth b with
      | some true => yes ()
      | some false => no ()
      | none => .error "wire kind") x

/-- The environment after wire w is bound. -/
def bound [DecidableEq I] (x : I → Val ty) (w : I) (v : Val ty) (i : I) : Val ty :=
  if i = w then v else x i

@[simp] theorem bound_self [DecidableEq I] (x : I → Val ty) (w : I) (v : Val ty) : bound x w v w = v := by
  simp [bound]

theorem bound_other [DecidableEq I] (x : I → Val ty) {w i : I} (v : Val ty) (h : i ≠ w) :
    bound x w v i = x i := by
  simp [bound,h]

/-- Run one step and name its result w for the rest. An earlier value of w
    is out of reach from there on. -/
def Flow.bind [DecidableEq I] {n : Nat} (w : I) (s : Step ty n) (args : Vector I n)
    (rest : Flow ty I O) : Flow ty I O :=
  .apply s args.get (rest.rewire fun i => if i = w then .inr () else .inl i)

theorem Flow.eval_bind [DecidableEq I] {n : Nat} (truth : Val ty → Option Bool) (w : I) (s : Step ty n)
    (args : Vector I n) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.bind w s args rest) x =
      s.run (x ∘ args.get) >>= fun v => Flow.eval truth rest (bound x w v) := by
  simp only [Flow.bind,Flow.eval,Dataflow.foldM,Dataflow.foldM_rewire]
  congr 1
  funext v
  congr 1
  funext i
  simp only [Function.comp_apply,bound]
  split <;> rfl

@[simp] theorem Flow.eval_ret (truth : Val ty → Option Bool) (refs : O → I) (x : I → Val ty) :
    Flow.eval truth (Dataflow.ret refs : Flow ty I O) x = Except.ok (x ∘ refs) := rfl

/-- Run one indexed body per position and name the results: `out` says which
    wires of the rest are results of the loop. -/
def Flow.loop [DecidableEq I] {n : Nat} (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y))
    (args : Dataflow.Batch S n X → I) (out : I → Option (Dataflow.Batch S n Y))
    (rest : Flow ty I O) : Flow ty I O :=
  Dataflow.loop body args (rest.rewire fun i => match out i with
    | some y => .inr y
    | none => .inl i)

theorem Flow.eval_loop [DecidableEq I] {n : Nat} (truth : Val ty → Option Bool)
    (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y)) (args : Dataflow.Batch S n X → I)
    (out : I → Option (Dataflow.Batch S n Y)) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.loop body args out rest) x =
      Dataflow.iterateM (fun i => Flow.eval truth (body i)) (x ∘ args) >>= fun y =>
        Flow.eval truth rest fun i => match out i with
          | some r => y r
          | none => x i := by
  simp only [Flow.loop,Flow.eval,Dataflow.foldM,Dataflow.foldM_rewire]
  congr 1
  funext y
  congr 1
  funext i
  simp only [Function.comp_apply]
  split <;> rfl

/-- The names of the steps, in the order the graph lists them. -/
def Flow.names (p : Flow ty I O) : List String := p.operations.map fun s => s.2.name

end Verity.Local
