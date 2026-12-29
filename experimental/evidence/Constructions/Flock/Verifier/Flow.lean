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

def quaternary (name : String) (a₁ a₂ a₃ a₄ b : K)
    (f : ty a₁ → ty a₂ → ty a₃ → ty a₄ → Except String (ty b)) : Step ty 4 :=
  ⟨name,fun x => do
    let u ← (x 0).as a₁; let v ← (x 1).as a₂; let w ← (x 2).as a₃; let z ← (x 3).as a₄
    Sigma.mk b <$> f u v w z⟩

def quinary (name : String) (a₁ a₂ a₃ a₄ a₅ b : K)
    (f : ty a₁ → ty a₂ → ty a₃ → ty a₄ → ty a₅ → Except String (ty b)) : Step ty 5 :=
  ⟨name,fun x => do
    let u ← (x 0).as a₁; let v ← (x 1).as a₂; let w ← (x 2).as a₃; let y ← (x 3).as a₄; let z ← (x 4).as a₅
    Sigma.mk b <$> f u v w y z⟩

end Step
end Kinds

theorem ok_bind {ε α β : Type} (a : α) (f : α → Except ε β) : (Except.ok a >>= f) = f a := rfl
theorem error_bind {ε α β : Type} (e : ε) (f : α → Except ε β) : (Except.error e >>= f) = .error e := rfl

/-- Equal first steps, then equal rests, in any monad. -/
theorem bind_both {m : Type → Type u} [Bind m] {α β : Type} {x y : m α} {f g : α → m β} (h : x = y)
    (k : ∀ a, f a = g a) : (x >>= f) = y >>= g := by
  rw [h,funext k]

theorem ite_bind {m : Type → Type u} [Bind m] {α β : Type} (c : Prop) [Decidable c] (x y : m α) (f : α → m β) :
    ((if c then x else y) >>= f) = if c then x >>= f else y >>= f := by
  split <;> rfl

theorem bind_eq_ok {ε α β : Type} {x : Except ε α} {f : α → Except ε β} {b : β} :
    (x >>= f) = .ok b ↔ ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x <;> simp [ok_bind,error_bind]

/-- Both sides may use that the first step succeeded. -/
theorem bind_congr_ok {ε α β : Type} {x : Except ε α} {f g : α → Except ε β} (h : ∀ a, x = .ok a → f a = g a) :
    (x >>= f) = x >>= g := by
  cases x with
  | error => rfl
  | ok a => exact h a rfl

/-- One step of two texts of the same steps. -/
macro "same_step" : tactic => `(tactic| with_reducible first
  | rfl
  | refine bind_congr fun _ => ?_
  | refine ite_congr rfl (fun _ => ?_) fun _ => ?_)

section Arguments
variable {α : Type} (a b c d e : α)
@[simp] theorem get_one : (#v[a]).get 0 = a := rfl
@[simp] theorem get_two_first : (#v[a,b]).get 0 = a := rfl
@[simp] theorem get_two_second : (#v[a,b]).get 1 = b := rfl
@[simp] theorem get_three_first : (#v[a,b,c]).get 0 = a := rfl
@[simp] theorem get_three_second : (#v[a,b,c]).get 1 = b := rfl
@[simp] theorem get_three_third : (#v[a,b,c]).get 2 = c := rfl
@[simp] theorem get_four_first : (#v[a,b,c,d]).get 0 = a := rfl
@[simp] theorem get_four_second : (#v[a,b,c,d]).get 1 = b := rfl
@[simp] theorem get_four_third : (#v[a,b,c,d]).get 2 = c := rfl
@[simp] theorem get_four_fourth : (#v[a,b,c,d]).get 3 = d := rfl
@[simp] theorem get_five_first : (#v[a,b,c,d,e]).get 0 = a := rfl
@[simp] theorem get_five_second : (#v[a,b,c,d,e]).get 1 = b := rfl
@[simp] theorem get_five_third : (#v[a,b,c,d,e]).get 2 = c := rfl
@[simp] theorem get_five_fourth : (#v[a,b,c,d,e]).get 3 = d := rfl
@[simp] theorem get_five_fifth : (#v[a,b,c,d,e]).get 4 = e := rfl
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

/-- Run a graph on the wires `reads` names and bind its results where `out`
    says. The graph's own wires stay inside it. -/
def Flow.sub {J R : Type} (p : Flow ty J R) (reads : J → I) (out : I → Option R)
    (rest : Flow ty I O) : Flow ty I O :=
  (p.rewire reads).plug (rest.rewire fun i => match out i with
    | some r => .inr r
    | none => .inl i)

theorem Flow.eval_sub {J R : Type} (truth : Val ty → Option Bool) (p : Flow ty J R) (reads : J → I)
    (out : I → Option R) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.sub p reads out rest) x =
      Flow.eval truth p (x ∘ reads) >>= fun y =>
        Flow.eval truth rest fun i => match out i with
          | some r => y r
          | none => x i := by
  simp only [Flow.sub,Flow.eval,Dataflow.foldM_plug,Dataflow.foldM_rewire]
  congr 1
  funext y
  congr 1
  funext i
  simp only [Function.comp_apply]
  split <;> rfl

/-- Bind w to the result of one of two graphs, as the test wire says. -/
def Flow.choose [DecidableEq I] (w test : I) (yes no : Flow ty I Unit) (rest : Flow ty I O) : Flow ty I O :=
  .cond (k := 1) test (yes.pipe (.ret fun _ => ())) (no.pipe (.ret fun _ => ()))
    (rest.rewire fun i => if i = w then .inr 0 else .inl i)

theorem Flow.eval_choose [DecidableEq I] (truth : Val ty → Option Bool) (w test : I) (yes no : Flow ty I Unit)
    (rest : Flow ty I O) (x : I → Val ty) (b : Bool) (h : truth (x test) = some b) :
    Flow.eval truth (Flow.choose w test yes no rest) x =
      Flow.eval truth (if b then yes else no) x >>= fun y => Flow.eval truth rest (bound x w (y ())) := by
  simp only [Flow.choose,Flow.eval,Dataflow.foldM,Dataflow.foldM_rewire,Dataflow.foldM_pipe,h]
  cases b <;>
  · simp only [Bool.false_eq_true,↓reduceIte,bind_assoc,pure_bind]
    refine bind_congr fun y => ?_
    congr 1
    funext i
    simp only [Function.comp_apply,bound]
    split <;> rfl

/-- Rewrite a graph's evaluation to the sequence of its steps, down to the
    next loop or subgraph. The arguments are the wires' values. -/
macro "evaluate" " [" args:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp only [Flow.eval_bind,Flow.eval_ret,Step.const,Step.unary,Step.binary,Step.ternary,Step.quaternary,Step.quinary,
    Function.comp_def,bound,Val.as_mk,get_one,get_two_first,get_two_second,get_three_first,get_three_second,
    get_three_third,get_four_first,get_four_second,get_four_third,get_four_fourth,
    get_five_first,get_five_second,get_five_third,get_five_fourth,get_five_fifth,reduceCtorEq,↓reduceIte,
    bind_assoc,pure_bind,map_eq_pure_bind,$args,*])

/-- The names of the steps, in the order the graph lists them. -/
def Flow.names (p : Flow ty I O) : List String := p.operations.map fun s => s.2.name

section Names
theorem operations_plug {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type} (p : Dataflow Op W I J)
    (q : Dataflow Op W (I ⊕ J) O) : (p.plug q).operations = p.operations ++ q.operations := by
  induction p generalizing O <;> simp_all [Dataflow.plug,Dataflow.operations,Dataflow.operations_rewire]

theorem operations_pipe {Op : Nat → Type _} {W : Nat → Type → Type} {I J O : Type} (p : Dataflow Op W I J)
    (q : Dataflow Op W J O) : (p.pipe q).operations = p.operations ++ q.operations := by
  induction p <;> simp_all [Dataflow.pipe,Dataflow.operations,Dataflow.operations_rewire]

theorem names_ret (refs : O → I) : Flow.names (Dataflow.ret refs : Flow ty I O) = [] := rfl

theorem names_bind [DecidableEq I] {n : Nat} (w : I) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) :
    Flow.names (Flow.bind w s args rest) = s.name :: Flow.names rest := by
  simp [Flow.names,Flow.bind,Dataflow.operations,Dataflow.operations_rewire]

theorem names_sub {J R : Type} (p : Flow ty J R) (reads : J → I) (out : I → Option R) (rest : Flow ty I O) :
    Flow.names (Flow.sub p reads out rest) = Flow.names p ++ Flow.names rest := by
  simp [Flow.names,Flow.sub,operations_plug,Dataflow.operations_rewire]
end Names

end Verity.Local
