module

public import verity.Instruction
public import security.Proofs.Foundations

/-! A local program where each primitive is a named pure
    function that may refuse, every wire carries a value of a declared kind,
    and Core's `runWith` evaluates it in `Except String`, so a refusal ends the
    evaluation with its reason at the node that raised it. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Local
open Dataflow (Program)
open scoped Dataflow.Program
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

/-- The same steps on both sides, then the same value on every wire. -/
macro "same_wires" : tactic => `(tactic|
  ((repeat refine bind_congr fun _ => ?_); refine congrArg Except.ok (funext fun w => ?_); cases w <;> rfl))

section Arguments
/-- An argument read off a literal vector: its place's value, then the list's. -/
theorem get_literal {α : Type} {n : Nat} (l : List α) (h : l.toArray.size = n) (i : Fin n) :
    (Vector.mk l.toArray h).get i = l[i.val]'(by have := i.isLt; simp at h; omega) := rfl
theorem get_one {α : Type} (a : α) : (#v[a]).get 0 = a := rfl
theorem val_three {n : Nat} : (3 : Fin (n+4)).val = 3 := rfl
theorem val_four {n : Nat} : (4 : Fin (n+5)).val = 4 := rfl
end Arguments

/-- The only primitives are named steps, each with one result. -/
abbrev Flow {K : Type} (ty : K → Type) := Program (Instruction (Step ty) GatesOnly) Empty

variable {I O S X Y : Type}

/-- A refused step or a guard of the wrong kind ends the evaluation. -/
def Flow.eval (truth : Val ty → Option Bool) (p : Flow ty I O) (x : I → Val ty) :
    Except String (O → Val ty) :=
  p.runWith (m := Except String) (fun op a => match op with
    | .action s => do let y ← s.run a; return fun _ => y
    | .compute h => nomatch h)
    (fun _ b yes no => match truth b with
      | some true => yes ()
      | some false => no ()
      | none => .error "wire kind") x

theorem Flow.eval_seq {J : Type} (truth : Val ty → Option Bool)
    (p : Flow ty I J) (q : Flow ty J O) (x : I → Val ty) :
    Flow.eval truth (p ≫ q) x = Flow.eval truth p x >>= Flow.eval truth q := by
  simp [Flow.eval,Program.seq,Program.runWith] <;> rfl

theorem Flow.eval_rewire {J : Type} (truth : Val ty → Option Bool)
    (p : Flow ty J O) (args : J → I) (x : I → Val ty) :
    Flow.eval truth (p.rewire args) x = Flow.eval truth p (x ∘ args) := by
  simp [Flow.eval,Program.rewire,Program.runWith]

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
  .let (.prim (.action s)) args.get (rest.rewire fun i => if i = w then .inr () else .inl i)

theorem Flow.eval_bind [DecidableEq I] {n : Nat} (truth : Val ty → Option Bool) (w : I) (s : Step ty n)
    (args : Vector I n) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.bind w s args rest) x =
      s.run (x ∘ args.get) >>= fun v => Flow.eval truth rest (bound x w v) := by
  simp only [Flow.bind,Flow.eval,Program.rewire,Program.runWith,bind_assoc,pure_bind,bind_pure,Sum.elim_comp_inr]
  refine bind_congr fun v => congrArg _ (funext fun i => ?_)
  simp only [Function.comp_apply,bound]
  split <;> rfl

@[simp] theorem Flow.eval_ret (truth : Val ty → Option Bool) (refs : O → I) (x : I → Val ty) :
    Flow.eval truth (Program.ret refs : Flow ty I O) x = Except.ok (x ∘ refs) := rfl

/-- Run a graph on the wires `reads` names and bind its results where `out`
    says. The graph's own wires stay inside it. -/
def Flow.sub {J R : Type} (p : Flow ty J R) (reads : J → I) (out : I → Option R)
    (rest : Flow ty I O) : Flow ty I O :=
  .let p reads (rest.rewire fun i => match out i with
    | some r => .inr r
    | none => .inl i)

theorem Flow.eval_sub {J R : Type} (truth : Val ty → Option Bool) (p : Flow ty J R) (reads : J → I)
    (out : I → Option R) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.sub p reads out rest) x =
      Flow.eval truth p (x ∘ reads) >>= fun y =>
        Flow.eval truth rest fun i => match out i with
          | some r => y r
          | none => x i := by
  simp only [Flow.sub,Flow.eval,Program.rewire,Program.runWith,bind_pure,Sum.elim_comp_inr]
  refine bind_congr fun y => congrArg _ (funext fun i => ?_)
  simp only [Function.comp_apply]
  split <;> rfl

/-- Run one indexed body per position and name the results: `out` says which
    wires of the rest are results of the loop. -/
def Flow.loop [DecidableEq I] {n : Nat} (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y))
    (args : Dataflow.Batch S n X → I) (out : I → Option (Dataflow.Batch S n Y))
    (rest : Flow ty I O) : Flow ty I O :=
  Flow.sub (Program.scanIndexed body) args out rest

theorem Flow.eval_loop [DecidableEq I] {n : Nat} (truth : Val ty → Option Bool)
    (body : Fin n → Flow ty (S ⊕ X) (S ⊕ Y)) (args : Dataflow.Batch S n X → I)
    (out : I → Option (Dataflow.Batch S n Y)) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.loop body args out rest) x =
      Dataflow.iterateM (fun i => Flow.eval truth (body i)) (x ∘ args) >>= fun y =>
        Flow.eval truth rest fun i => match out i with
          | some r => y r
          | none => x i := by
  rw [Flow.loop, Flow.eval_sub]
  unfold Flow.eval
  rw [Program.runWith_scanIndexed]
  refine bind_congr fun y => congrArg _ (funext fun i => ?_)
  cases out i <;> rfl

/-- A body of a loop with no carry: it reads its own inputs alone. -/
def Flow.item (p : Flow ty X Y) : Flow ty (Empty ⊕ X) (Empty ⊕ Y) :=
  p.rewire Sum.inr ≫ .ret (Sum.elim Empty.elim id)

theorem Flow.eval_item (truth : Val ty → Option Bool) (p : Flow ty X Y) (y : Empty ⊕ X → Val ty) :
    Flow.eval truth (Flow.item p) y = Flow.eval truth p (y ∘ Sum.inr) >>= fun z => pure (z ∘ Sum.elim Empty.elim id) := by
  rw [Flow.item, Flow.eval_seq, Flow.eval_rewire]
  rfl

/-- Bind w to the result of one of two graphs, as the test wire says. -/
def Flow.choose [DecidableEq I] (w test : I) (yes no : Flow ty I Unit) (rest : Flow ty I O) : Flow ty I O :=
  .let (.branch test yes no) id (rest.rewire fun i => if i = w then .inr () else .inl i)

theorem Flow.eval_choose [DecidableEq I] (truth : Val ty → Option Bool) (w test : I) (yes no : Flow ty I Unit)
    (rest : Flow ty I O) (x : I → Val ty) (b : Bool) (h : truth (x test) = some b) :
    Flow.eval truth (Flow.choose w test yes no rest) x =
      Flow.eval truth (if b then yes else no) x >>= fun y => Flow.eval truth rest (bound x w (y ())) := by
  simp only [Flow.choose,Flow.eval,Program.rewire,Program.runWith,Function.comp_id,Sum.elim_comp_inr,bind_pure,h]
  cases b <;>
  · simp only [Bool.false_eq_true,↓reduceIte]
    refine bind_congr fun y => congrArg _ (funext fun i => ?_)
    simp only [Function.comp_apply,bound]
    split <;> rfl

/-- Rewrite a graph's evaluation to the sequence of its steps, down to the
    next loop or subgraph. The arguments are the wires' values. -/
macro "evaluate" " [" args:Lean.Parser.Tactic.simpLemma,* "]" : tactic =>
  `(tactic| simp only [Flow.eval_bind,Flow.eval_ret,Step.const,Step.unary,Step.binary,Step.ternary,Step.quaternary,Step.quinary,
    Function.comp_def,bound,Val.as_mk,get_literal,Fin.val_zero,Fin.val_one,Fin.val_two,val_three,
    val_four,List.getElem_cons_zero,List.getElem_cons_succ,reduceCtorEq,↓reduceIte,bind_assoc,pure_bind,map_eq_pure_bind,$args,*])

end Verity.Local
