module

public import evidence.Constructions.Flows.Carry

/-! Acting inside a step. A step of a graph is a pure function, so a program
    over what it holds and what its channel holds runs inside one: the step
    takes both on one wire and leaves its result with both after it. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Local

section Acting
variable {m : Type → Type} [Monad m] {S C α β : Type}

/-- Run an action on what is held: its own state, and its channel's. -/
def go (x : StateT S (StateT C m) α) (s : S × C) : m ((α × S) × C) := (x.run s.1).run s.2

/-- What an action leaves for the next one. -/
def after_ (r : (α × S) × C) : S × C := (r.1.2,r.2)

variable (s : S × C)

theorem go_bind (x : StateT S (StateT C m) α) (f : α → StateT S (StateT C m) β) :
    go (x >>= f) s = go x s >>= fun r => go (f r.1.1) (after_ r) := by
  simp only [go,after_,StateT.run_bind]

theorem go_pure (a : α) : go (pure a : StateT S (StateT C m) α) s = pure ((a,s.1),s.2) := rfl

theorem go_steps {σ : Type} (step : Nat → σ → StateT S (StateT C m) σ) (n : Nat) (a : σ) :
    go (steps step n a) s = steps (fun i (r : (σ × S) × C) => go (step i r.1.1) (after_ r)) n ((a,s.1),s.2) := by
  simp only [go,after_,steps_run]

theorem go_lift [LawfulMonad m] (x : m α) :
    go (liftM x : StateT S (StateT C m) α) s = x >>= fun a => pure ((a,s.1),s.2) := by
  change ((x >>= fun a => pure (a,s.2)) >>= fun r => pure ((r.1,s.1),r.2)) = _
  simp only [bind_assoc,pure_bind]
end Acting

variable {K : Type} {ty : K → Type} {I O : Type} [DecidableEq K] [DecidableEq I]

/-- A kind that holds two results: a drawn value, and what is held after it. -/
structure Drawn (ty : K → Type) where
  both : K
  value : K
  held : K
  fst : ty both → ty value
  snd : ty both → ty held
  /-- the name of the step that takes `snd` -/
  after : String

/-- Run one step and name its two results, `w` and `t`. -/
def Flow.bind2 {n : Nat} (d : Drawn ty) (w t : I) (name : String) (s : Step ty n) (args : Vector I n)
    (rest : Flow ty I O) : Flow ty I O :=
  Flow.bind t s args <|
  Flow.bind w (.unary name d.both d.value fun x => pure (d.fst x)) #v[t] <|
  Flow.bind t (.unary d.after d.both d.held fun x => pure (d.snd x)) #v[t] rest

theorem Flow.eval_bind2 {n : Nat} (truth : Val ty → Option Bool) (d : Drawn ty) (w t : I) (apart : (w = t) = False)
    (name : String) (s : Step ty n) (args : Vector I n) (rest : Flow ty I O) (x : I → Val ty) :
    Flow.eval truth (Flow.bind2 d w t name s args rest) x = s.run (x ∘ args.get) >>= fun v => v.as d.both >>= fun b =>
      Flow.eval truth rest (bound (bound x w ⟨d.value,d.fst b⟩) t ⟨d.held,d.snd b⟩) := by
  simp only [Flow.bind2,Flow.eval_bind,Step.unary,Function.comp_def,get_one,bound_self,bound_other _ _ (fun h : t = w => apart ▸ h.symm),
    map_pure,bind_assoc]
  refine bind_congr fun v => ?_
  rcases h : v.as d.both with e | b <;> simp only [ok_bind,error_bind,pure_bind]
  congr 1
  funext i
  simp only [bound]
  split <;> rfl

end Verity.Local
