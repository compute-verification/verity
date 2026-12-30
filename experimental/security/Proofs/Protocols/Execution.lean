module

public import security.Properties.Execution
public import security.Proofs.Protocols.Dataflow

/-! Record only observable steps. Reading exactly those events reproduces
    the result and consumes nothing from a later computation. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Execution
open Verity
variable {I : Inputs} {X Y Z : Type}

def Reads (r : Read X) (h : Log) (x : X) : Prop :=
  ∀ tail, r.run (h ++ tail) = some (x,tail)

private structure Exact (w : StateM Log X) (r : Read X) : Prop where
  write : ∀ h, ∃ used, (w.run h).2 = h ++ used ∧ Reads r used (w.run h).1
  split : ∀ {h x tail}, r.run h = some (x,tail) → ∃ used, h = used ++ tail ∧ Reads r used x

private theorem Exact.pure (x : X) : Exact (pure x) (pure x) := by
  constructor
  · intro h; exact ⟨[],(List.append_nil h).symm,fun _ => rfl⟩
  · intro h y tail eq
    change some (x,h) = _ at eq
    cases eq; exact ⟨[],rfl,fun _ => rfl⟩

theorem Reads.bind {r : Read X} {k : X → Read Y} {x : X} {y : Y} {h t : Log}
    (a : Reads r h x) (b : Reads (k x) t y) : Reads (r >>= k) (h ++ t) y := by
  intro tail
  rw [List.append_assoc, StateT.run_bind, a]
  exact b tail

private theorem Exact.bind {w : StateM Log X} {r : Read X}
    {f : X → StateM Log Y} {g : X → Read Y}
    (a : Exact w r) (b : ∀ x, Exact (f x) (g x)) : Exact (w >>= f) (r >>= g) := by
  constructor
  · intro h
    obtain ⟨l,e,hr⟩ := a.write h
    obtain ⟨t,u,hg⟩ := (b (w.run h).1).write (w.run h).2
    refine ⟨l ++ t,?_,hr.bind hg⟩
    exact u.trans (by rw [e,List.append_assoc])
  · intro h y tail ok
    simp only [StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
    obtain ⟨⟨x,mid⟩,first,next⟩ := ok
    dsimp only at next
    obtain ⟨l,e,hr⟩ := a.split first
    obtain ⟨t,u,hg⟩ := (b x).split next
    exact ⟨l ++ t,by rw [e,u,List.append_assoc],hr.bind hg⟩

private theorem action (a : Answers I) {n : Nat} (op : Local I n) (args : Option (List Message)) :
    Exact (record a op args) (read a op args) := by
  constructor
  · intro h
    let i := nextTurn h op.party
    refine ⟨[.turn i op.party args (answer a i op args)],rfl,?_⟩
    intro tail; simp [read,record,StateT.run,guard,i]
  · rintro (_|⟨_|_⟩) x tail eq <;> simp [read,StateT.run,guard] at eq
    split at eq <;> simp [failure] at eq
    obtain ⟨rfl,rfl⟩ := eq
    rename_i good
    obtain ⟨rfl,rfl,rfl⟩ := good
    exact ⟨[_],rfl,by intro; simp [read,StateT.run,guard]⟩

private theorem picked (ps : List Party) (b : Option Bool) : Exact (select ps b) (choice ps b) := by
  constructor
  · intro h; exact ⟨[.choice ps b],rfl,by intro; simp [choice,StateT.run,select,guard]⟩
  · rintro (_|⟨e,t⟩) x tail eq <;> simp [choice,StateT.run,guard] at eq
    split at eq <;> simp [failure] at eq
    obtain ⟨rfl,rfl⟩ := eq
    subst e
    exact ⟨[_],rfl,by intro; simp [choice,StateT.run,guard]⟩

/-- **One induction over a graph's run.** A relation between two computations that holds between equal results and is
    kept by sequencing holds between two runs of one graph, once it holds between their turns and between their choices. -/
theorem interactFlow_related {m m' : Type → Type} [Monad m] [Monad m'] {R : ∀ {X : Type}, m X → m' X → Prop}
    (pure : ∀ {X : Type} (x : X), R (pure x) (pure x))
    (bind : ∀ {X Y : Type} {w : m X} {w' : m' X} {f : X → m Y} {f' : X → m' Y},
      R w w' → (∀ x, R (f x) (f' x)) → R (w >>= f) (w' >>= f'))
    {reply : ∀ {n : Nat}, Local I n → Option (List Message) → m (Option Message)}
    {reply' : ∀ {n : Nat}, Local I n → Option (List Message) → m' (Option Message)}
    {deliver : List Party → Option Bool → m Unit} {deliver' : List Party → Option Bool → m' Unit}
    (turn : ∀ {n : Nat} (op : Local I n) (args : Option (List Message)), R (reply op args) (reply' op args))
    (choice : ∀ (ps : List Party) (b : Option Bool), R (deliver ps b) (deliver' ps b))
    (g : Protocol (Local I) X Y) (x : X → Option Message) :
    R (interactFlow g (fun op => op) reply deliver x) (interactFlow g (fun op => op) reply' deliver' x) := by
  unfold interactFlow
  induction g using Dataflow.Program.inductionUnroll with
  | ret => exact pure _
  | prim instr =>
    cases instr with
    | action op =>
      simp only [Dataflow.Program.foldActions,Dataflow.Program.runWith,Dataflow.Program.dispatch]
      exact bind (turn _ _) fun _ => pure _
    | compute f =>
      simp only [Dataflow.Program.foldActions,Dataflow.Program.runWith,Dataflow.Program.dispatch,localResults]
      split <;> exact bind (pure _) fun _ => pure _
  | seq p args rest first next =>
    simp only [Dataflow.Program.foldActions_let]
    exact bind (first _) fun _ => next _
  | branch b t e it ie =>
    simp only [Dataflow.Program.foldActions_branch,branch]
    refine bind (choice _ _) fun _ => ?_
    cases selectorBit (x b) with
    | none => exact pure _
    | some v => cases v <;> first | exact it x | exact ie x
  | scan n p ih =>
    simp only [Dataflow.Program.foldActions_scan]
    exact ih x

private theorem exact_run (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message) :
    Exact (play a g x) (replay a g x) := by
  exact interactFlow_related Exact.pure Exact.bind (action a) picked g x

/-- Continuing a graph retains every earlier delivery, in order. -/
theorem play_extends (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message)
    (h : Log) : ∃ suffix, ((play a g x).run h).2 = h ++ suffix := by
  obtain ⟨used,eq,_⟩ := (exact_run a g x).write h
  exact ⟨used,eq⟩

theorem played (a : Answers I) (g : Protocol (Local I) X Y) (x : X → Option Message) :
    let (out,h) := (play a g x).run []
    Played a g x h out := by
  obtain ⟨h,e,ok⟩ := (exact_run a g x).write []
  change (replay a g x).run ((play a g x).run []).2 = some (((play a g x).run []).1,[])
  simp only [e,List.nil_append]
  simpa using ok []

variable {a : Answers I} {h : Log} {g : Protocol (Local I) X Y}
  {x : X → Option Message} {y : Y → Option Message}

theorem Played.reads (ok : Played a g x h y) : Reads (replay a g x) h y := by
  obtain ⟨e,eq,good⟩ := (exact_run a g x).split ok
  simpa [eq] using good

theorem Played.rewire {f : X → Z} {z : Z → Option Message} :
    Played a (g.rewire f) z h y ↔ Played a g (z ∘ f) h y := by
  simp only [Played,replay,interactFlow,Dataflow.Program.foldActions_rewire]

private theorem split {r : Read X} {s : X → Read Y} {y : Y}
    (ex : ∀ {h x tail}, r.run h = some (x,tail) → ∃ used, h = used ++ tail ∧ Reads r used x)
    (ok : (r >>= s).run h = some (y,[])) :
    ∃ l t z, h = l ++ t ∧ r.run l = some (z,[]) ∧ (s z).run t = some (y,[]) := by
  simp only [StateT.run_bind,Option.bind_eq_bind,Option.bind_eq_some_iff] at ok
  obtain ⟨⟨z,t⟩,first,next⟩ := ok
  obtain ⟨l,e,hr⟩ := ex first
  exact ⟨l,t,z,e,by simpa using hr [],next⟩

theorem Played.comp {k : Protocol (Local I) Y Z} {z : Z → Option Message}
    (ok : Played a (k.comp g) x h z) :
    ∃ l t y, h = l ++ t ∧ Played a g x l y ∧ Played a k y t z := by
  simp only [Played,replay,interactFlow,Dataflow.Program.foldActions_comp] at ok
  exact split (exact_run a g x).split ok

theorem Played.comp_withInput {k : Protocol (Local I) (X ⊕ Y) Z} {z : Z → Option Message}
    (ok : Played a (k.comp g.withInput) x h z) :
    ∃ l t y, h = l ++ t ∧ Played a g x l y ∧ Played a k (Sum.elim x y) t z := by
  simp only [Played,replay,interactFlow,Dataflow.Program.foldActions_comp_withInput] at ok
  exact split (exact_run a g x).split ok

theorem Played.ret {f : Y → X} :
    Played a (.ret f) x h y ↔ x ∘ f = y ∧ h = [] := by
  change some (x ∘ f,h) = some (y,[]) ↔ _
  simp

theorem Played.step {n : Nat} {op : Local I n} {args : Fin n → X}
    {rest : Protocol (Local I) (X ⊕ Unit) Y} :
    Played a (.letOp (.action op) args rest) x h y ↔
    let xs := (List.ofFn (x ∘ args)).mapM id
    ∃ i tail, h = .turn i op.party xs (answer a i op xs) :: tail ∧
      Played a rest (Sum.elim x fun _ => answer a i op xs) tail y := by
  simp only [Played,replay,interactFlow,Verity.Dataflow.Program.foldActions_action,StateT.run_bind]
  cases h with
  | nil => simp [read,StateT.run]
  | cons e t =>
    cases e with
    | choice => simp [read,StateT.run]
    | turn i p inputs out =>
      simp only [read,StateT.run,guard]
      split
      · rename_i good
        obtain ⟨rfl,rfl,rfl⟩ := good
        simp [and_assoc]
      · rename_i bad
        simp [failure]
        rintro j t2 rfl rfl rfl rfl
        exact False.elim (bad ⟨rfl,rfl,rfl⟩)

theorem Played.localWork {n : Nat} {K : Type} {f : WireFn n K} {args : Fin n → X}
    {rest : Protocol (Local I) (X ⊕ K) Y} :
    Played a (.letOp (.compute f) args rest) x h y ↔
      Played a rest (Sum.elim x (localResults (m := Id) f (x ∘ args)).get) h y := by
  simp only [Played,replay,interactFlow,Verity.Dataflow.Program.foldActions_compute,localResults]
  split <;> rfl

/-- Cutting a run at a binding preserves the exact events of both parts. -/
theorem Played.binding {A B} {op : Protocol (Local I) A B} {args : A → X}
    {rest : Protocol (Local I) (X ⊕ B) Y} :
    Played a (.let op args rest) x h y ↔
    ∃ l u z, h = l ++ u ∧ Played a op (x ∘ args) l z ∧ Played a rest (Sum.elim x z) u y := by
  change (replay a op (x ∘ args) >>= fun z => replay a rest (Sum.elim x z)).run h = some (y,[]) ↔ _
  constructor
  · exact split (exact_run a op (x ∘ args)).split
  · rintro ⟨l,u,z,rfl,read,rest⟩
    obtain ⟨used,e,good⟩ := (exact_run a op (x ∘ args)).split read
    rw [List.append_nil] at e
    rw [StateT.run_bind, e, good]
    exact rest

end Rounds.Execution
