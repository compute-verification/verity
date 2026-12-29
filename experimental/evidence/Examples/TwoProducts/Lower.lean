import verity.Dataflow

/-! Replace a pure operation by a graph with the same argument and result wires. -/
set_option autoImplicit false
namespace Verity.Dataflow
universe u

variable {L W : Nat → Type → Type} {Op : Nat → Type u} {I O : Type}

/-- In the source every operation is a local computation with named outputs. -/
abbrev PureGraph (L : Nat → Type → Type) := Dataflow (fun _ => Empty) L

/-- A rule may add effects, but only its useful outputs enter the old continuation. -/
def lower (rule : ∀ {n K}, L n K → Dataflow Op W (Fin n) K)
    {I O : Type} (p : PureGraph L I O) : Dataflow Op W I O :=
  match p with
  | .ret refs => .ret refs
  | .apply op .. => nomatch op
  | .letMany f args rest => ((rule f).rewire args).plug (lower rule rest)
  | .cond b t e rest => .cond b (lower rule t) (lower rule e) (lower rule rest)
  | .loop body args rest => .loop (fun i => lower rule (body i)) args (lower rule rest)

variable {V : Type}

/-- Evaluate a graph with ordinary local functions and a fixed test for branches. -/
def evalWith {m : Type → Type} [Monad m]
    (perform : ∀ {n}, Op n → (Fin n → V) → m V)
    (compute : ∀ {n K}, W n K → (Fin n → V) → K → V)
    (test : V → Bool) (p : Dataflow Op W I O) (x : I → V) : m (O → V) :=
  p.foldM perform (fun f a => pure (Thunk.pure (compute f a)))
    (fun _ b yes no => if test b then yes () else no ()) x

def evalPure (compute : ∀ {n K}, L n K → (Fin n → V) → K → V)
    (test : V → Bool) (p : PureGraph L I O) (x : I → V) : O → V :=
  evalWith (m := Id) (fun op => nomatch op) compute test p x

end Verity.Dataflow
namespace Verity.Dataflow
universe u

variable {L W : Nat → Type → Type} {Op : Nat → Type u} {I J K O : Type}

private theorem rewire_rewire (p : Dataflow Op W I O) (f : I → J) (g : J → K) :
    (p.rewire f).rewire g = p.rewire (g ∘ f) := by
  induction p generalizing J K <;> simp_all only [rewire]
  all_goals congr 2 <;> funext i <;> cases i <;> rfl

private theorem pipe_rewire (p : Dataflow Op W I J) (q : Dataflow Op W J O) (f : I → K) :
    (p.pipe q).rewire f = (p.rewire f).pipe q := by
  induction p generalizing K <;> simp_all only [pipe, rewire, rewire_rewire]

private theorem plug_pipe (p : Dataflow Op W I J) (q : Dataflow Op W (I ⊕ J) K)
    (r : Dataflow Op W K O) : (p.plug q).pipe r = p.plug (q.pipe r) := by
  induction p <;> simp_all only [plug, pipe, pipe_rewire]

private theorem plug_rewire (p : Dataflow Op W I J) (q : Dataflow Op W (I ⊕ J) O)
    (f : I → K) : (p.plug q).rewire f = (p.rewire f).plug (q.rewire (Sum.map f id)) := by
  induction p generalizing K <;> simp_all only [plug, rewire, rewire_rewire]
  case ret => congr 1; funext i; cases i <;> rfl
  all_goals congr 3 <;> funext i <;> cases i <;> rfl

variable (rule : ∀ {n K}, L n K → Dataflow Op W (Fin n) K)

theorem lower_rewire (p : PureGraph L I O) (f : I → J) :
    lower rule (p.rewire f) = (lower rule p).rewire f := by
  induction p generalizing J with
  | apply op => nomatch op
  | _ => simp_all only [lower, rewire, plug_rewire, rewire_rewire]

/-- Lower either side of a pipeline independently, for any rule. -/
theorem lower_pipe (p : PureGraph L I J) (q : PureGraph L J O) :
    lower rule (p.pipe q) = (lower rule p).pipe (lower rule q) := by
  induction p with
  | apply op => nomatch op
  | _ => simp_all only [lower, pipe, lower_rewire, plug_pipe]

end Verity.Dataflow
