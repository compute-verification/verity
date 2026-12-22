namespace Rounds

abbrev Party := String
abbrev Inputs := Party → Type → Type
abbrev Message := List Bool
abbrev History := Array (Option Message)

/-- A construction declares the private inputs it uses. A request of type
    I p α can be answered by party p with a value of type α. -/
inductive PrivateInput (I : Inputs) (p : Party) : Type → Type 1 where
  | none : PrivateInput I p Unit
  | ask {α} (request : I p α) : PrivateInput I p α

/-- Each invocation gets one private input and the listed earlier messages.
    Reading a message also releases it, even if the function ignores it. -/
structure Round (I : Inputs) where
  party : Party
  inputs : List Nat
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → List Message → Option Message
  output : Bool := false

abbrev Protocol (I : Inputs) := List (Round I)

variable {I : Inputs}

def Round.eval (r : Round I) (x : r.α) (read : Nat → Option Message) : Option Message := do
  r.function x (← r.inputs.mapM read)

theorem Round.read_eq (r : Round I) {f g : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, f i = g i) : r.inputs.mapM f = r.inputs.mapM g := by
  generalize r.inputs = l at h ⊢
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.forall_mem_cons] at h
    rw [List.mapM_cons, List.mapM_cons, h.1, ih h.2]

def Round.reindex (r : Round I) (f : Nat → Nat) : Round I :=
  {r with inputs := r.inputs.map f}

theorem Round.eval_reindex (r : Round I) (x : r.α) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, after (f i) = before i) :
    (r.reindex f).eval x after = r.eval x before := by
  simp only [eval, reindex, List.mapM_map, r.read_eq (f := after ∘ f) (g := before) h]

namespace Protocol

/-- In an open protocol the first n positions are inputs supplied by its parent. -/
def valid (g : Protocol I) (n := 0) : Bool :=
  g.zipIdx.all fun (r,i) => r.inputs.all (· < n+i)

def outputs (g : Protocol I) :=
  g.zipIdx.filterMap fun (r,i) => if r.output then some i else none

/-- Project without supplying any private data. Keep the original message indices. -/
def project (g : Protocol I) (p : Party) :=
  g.zipIdx.filter fun (r,_) => r.party == p

/-- Messages released to p through round i, including earlier local results. -/
def known (g : Protocol I) (p : Party) (i : Nat) : List Nat :=
  ((g.project p).flatMap fun (r,j) =>
    if j < i then r.inputs ++ [j] else if j == i then r.inputs else []).eraseDups

end Protocol

/-- The provider is invoked once per reached request. It can sample fresh
    randomness or read a clock. An unavailable input aborts this branch. -/
abbrev Provider (I : Inputs) (m : Type → Type) := ∀ {p α}, I p α → m (Option α)

variable {m : Type → Type} [Monad m]

def Round.run (r : Round I) (provide : Provider I m) (read : Nat → Option Message) :
    m (Option Message) := do
  let some xs := r.inputs.mapM read | return none
  match r with
  | ⟨_,_,.none,f,_⟩ => return f () xs
  | ⟨_,_,.ask request,f,_⟩ => return (← provide request).bind (fun x => f x xs)

/-- Reindexing preserves the whole action, including the request and
    whether it is reached. Each execution may still draw fresh bits. -/
theorem Round.run_reindex (r : Round I) (provide : Provider I m) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, after (f i) = before i) :
    (r.reindex f).run provide after = r.run provide before := by
  have same := r.read_eq (f := after ∘ f) (g := before) h
  obtain ⟨_,_,req,_,_⟩ := r
  cases req <;>
    simp only [run, reindex, List.mapM_map, same]

namespace Protocol
variable [MonadExceptOf String m]

def run (g : Protocol I) (provide : Provider I m) : m History := do
  unless g.valid do throw "input must precede its use"
  let mut h : History := #[]
  for r in g do
    let msg ← r.run provide (fun i => h[i]?.join)
    h := h.push msg
  return h

def results (g : Protocol I) (provide : Provider I m) : m (List (Option Message)) := do
  let h ← g.run provide
  return g.outputs.map fun i => h[i]?.join

end Protocol
end Rounds
