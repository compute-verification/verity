import verity.protocols.Round

namespace Rounds
variable {I : Inputs}

namespace Protocol

/-- Project without supplying any private data. Keep the original message indices. -/
def project (g : Protocol I) (p : Party) :=
  g.zipIdx.filter fun (r,_) => r.party == p

/-- Messages released to p through round i, including earlier local results. -/
def known (g : Protocol I) (p : Party) (i : Nat) : List Nat :=
  ((g.project p).flatMap fun (r,j) =>
    if j < i then r.dependencies ++ [j] else if j == i then r.dependencies else []).eraseDups

end Protocol

/-- The provider is invoked once per reached request. It can sample fresh
    randomness or read a clock. An unavailable input aborts this branch. -/
abbrev Provider (I : Inputs) (m : Type → Type) := ∀ {p α}, I p α → m (Option α)

variable {m : Type → Type} [Monad m]

def Round.run (r : Round I) (provide : Provider I m) (read : Nat → Option Message) :
    m (Option Message) := do
  let some xs := r.dependencies.mapM read | return none
  match r with
  | ⟨_,_,.none,f,_⟩ => return f () xs
  | ⟨_,_,.ask request,f,_⟩ => return (← provide request).bind (fun x => f x xs)

/-- Reindexing preserves the whole action, including the request and
    whether it is reached. Each execution may still draw fresh bits. -/
theorem Round.run_reindex (r : Round I) (provide : Provider I m) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.dependencies, after (f i) = before i) :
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
