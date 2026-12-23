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

def Round.respond (r : Round I) (provide : Provider I m) (xs : List Message) :
    m (Option Message) := do
  match r with
  | ⟨_,_,.none,f,_⟩ => return f () xs
  | ⟨_,_,.ask request,f,_⟩ => return (← provide request).bind (fun x => f x xs)
  | ⟨_,_,.whenActive request active,f,_⟩ =>
    if active xs then return (← provide request).bind (fun x => f (some x) xs)
    else return f none xs

def Round.dispatch (r : Round I) (reply : List Message → m (Option Message))
    (read : Nat → Option Message) : m (Option Message) := do
  let some xs := r.dependencies.mapM read | return none
  reply xs

def Round.run (r : Round I) (provide : Provider I m) (read : Nat → Option Message) :=
  r.dispatch (r.respond provide) read

/-- Reindexing preserves the whole action, including the request and
    whether it is reached. Each execution may still draw fresh bits. -/
theorem Round.run_reindex (r : Round I) (provide : Provider I m) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.dependencies, after (f i) = before i) :
    (r.reindex f).run provide after = r.run provide before := by
  have same := r.read_eq (f := after ∘ f) (g := before) h
  obtain ⟨_,_,req,_,_⟩ := r
  cases req <;>
    simp only [run, dispatch, respond, reindex, List.mapM_map, same]

namespace Protocol
def step (reply : Nat → Round I → List Message → m (Option Message))
    (h : History) (r : Round I) : m History := do
  let msg ← r.dispatch (reply h.size r) (fun i => h[i]?.join)
  return h.push msg

variable [MonadExceptOf String m]

/-- A single loop for reference execution and security experiments.
    Only reached rounds can request a reply. -/
def interact (g : Protocol I) (reply : Nat → Round I → List Message → m (Option Message)) :
    m History := do
  unless g.valid do throw "input must precede its use"
  g.foldlM (step reply) #[]

def run (g : Protocol I) (provide : Provider I m) : m History :=
  g.interact fun _ r xs => r.respond provide xs

def results (g : Protocol I) (provide : Provider I m) : m (List (Option Message)) := do
  let h ← g.run provide
  return g.outputs.map fun i => h[i]?.join

end Protocol

end Rounds
