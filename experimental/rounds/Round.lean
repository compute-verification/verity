namespace Rounds

abbrev Party := String
abbrev Inputs := Party → Type
abbrev Message := List Bool
abbrev History := Array (Option Message)

/-- Each invocation gets one private input and the listed earlier messages.
    Reading a message also releases it, even if the function ignores it. -/
structure Round (I : Inputs) where
  party : Party
  inputs : List Nat
  function : I party → List Message → Option Message
  output : Bool := false

abbrev Protocol (I : Inputs) := List (Round I)

variable {I : Inputs}

def Round.eval (r : Round I) (x : I r.party) (read : Nat → Option Message) : Option Message := do
  r.function x (← r.inputs.mapM read)

theorem Round.eval_eq (r : Round I) (x : I r.party) {f g : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, f i = g i) : r.eval x f = r.eval x g := by
  have same : r.inputs.mapM f = r.inputs.mapM g := by
    generalize r.inputs = l at h ⊢
    induction l with
    | nil => rfl
    | cons a l ih =>
      simp only [List.forall_mem_cons] at h
      rw [List.mapM_cons, List.mapM_cons, h.1, ih h.2]
  simp only [eval, same]

def Round.reindex (r : Round I) (f : Nat → Nat) : Round I :=
  {r with inputs := r.inputs.map f}

theorem Round.eval_reindex (r : Round I) (x : I r.party) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, after (f i) = before i) :
    (r.reindex f).eval x after = r.eval x before := by
  simpa only [eval, reindex, List.mapM_map] using
    (r.eval_eq x (f := after ∘ f) (g := before) h)

namespace Protocol

/-- In an open protocol the first n positions are inputs supplied by its parent. -/
def valid (g : Protocol I) (n := 0) : Bool :=
  g.zipIdx.all fun (r,i) => r.inputs.all (· < n+i)

def outputs (g : Protocol I) :=
  g.zipIdx.filterMap fun (r,i) => if r.output then some i else none

/-- Project without supplying any private data. Keep the original message indices. -/
def project (g : Protocol I) (p : Party) : List (Round (fun _ => I p) × Nat) :=
  g.zipIdx.filterMap fun (r,i) =>
    if h : r.party = p then some (⟨p,r.inputs,h ▸ r.function,r.output⟩,i) else none

/-- Messages released to p through round i, including earlier local results. -/
def known (g : Protocol I) (p : Party) (i : Nat) : List Nat :=
  ((g.project p).flatMap fun (r,j) =>
    if j < i then r.inputs ++ [j] else if j == i then r.inputs else []).eraseDups

/-- Reference simulation only. Each party supplies one value per projected
    round. Consume a slot even on abort, so later inputs never shift. -/
def run (g : Protocol I) (supply : ∀ p, List (I p)) : Except String History := do
  unless g.valid do throw "input must precede its use"
  let mut remaining := supply
  let mut h : History := #[]
  for r in g do
    let x :: rest := remaining r.party | throw s!"missing private input for {r.party}"
    remaining := fun p => if e : r.party = p then e ▸ rest else remaining p
    h := h.push (r.eval x fun i => h[i]?.join)
  unless g.all (fun r => (remaining r.party).isEmpty) do throw "unused private input"
  return h

def results (g : Protocol I) (supply : ∀ p, List (I p)) : Except String (List (Option Message)) := do
  let h ← g.run supply
  return g.outputs.map fun i => h[i]?.join

end Protocol
end Rounds
