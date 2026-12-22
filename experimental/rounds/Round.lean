namespace Rounds

abbrev Party := String
abbrev Inputs := Party → Type
abbrev Message := List Bool
abbrev History := Array (Option Message)
abbrev Response := List Message → Option Message

/-- A party's private input and random tape are fixed before interaction. -/
abbrev Computation (I T : Inputs) (p : Party) := I p → T p → Response

/-- Each input names an earlier round. The party receives every listed
    message at this round, even when the function ignores its contents. -/
structure Round (F : Party → Type) where
  party : Party
  inputs : List Nat
  function : F party
  output : Bool := false

abbrev Protocol (I T : Inputs) := List (Round (Computation I T))
abbrev Local := Round (fun _ => Response)

variable {I T : Inputs}

/-- After partial application, only the listed messages remain to be supplied. -/
def Round.bind (r : Round (Computation I T)) (x : I r.party) (t : T r.party) : Local :=
  ⟨r.party, r.inputs, r.function x t, r.output⟩

def Round.eval (r : Local) (read : Nat → Option Message) : Option Message := do
  r.function (← r.inputs.mapM read)

theorem Round.eval_eq (r : Local) {f g : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, f i = g i) : r.eval f = r.eval g := by
  have same : r.inputs.mapM f = r.inputs.mapM g := by
    generalize r.inputs = l at h ⊢
    induction l with
    | nil => rfl
    | cons a l ih =>
      simp only [List.forall_mem_cons] at h
      rw [List.mapM_cons, List.mapM_cons, h.1, ih h.2]
  simp only [eval, same]

def Round.reindex {F} (r : Round F) (f : Nat → Nat) : Round F :=
  {r with inputs := r.inputs.map f}

theorem Round.bind_reindex (r : Round (Computation I T)) (x : I r.party) (t : T r.party)
    (f : Nat → Nat) : (r.reindex f).bind x t = (r.bind x t).reindex f := rfl

theorem Round.eval_reindex (r : Local) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.inputs, after (f i) = before i) :
    (r.reindex f).eval after = r.eval before := by
  simpa only [eval, reindex, List.mapM_map] using
    (r.eval_eq (f := after ∘ f) (g := before) h)

namespace Protocol

/-- In an open protocol the first n positions are inputs supplied by its parent. -/
def valid {F} (g : List (Round F)) (n := 0) : Bool :=
  g.zipIdx.all fun (r,i) => r.inputs.all (· < n+i)

def outputs (g : Protocol I T) :=
  g.zipIdx.filterMap fun (r,i) => if r.output then some i else none

/-- Specialize one party's algorithm. Global indices still identify messages. -/
def project (g : Protocol I T) (p : Party) (x : I p) (t : T p) : List (Local × Nat) :=
  g.zipIdx.filterMap fun (r,i) =>
    if h : r.party = p then some (r.bind (h.symm ▸ x) (h.symm ▸ t), i) else none

/-- Before computing round i, p remembers earlier inputs and its own results.
    Include the inputs to i itself if p acts there. -/
def known (g : Protocol I T) (p : Party) (i : Nat) : List Nat :=
  (g.zipIdx.flatMap fun (r,j) =>
    if r.party != p then [] else
    if j < i then r.inputs ++ [j] else if j == i then r.inputs else []).eraseDups

private def execute (steps : List Local) : Except String History := do
  unless valid steps do throw "input must precede its use"
  let mut h : History := #[]
  for r in steps do
    h := h.push (r.eval fun i => h[i]?.join)
  return h

/-- Only the reference harness holds every party's data. -/
def run (g : Protocol I T) (x : ∀ p, I p) (t : ∀ p, T p) : Except String History :=
  execute (g.map fun r => r.bind (x r.party) (t r.party))

def results (g : Protocol I T) (x : ∀ p, I p) (t : ∀ p, T p) : Except String (List (Option Message)) := do
  let h ← g.run x t
  return g.outputs.map fun i => h[i]?.join

end Protocol
end Rounds
