namespace Rounds

abbrev Party := String
abbrev Inputs := Party → Type
abbrev Message := List Bool
abbrev History := Array (Option Message)

/-- Each input names an earlier round. The party receives every listed
    message at this round, even when the function ignores its contents. -/
structure Round (I : Inputs) where
  party : Party
  inputs : List Nat
  function : I party → List Message → Option Message
  output : Bool := false

abbrev Protocol (I : Inputs) := List (Round I)
abbrev Supply (I : Inputs) := ∀ p, Nat → I p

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

/-- A relocated round computes exactly the same message if we supply the
    same private input and the same results at the new addresses. -/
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

/-- Keep the global indices, so a party can fetch precisely its own inputs. -/
def project (g : Protocol I) (p : Party) : List (Round (fun _ => I p) × Nat) :=
  g.zipIdx.filterMap fun (r,i) =>
    if h : r.party = p then
      some (⟨p, r.inputs, h ▸ r.function, r.output⟩, i)
    else none

/-- Before computing round i, p remembers earlier inputs and its own results.
    Include the inputs to i itself if p acts there. -/
def known (g : Protocol I) (p : Party) (i : Nat) : List Nat :=
  ((g.project p).flatMap fun (r,j) =>
    if j < i then r.inputs ++ [j] else if j == i then r.inputs else []).eraseDups

/-- Only the reference harness holds every result. The private input
    (including coins) is supplied by party and final round index. -/
def run (g : Protocol I) (supply : Supply I) : Except String History := do
  unless g.valid do throw "input must precede its use"
  let mut h : History := #[]
  for r in g do
    let m := r.eval (supply r.party h.size) (fun i => h[i]?.join)
    h := h.push m
  return h

def results (g : Protocol I) (supply : Supply I) : Except String (List (Option Message)) := do
  let h ← g.run supply
  return g.outputs.map fun i => h[i]?.join

end Protocol
end Rounds
