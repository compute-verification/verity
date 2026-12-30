module

public import verity.runtime.Runtime

/-! Numbered transcripts for the security statements and the comparison
    proofs. The graph runtime has no dependency on this representation. -/

@[expose] public section

namespace Rounds

abbrev History := Array (Option Message)

/-- Each invocation gets one private input and the listed earlier messages.
    Reading a message also releases it, even if the function ignores it. -/
structure Round (I : Inputs) where
  party : Party
  dependencies : List Nat
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → List Message → Option Message
  output : Bool := false

/-- Numbered rounds used to compare a protocol with its reference execution. -/
abbrev RoundList (I : Inputs) := List (Round I)

variable {I : Inputs}

theorem Round.read_eq (r : Round I) {f g : Nat → Option Message}
    (h : ∀ i ∈ r.dependencies, f i = g i) : r.dependencies.mapM f = r.dependencies.mapM g := by
  generalize r.dependencies = l at h ⊢
  induction l with
  | nil => rfl
  | cons a l ih =>
    simp only [List.forall_mem_cons] at h
    rw [List.mapM_cons, List.mapM_cons, h.1, ih h.2]

def Round.reindex (r : Round I) (f : Nat → Nat) : Round I :=
  {r with dependencies := r.dependencies.map f}

namespace RoundList

/-- In an open protocol the first n positions are inputs supplied by its parent. -/
def valid (g : RoundList I) (n := 0) : Bool :=
  g.zipIdx.all fun (r,i) => r.dependencies.all (· < n+i)

def outputs (g : RoundList I) :=
  g.zipIdx.filterMap fun (r,i) => if r.output then some i else none

end RoundList

def source {X : Type} (p : Party) (input : I p X) (f : X → Message) : RoundList I :=
  [⟨p, [], .ask input, fun x _ => some (f x), true⟩]

def verdict (v : Party) (args : List Nat) (f : List Message → Bool) : Round I :=
  ⟨v, args, .none, fun _ xs => some [f xs], true⟩

/-- The public width is checked on every reached request. Freshness is
    a property of the experiment supplying the bits. -/
def challenge (v : Party) (fixed : List Nat) (slot : I v Message × Nat) : Round I :=
  ⟨v, fixed, .ask slot.1, fun bits _ => if bits.length = slot.2 then some bits else none, false⟩

namespace RoundList

/-- Select positions for visibility checks on a numbered transcript. -/
def project (g : RoundList I) (p : Party) :=
  g.zipIdx.filter fun (r,_) => r.party == p

/-- Messages released to p through round i, including earlier local results. -/
def known (g : RoundList I) (p : Party) (i : Nat) : List Nat :=
  ((g.project p).flatMap fun (r,j) =>
    if j < i then r.dependencies ++ [j] else if j == i then r.dependencies else []).eraseDups

end RoundList

variable {m : Type → Type} [Monad m]

def Round.respond (r : Round I) (provide : Provider I m) (xs : List Message) : m (Option Message) :=
  r.privateInput.respond provide r.function xs

def Round.dispatch (r : Round I) (reply : List Message → m (Option Message))
    (read : Nat → Option Message) : m (Option Message) := do
  let some xs := r.dependencies.mapM read | return none
  reply xs

def Round.run (r : Round I) (provide : Provider I m) (read : Nat → Option Message) :=
  r.dispatch (r.respond provide) read

namespace RoundList
def step (reply : Nat → Round I → List Message → m (Option Message))
    (h : History) (r : Round I) : m History := do
  let msg ← r.dispatch (reply h.size r) (fun i => h[i]?.join)
  return h.push msg

variable [MonadExceptOf String m]

/-- A single loop for reference execution and security experiments.
    Only reached rounds can request a reply. -/
def interact (g : RoundList I) (reply : Nat → Round I → List Message → m (Option Message)) :
    m History := do
  unless g.valid do throw "input must precede its use"
  g.foldlM (step reply) #[]

def run (g : RoundList I) (provide : Provider I m) : m History :=
  g.interact fun _ r xs => r.respond provide xs

def results (g : RoundList I) (provide : Provider I m) : m (List (Option Message)) := do
  let h ← g.run provide
  return g.outputs.map fun i => h[i]?.join

end RoundList

end Rounds
