import verity.protocols.Message

namespace Rounds

abbrev Party := String
abbrev Inputs := Party → Type → Type
abbrev History := Array (Option Message)

/-- A construction declares the private inputs it uses. A request of type
    I p α can be answered by party p with a value of type α. -/
inductive PrivateInput (I : Inputs) (p : Party) : Type → Type 1 where
  | none : PrivateInput I p Unit
  | ask {α} (request : I p α) : PrivateInput I p α
  /-- Inactive rounds can supply padding without querying the provider.
      An unavailable answer to an active request still aborts. -/
  | whenActive {α} (request : I p α) (active : List Message → Bool) :
      PrivateInput I p (Option α)

/-- Each invocation gets one private input and the listed earlier messages.
    Reading a message also releases it, even if the function ignores it. -/
structure Round (I : Inputs) where
  party : Party
  dependencies : List Nat
  {α : Type}
  privateInput : PrivateInput I party α
  function : α → List Message → Option Message
  output : Bool := false

abbrev Protocol (I : Inputs) := List (Round I)

variable {I : Inputs}

def Round.eval (r : Round I) (x : r.α) (read : Nat → Option Message) : Option Message := do
  r.function x (← r.dependencies.mapM read)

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

theorem Round.eval_reindex (r : Round I) (x : r.α) (f : Nat → Nat)
    {before after : Nat → Option Message}
    (h : ∀ i ∈ r.dependencies, after (f i) = before i) :
    (r.reindex f).eval x after = r.eval x before := by
  simp only [eval, reindex, List.mapM_map, r.read_eq (f := after ∘ f) (g := before) h]

namespace Protocol

/-- In an open protocol the first n positions are inputs supplied by its parent. -/
def valid (g : Protocol I) (n := 0) : Bool :=
  g.zipIdx.all fun (r,i) => r.dependencies.all (· < n+i)

def outputs (g : Protocol I) :=
  g.zipIdx.filterMap fun (r,i) => if r.output then some i else none

end Protocol

def source {X : Type} (p : Party) (input : I p X) (f : X → Message) : Protocol I :=
  [⟨p, [], .ask input, fun x _ => some (f x), true⟩]

def verdict (v : Party) (args : List Nat) (f : List Message → Bool) : Round I :=
  ⟨v, args, .none, fun _ xs => some [f xs], true⟩

/-- The first dependency fixes the statement. A malformed statement fails
    before the check runs. The remaining messages are local to the check. -/
def onStatement {S : Type} (select : Message → Option S)
    (check : S → List Message → Bool) : List Message → Bool
  | d :: xs => (select d).any fun s => check s xs
  | [] => false

/-- The public width is checked on every reached request. Freshness is
    a property of the experiment supplying the bits. -/
def challenge (v : Party) (fixed : List Nat) (slot : I v Message × Nat) : Round I :=
  ⟨v, fixed, .ask slot.1, fun bits _ => if bits.length = slot.2 then some bits else none, false⟩

end Rounds
