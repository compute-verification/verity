import constructions.Common.Commit
import security.Definitions.Protocols.Circuit
import security.Definitions.Protocols.Commitment
import security.Proofs.Finite

/-!
# A break returned, and how often

The one form in which a construction's theorem says "the good conclusion holds, or a commitment, hash
or signature was broken", and the one count of how often the break happens. Every library imports it from `Common`.

A commitment always has collisions, so binding is never assumed: a break stated as "a collision
EXISTS" is true of every real hash and leaves the theorem saying nothing. A break is DATA of this run,
returned by a FINDER built from the prover, and "accepted but wrong" is bounded by how often that
finder succeeds.

* `Collision opens`: one commitment, two different values, each with an opening `opens` accepts;
  `Collision.between`, the finder at two openings, which every finder of two openings is an instance of. A
  hash is the commitment whose opening is its equation (`Hash`, `HashCollision`, `HashCollision.mk`;
  `HashCollision.find`, the finder over two sequences of inputs). On `Commit.lean`'s interface: a collision of a
  `Positional` commitment is one root, one position, two values and their paths (`Positional.Collision`),
  and a forgery of a `Signature` is one that verifies on what was not signed (`Signature.Forgery`).
  The proposed `Collision (hash : α → β)` is the special case; the opening form is taken because most
  constructions commit by a scheme's opening check (a Merkle path), with no function from an opening
  to its commitment to collide. `Forgery verify signed`: a signature that verifies under a key, on a
  message that key's signer did not sign.
* `Finder Run B`: from one run's data, the prover's messages and the coins, the break that data holds,
  or none. A finder over pairs of runs is a finder whose runs are pairs. `Finder.map` composes a
  reduction (a Merkle collision to a hash collision).
* ONE execution: an "or a break" theorem returns `f w = some b`, never `∃ b`.
* COUNT, `Finder.count`: if every accepted run with `bad` makes the finder return some break,
  `hits runs (accepted ∧ bad) ≤ hits runs f.Finds`. `Finder.count_le`: with the finder's success at
  most κ, so is `accepted ∧ bad`. `Finder.charge`: a headline that counted the runs with no break
  gains κ as its error term, named "break returned; bounded by the finder's success κ".
* The finder's success κ is the deployed tree's: `Proofs.Constructions.Finder` makes a finder whose
  breaks are collisions of SHA-512 a `Claims.Finder` and its count `F.Pr H`, the quantity Flock's
  `FindersBelow` bounds.

Core's `Verity.Security.Collision` is fixed to its `Commitment Blind width`, a function of slot,
value and randomness: it is `Collision.ofCore`'s case of this one, and a collision refutes Core's
`Binding` of its opening relation (`Collision.not_binding`). Core's `Binding.count` and
`Binding.declaration` take binding as a hypothesis; a construction uses them on the runs where its
finder returns nothing and charges the rest through `Finder.charge`.
-/
set_option autoImplicit false
namespace Constructions.Common
open Verity

/-- **A collision of a commitment**: one commitment, two different values, each with an opening that
    `opens` accepts. -/
structure Collision {C V P : Type} (opens : C → V → P → Prop) where
  commitment : C
  left : V
  right : V
  leftOpening : P
  rightOpening : P
  differ : left ≠ right
  opensLeft : opens commitment left leftOpening
  opensRight : opens commitment right rightOpening

/-- **The break between two openings** of a commitment c, x by p and y by q: the two as a collision where the
    values differ and both open, or none. -/
def Collision.between {C V P : Type} (opens : C → V → P → Prop) [DecidableEq V] [∀ c v p, Decidable (opens c v p)]
    (c : C) (x : V) (p : P) (y : V) (q : P) : Option (Collision opens) :=
  if h : x ≠ y ∧ opens c x p ∧ opens c y q then some ⟨c, x, y, p, q, h.1, h.2.1, h.2.2⟩ else none

section between
variable {C V P : Type} {opens : C → V → P → Prop} [DecidableEq V] [∀ c v p, Decidable (opens c v p)]
  {c : C} {x y : V} {p q : P}

/-- Two values that differ and both open are a break. -/
theorem Collision.between_isSome (differ : x ≠ y) (left : opens c x p) (right : opens c y q) :
    (between opens c x p y q).isSome = true := by
  simp [between, differ, left, right]

/-- The break between two openings is of those two. -/
theorem Collision.between_mem {b : Collision opens} (found : between opens c x p y q = some b) :
    b.commitment = c ∧ b.left = x ∧ b.leftOpening = p ∧ b.right = y ∧ b.rightOpening = q := by
  unfold between at found
  split at found <;> cases found
  exact ⟨rfl, rfl, rfl, rfl, rfl⟩

end between

/-- A hash as a commitment: a value opens a digest when it hashes to it. -/
def Hash {α β : Type} (hash : α → β) : β → α → Unit → Prop := fun digest a _ => hash a = digest

instance {α β : Type} [DecidableEq β] (hash : α → β) (digest : β) (a : α) (u : Unit) : Decidable (Hash hash digest a u) :=
  inferInstanceAs (Decidable (hash a = digest))

/-- **A collision of a hash**: two different inputs with one digest. -/
abbrev HashCollision {α β : Type} (hash : α → β) := Collision (Hash hash)

/-- The collision of `hash` at two different inputs with one digest. -/
def HashCollision.mk {α β : Type} {hash : α → β} (left right : α) (differ : left ≠ right)
    (same : hash left = hash right) : HashCollision hash :=
  ⟨hash right, left, right, (), (), differ, same, rfl⟩

theorem HashCollision.same {α β : Type} {hash : α → β} (c : HashCollision hash) :
    hash c.left = hash c.right :=
  c.opensLeft.trans c.opensRight.symm

/-- **The break between two inputs**: the two as a collision where they differ and have one digest, or none. -/
def HashCollision.between {α β : Type} [DecidableEq α] [DecidableEq β] (hash : α → β) (x y : α) :
    Option (HashCollision hash) :=
  Collision.between (Hash hash) (hash y) x () y ()

/-- Two inputs that differ and have one digest are a break. -/
theorem HashCollision.between_isSome {α β : Type} [DecidableEq α] [DecidableEq β] {hash : α → β} {x y : α}
    (differ : x ≠ y) (same : hash x = hash y) : (between hash x y).isSome = true :=
  Collision.between_isSome differ same rfl

/-- The break between two inputs is of those two. -/
theorem HashCollision.between_mem {α β : Type} [DecidableEq α] [DecidableEq β] {hash : α → β} {x y : α}
    {c : HashCollision hash} (found : between hash x y = some c) : c.left = x ∧ c.right = y :=
  have h := Collision.between_mem found
  ⟨h.2.1, h.2.2.2.1⟩

/-- **The finder of a hash's break**, on the inputs two parties or two runs hashed: the first of one and of the
    other that differ and have one digest, as a collision, or none. -/
def HashCollision.find {α β : Type} [DecidableEq α] [DecidableEq β] (hash : α → β) (xs ys : List α) :
    Option (HashCollision hash) :=
  xs.findSome? fun x => ys.findSome? fun y => between hash x y

/-- Two inputs, one of each, that differ and have one digest make the finder return a break. -/
theorem HashCollision.find_isSome {α β : Type} [DecidableEq α] [DecidableEq β] {hash : α → β} {xs ys : List α}
    {x y : α} (hx : x ∈ xs) (hy : y ∈ ys) (ne : x ≠ y) (eq : hash x = hash y) : (find hash xs ys).isSome = true :=
  List.findSome?_isSome_iff.mpr ⟨x, hx, List.findSome?_isSome_iff.mpr ⟨y, hy, between_isSome ne eq⟩⟩

/-- The break the finder returns is of an input of each. -/
theorem HashCollision.find_mem {α β : Type} [DecidableEq α] [DecidableEq β] {hash : α → β} {xs ys : List α}
    {c : HashCollision hash} (h : find hash xs ys = some c) : c.left ∈ xs ∧ c.right ∈ ys := by
  obtain ⟨x, hx, inner⟩ := List.exists_of_findSome?_eq_some h
  obtain ⟨y, hy, found⟩ := List.exists_of_findSome?_eq_some inner
  obtain ⟨rfl, rfl⟩ := between_mem found
  exact ⟨hx, hy⟩

/-- **A forgery**: a signature that verifies under a key, on a message the key's signer did not sign. -/
structure Forgery {K M S : Type} (verify : K → M → S → Prop) (signed : K → M → Prop) where
  key : K
  message : M
  signature : S
  verifies : verify key message signature
  unsigned : ¬signed key message

/-- **A finder**: from one run's data (the prover's messages and the coins), the break that data holds,
    or none. A COUNT bounds how often it returns one. -/
abbrev Finder (Run B : Type) := Run → Option B

/-- The finder returns a break on this run. -/
def Finder.Finds {Run B : Type} (f : Finder Run B) (w : Run) : Prop := (f w).isSome = true

/-- The break a finder returns, through a reduction to another break. -/
def Finder.map {Run B B' : Type} (f : Finder Run B) (reduce : B → Option B') : Finder Run B' :=
  fun w => (f w).bind reduce

open Verity Verity.Security in
/-- Core's collision of a commitment at a slot is this one, of the opening `commit slot v r = c` over
    values of every size. -/
def Collision.ofCore {Blind : Type} {width : Nat} {commit : Commitment Blind width} (c : Verity.Security.Collision commit) :
    Collision (fun (x : Nat × Bits width) (v : (n : Nat) × Bits n) (r : Blind) => commit x.1 v.2 r = x.2) :=
  ⟨(c.slot, commit c.slot c.right c.blindRight), ⟨c.size, c.left⟩, ⟨c.size, c.right⟩, c.blindLeft, c.blindRight,
    fun e => c.differ (eq_of_heq (Sigma.mk.inj e).2), c.same, rfl⟩

/-- A collision refutes Core's `Binding` of the opening relation it is a collision of. -/
theorem Collision.not_binding {C V P : Type} {opens : C → V → P → Prop} (c : Collision opens) :
    ¬Verity.Commitment.Binding (fun m v => ∃ p, opens m v p) :=
  fun binding => c.differ (binding c.commitment c.left c.right ⟨_, c.opensLeft⟩ ⟨_, c.opensRight⟩)

/-- **A collision of a positional commitment**, on `Commit.lean`'s interface: one root and one position,
    two different values, each with a path that opens. A tree in a domain or under a seed is the family
    `opens d`, with the domain or seed in the commitment. -/
abbrev Opened {D V P : Type} (opens : D → Nat → Nat → V → P → Bool) :=
  Collision fun (x : D × Nat × Nat) v p => opens x.1 x.2.1 x.2.2 v p = true

/-- A collision of one `Positional` commitment. -/
abbrev Positional.Collision {V P : Type} (pc : Positional V P) := Common.Opened fun (_ : Unit) => pc.opens

/-- **A forgery of a `Signature`**: it verifies on a message the key's signer did not sign. -/
abbrev Signature.Forgery {K M S : Type} (sg : Signature K M S) (signed : K → M → Prop) :=
  Common.Forgery (fun k m s => sg.verify k m s = true) signed

section Count
variable {Run B : Type}

/-- **The bad accepted runs are at most the runs on which the finder succeeds.** COUNT over `runs`. If
    every accepted run with `bad` makes the finder return a break, then `accepted ∧ bad` holds on at
    most as many runs as the finder succeeds on. No assumption. -/
theorem Finder.count (f : Finder Run B) (runs : List Run) (accepted bad : Run → Prop)
    (returns : ∀ w ∈ runs, accepted w → bad w → f.Finds w) :
    hits runs (fun w => accepted w ∧ bad w) ≤ hits runs f.Finds := by
  rw [hits.restrict runs (fun w => accepted w ∧ bad w)]
  exact hits.mono runs fun w ⟨mem, yes, b⟩ => returns w mem yes b

/-- **With a number**: if the finder succeeds on at most κ of the runs, so does `accepted ∧ bad`.
    COUNT; break returned, bounded by the finder's success κ. -/
theorem Finder.count_le (f : Finder Run B) (runs : List Run) (accepted bad : Run → Prop) {κ : Nat}
    (returns : ∀ w ∈ runs, accepted w → bad w → f.Finds w) (succeeds : hits runs f.Finds ≤ κ) :
    hits runs (fun w => accepted w ∧ bad w) ≤ κ :=
  Nat.le_trans (f.count runs accepted bad returns) succeeds

/-- **A count that excludes a break gains the finder's κ as its error term.** COUNT. Whatever bounds the
    runs of `event` on which the finder returns nothing bounds every run of `event`, plus the runs on
    which it succeeds. -/
theorem Finder.charge (f : Finder Run B) (runs : List Run) (event : Run → Prop) {k κ : Nat}
    (clean : hits runs (fun w => event w ∧ ¬f.Finds w) ≤ k) (succeeds : hits runs f.Finds ≤ κ) :
    hits runs event ≤ k + κ :=
  Nat.le_trans (hits.split runs (b := fun w => event w ∧ ¬f.Finds w) (c := f.Finds)
    fun w yes => (Classical.em (f.Finds w)).elim .inr fun no => .inl ⟨yes, no⟩) (Nat.add_le_add clean succeeds)

/-- A finder through a reduction succeeds at most as often as the finder it reduces. COUNT. -/
theorem Finder.map_le {B' : Type} (f : Finder Run B) (reduce : B → Option B') (runs : List Run) :
    hits runs (f.map reduce).Finds ≤ hits runs f.Finds :=
  hits.mono runs fun w found => by
    simp only [Finder.Finds, Finder.map] at found ⊢
    cases h : f w <;> simp_all

end Count
end Constructions.Common
