import security.Definitions.Protocols.Circuit
import security.Definitions.Protocols.Commitment

/-! A break as data: two openings of one commitment to different values, or a signature that verifies
    on what its signer did not sign. A hash is the commitment whose opening is its equation. -/
set_option autoImplicit false
namespace Constructions.Break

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

/-- A hash as a commitment: a value opens a digest when it hashes to it. -/
def Hash {α β : Type} (hash : α → β) : β → α → Unit → Prop := fun digest a _ => hash a = digest

/-- **A collision of a hash**: two different inputs with one digest. -/
abbrev HashCollision {α β : Type} (hash : α → β) := Collision (Hash hash)

/-- The collision of `hash` at two different inputs with one digest. -/
def HashCollision.mk {α β : Type} {hash : α → β} (left right : α) (differ : left ≠ right)
    (same : hash left = hash right) : HashCollision hash :=
  ⟨hash right, left, right, (), (), differ, same, rfl⟩

theorem HashCollision.same {α β : Type} {hash : α → β} (c : HashCollision hash) :
    hash c.left = hash c.right :=
  c.opensLeft.trans c.opensRight.symm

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

end Constructions.Break
