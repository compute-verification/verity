module

public import security.Definitions.Complexity
public import security.Definitions.Finite

/-! One read-only cycle. Fix the data before choosing the seed. The
declared functions determine the required receipts at each possible slot. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Reads

variable {H S Y I J : Type} {n m d : Nat}

/-- The slot is named before its challenge. Equal seed and equal earlier
    challenges suffice even if the remaining challenges differ. -/
def Live (E : H × (Fin m → S) → Prop) (a : H × (Fin m → S) → Fin m → Fin n) :=
  ∀ x y, E x → E y → x.1 = y.1 → ∀ j, (∀ i, i < j → x.2 i = y.2 i) → a x j = a y j

/-- The receipt can depend on the current challenge too. These conditions
    constrain output values. A circuit lower bound may grant all inputs at once. -/
def Timely (sent : H × (Fin m → S) → Fin m → Y) :=
  ∀ x y, x.1 = y.1 → ∀ j, (∀ i, i ≤ j → x.2 i = y.2 i) → sent x j = sent y j

/-- Address bits and receipt bits are outputs of the same circuit. -/
def outputs {R : Type} (name : Fin n → Bits d) (a : R → Fin m → Fin n)
    (digest : R → J → Bool) :=
  Complexity.joint (fun x (p : Fin m × Fin d) => name (a x p.1) p.2) digest

/-- A slot counts once if any receipt for it is correct. -/
def covered [DecidableEq Y] (f : Fin m → Fin n → Y) (a : Fin m → Fin n)
    (sent : Fin m → Y) (i : Fin n) : Bool :=
  (List.finRange m).any fun j => decide (a j = i ∧ sent j = f j i)

/-- One point on the storage–work curve. The first input is the seed,
    the second a vector of live challenges. Fix the public wires X, slot
    names and packing of receipt bits. Use policy = fun _ => True for
    unrestricted live slot choices. One b-bit string serves all continuations.
    Success counts k distinct correct slots, which can vary with the draw.
    As usual use a nonempty list of draws and a positive denominator. -/
def WorkBound {Op : Nat → Type} [DecidableEq Y] (eval : ∀ {p}, Op p → Bits p → Bool)
    (ws : List (H × (Fin m → S))) (X : H × (Fin m → S) → I → Bool)
    (name : Fin n → Bits d) (pack : (Fin m → Y) → J → Bool)
    (policy : (H × (Fin m → S) → Fin m → Fin n) → Prop)
    (f : H × (Fin m → S) → Fin m → Fin n → Y) (b k L num den : Nat) : Prop :=
  ∀ a sent w, policy a → Live (fun _ => True) a → Timely sent → w < L →
    Complexity.Prepared eval (fun _ => True) Prod.fst X (outputs name a (pack ∘ sent)) w b →
    den * hits ws (fun x =>
      k ≤ (List.finRange n).countP (covered (f x) (a x) (sent x))) ≤ num * ws.length

end Verity.Transfer.Reads
