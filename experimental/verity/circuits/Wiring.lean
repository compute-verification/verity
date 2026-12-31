module

public import verity.circuits.ProgramCode

@[expose] public section

/- A typed wire section for a known interface. All natural numbers and
   index programs use the existing, independently decodable Core formats.
   Decoding yields a function between indices, with no change to Program. -/
set_option autoImplicit false
namespace Verity.Program.Wiring
open Verity.Program (Word BitOp Body Description number)
open Verity.Program.Description (parseNumber parseNumber_number)
universe u v w

abbrev Reader (A : Type u) := Word → Option (A × Word)

-- Prefix correctness is the induction invariant for composing sections.
def Represents {A : Type u} (read : Reader A) (bits : Word) (x : A) : Prop :=
  ∀ rest, read (bits ++ rest) = some (x,rest)

def decode {A : Type u} (read : Reader A) (bits : Word) : Option A :=
  match read bits with
  | some (a, []) => some a
  | _ => none

theorem Represents.decode_eq {A : Type u} {r : Reader A} {b : Word} {a : A}
    (h : Represents r b a) : decode r b = some a := by
  have e := h []
  rw [List.append_nil] at e
  simp [decode,e]

section
variable {A : Type u} {B : Type v} {C : Type w}

def both (f : A → B → C) (r : Reader A) (s : Reader B) : Reader C := fun bits =>
  match r bits with
  | none => none
  | some (a,t) => match s t with
    | none => none
    | some (b,z) => some (f a b,z)

theorem Represents.both {r : Reader A} {s : Reader B} {x y : Word} {a : A} {b : B}
    (h : Represents r x a) (k : Represents s y b) (f : A → B → C) :
    Represents (Wiring.both f r s) (x ++ y) (f a b) := by
  intro t
  simp only [Wiring.both, List.append_assoc, h _, k _]

def fixed (a : A) : Reader A := fun bits => some (a,bits)

theorem fixed_ok (a : A) : Represents (fixed a) [] a := fun _ => rfl
theorem number_ok (i : Nat) : Represents parseNumber (number i) i :=
  parseNumber_number i

end

-- A literal section is total even for an empty domain. The type carries
-- both arities. Every source is checked before a function is returned.
def explicit {m : Nat} : {n : Nat} → (Fin n → Fin m) → Word
  | 0, _ => []
  | _+1, f => number (f 0).val ++ explicit (fun i => f i.succ)

def literal (m : Nat) : (n : Nat) → Reader (Fin n → Fin m)
  | 0 => fixed Fin.elim0
  | n+1 => fun bits => do
    let (a,t) ← parseNumber bits
    if h : a < m then
      let (g,z) ← literal m n t
      return ((fun i => match i with
        | ⟨0,_⟩ => ⟨a,h⟩
        | ⟨j+1,b⟩ => g ⟨j,Nat.lt_of_succ_lt_succ b⟩), z)
    else none

theorem literal_ok {m n : Nat} (f : Fin n → Fin m) :
    Represents (literal m n) (explicit f) f := by
  induction n with
  | zero =>
    have e : f = Fin.elim0 := by funext i; exact Fin.elim0 i
    subst f
    exact fixed_ok _
  | succ n ih =>
    intro t
    simp [literal, explicit, parseNumber_number, ih (fun i => f i.succ) t]
    funext i
    cases i using Fin.cases <;> rfl

def width (n : Nat) := if n ≤ 1 then 0 else 1 + Nat.log2 (n-1)
def address (n i : Nat) : Word := (List.range (width n)).map i.testBit
def value (xs : Word) : Nat := xs.foldr (fun b v => 2*v + b.toNat) 0

def lookup {m n : Nat} (p : Verity.Program BitOp 2) (i : Fin n) : Option (Fin m) := do
  let some ⟨_,h⟩ := Verity.Program.closed BitOp.eval p (fun j => j == 1) (address n i.val) | none
  let bs := h.sent
  guard (bs.length == width m)
  let j := value bs
  if hj : j < m then some ⟨j,hj⟩ else none

-- For repeated queries, evaluate just one axis once. A failed lookup
-- rejects the table. This vector is a runtime cache, never a wire value.
def tabulate {k : Nat} {B : Type} (f : Fin k → Option B) : Option (Fin k → B) :=
  let v := Vector.ofFn f
  if ok : ∀ i : Fin k, v[i.val].isSome then
    some (fun i => v[i.val].get (ok i))
  else none

theorem tabulate_iff {k : Nat} {B : Type} (f : Fin k → Option B) (g : Fin k → B) :
    tabulate f = some g ↔ ∀ i, f i = some (g i) := by
  unfold tabulate
  dsimp
  split
  · rename_i ok
    constructor
    · intro h
      cases Option.some.inj h
      intro i
      simp
    · intro h
      apply congrArg some
      funext i
      apply Option.get_of_eq_some
      simpa using h i
  · rename_i h
    constructor
    · intro bad
      contradiction
    · intro all
      exact (h (fun i => by simp [all i])).elim

/-- A false bit introduces explicit references. A true bit introduces a
    self-contained index program. Check all entries on the chosen axis. -/
def read (n m : Nat) : Reader (Fin n → Fin m)
  | [] => none
  | false :: bits => literal m n bits
  | true :: bits => do
    let (d,t) ← Description.parse bits
    let some p := d.link | none
    let f ← tabulate (lookup (m := m) (n := n) p)
    return (f,t)

theorem explicit_ok {n m : Nat} (f : Fin n → Fin m) :
    Represents (read n m) (false :: explicit f) f := by
  intro t
  exact literal_ok f t

theorem program_ok {n m : Nat} {d : Description} {p : Verity.Program BitOp 2}
    (linked : d.link = some p) {f : Fin n → Fin m}
    (h : ∀ i, lookup p i = some (f i)) :
    Represents (read n m) (true :: d.encode) f := by
  intro t
  simp [read, Description.parse_encode, linked, (tabulate_iff _ _).mpr h]

variable {n m : Nat}

/-- Use a checked compact section when it fits. Bound the number of literal
    entries before enumerating a large domain. The budget is in bits. -/
def write (f : Fin n → Fin m) (budget : Nat)
    (hint : Option {s : Word // Represents (read n m) s f} := none) : Option Word :=
  if let some c := hint.filter (fun c => c.val.length ≤ budget) then some c.val
  else if n < budget then
    let s := false :: explicit f
    if s.length ≤ budget then some s else none
  else none

theorem write_ok (f : Fin n → Fin m) (budget : Nat) (hint) {s : Word}
    (ok : write f budget hint = some s) :
    s.length ≤ budget ∧ Represents (read n m) s f := by
  have fallback (h : write f budget none = some s) :
      s.length ≤ budget ∧ Represents (read n m) s f := by
    simp only [write, Option.filter_none] at h
    split at h
    · split at h
      · cases h
        exact ⟨by assumption, explicit_ok f⟩
      · contradiction
    · contradiction
  cases hint with
  | none => exact fallback ok
  | some c =>
    by_cases h : c.val.length ≤ budget
    · simp [write,Option.filter,h] at ok
      exact ok ▸ And.intro h c.property
    · apply fallback
      simpa [write, Option.filter, h] using ok

/-- Contiguous bundles in wire order. A source need not be unique or
    aligned. A decoded address program supplies only the varying axis. -/
structure Blocks where
  width : Nat
  starts : Array Nat
  positive : 0 < width

namespace Blocks

def wires (b : Blocks) : Family Nat :=
  ⟨b.starts.size * b.width, fun i =>
    have h := (Nat.div_lt_iff_lt_mul b.positive).mpr i.isLt
    b.starts[i.val / b.width]'h + i.val % b.width⟩

/-- Check one endpoint per block, independently of the number of wires. -/
def fits (b : Blocks) (limit : Nat) : Prop :=
  ∀ j : Fin b.starts.size, b.starts[j] + b.width ≤ limit

instance (b : Blocks) (limit : Nat) : Decidable (b.fits limit) := by
  unfold fits
  infer_instance

theorem bound {b : Blocks} {limit : Nat} (h : b.fits limit) (i : Fin b.wires.count) :
    b.wires.get i < limit := by
  exact Nat.lt_of_lt_of_le (Nat.add_lt_add_left (Nat.mod_lt _ b.positive) _)
    (h ⟨_,(Nat.div_lt_iff_lt_mul b.positive).mpr i.isLt⟩)

/-- Lift an axis map by leaving the trailing coordinates unchanged. -/
def axis (stride : Nat) (pos : 0 < stride) (f : Fin n → Fin m) : Blocks :=
  ⟨stride, Array.ofFn fun i => stride * (f i).val, pos⟩

private theorem family_eq {a b : Family Nat} (size : a.count = b.count)
    (same : ∀ i j, i.val = j.val → a.get i = b.get j) : a = b := by
  rcases a with ⟨_,f⟩
  rcases b with ⟨_,g⟩
  cases size
  exact congrArg _ (funext fun i => same i i rfl)

theorem axis_wires (stride : Nat) (pos : 0 < stride) (f : Fin n → Fin m) :
    (axis stride pos f).wires =
      ⟨n * stride, fun i =>
        stride * (f ⟨i.val / stride, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩).val +
          i.val % stride⟩ := by
  apply family_eq
  · simp [axis, wires]
  · intro i j eq
    simp [axis, wires, eq]

def identity (n : Nat) (pos : 0 < n) : Blocks := ⟨n, #[0], pos⟩

theorem identity_wires (n : Nat) (pos : 0 < n) :
    (identity n pos).wires = ⟨n, Fin.val⟩ := by
  apply family_eq
  · simp [identity, wires]
  · intro i j eq
    simp [wires, identity, eq, Nat.mod_eq_of_lt j.isLt]

end Blocks

end Verity.Program.Wiring
