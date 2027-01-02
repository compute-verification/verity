module

public import security.Proofs.Unroll

/-! Shorter advice for Core's `unroll`, which takes one bit per reached test.

    `walk` follows a program while evaluating what it can from known values. A test on a known flag
    requires no advice. A `Source` answers the rest. The result is the full word for `Program.unroll`.

    Core checks the decisions against the trace in `Program.execute_of_unroll`. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Program
variable {A : Nat → Type} {V σ : Type} {n : Nat}

/-- What the walk has met. Wires are numbered as in Core's circuit. An initial wire has no gate. -/
structure Seen (A : Nat → Type) (V : Type) where
  known : Array (Option V)
  gates : Array (Option (Σ n, A n × (Fin n → Nat)))
  answers : List Bool := []

/-- Given what was met, the tested wire and its value if known, answer the test. -/
abbrev Source (A : Nat → Type) (V σ : Type) := Seen A V → Nat → Option Bool → σ → Option (Bool × σ)

abbrev Walk (A : Nat → Type) (V σ : Type) := StateT (Seen A V × σ) Option

/-- `known` gives a gate's value from the operands whose values are known. -/
def walkGate {a : Nat} (known : ∀ {k}, A k → (Fin k → Option V) → Option V) (op : Node A a) (w : Fin a → Nat) :
    Walk A V σ Nat := fun (h, s) =>
  match op with
  | .input _ => none
  | .gate g =>
    let v := known g fun i => h.known.getD (w i) none
    some (h.known.size, ({ h with known := h.known.push v, gates := h.gates.push (some ⟨_, g, w⟩) }, s))
  | .output => some (w 0, (h, s))

def walkRecord {m : Nat} {K : Type} : Binding m K → (Fin m → Nat) → Walk A V σ (Thunk (K → Nat))
  | .record _, _ => fun s => some (Thunk.mk fun _ => Empty.elim, s)

def walkBranch [BooleanValue V] (next : Source A V σ) {O : Type} (i : Nat)
    (yes no : Unit → Walk A V σ (O → Nat)) : Walk A V σ (O → Nat) := fun (h, s) =>
  match next h i ((h.known.getD i none).bind BooleanValue.read?) s with
  | some (b, s) => (if b then yes () else no ()) ({ h with answers := b :: h.answers }, s)
  | none => none

def Seen.start (pub : Fin n → Option V) : Seen A V := ⟨Array.ofFn pub, Array.replicate n none, []⟩
def Seen.word {T : Type} : Option (T × (Seen A V × σ)) → Option (Word × σ)
  | some (_, (h, s)) => some (h.answers.reverse, s)
  | none => none

def walk [BooleanValue V] (known : ∀ {k}, A k → (Fin k → Option V) → Option V) (next : Source A V σ)
    (p : Program A n) (pub : Fin n → Option V) (s : σ) : Option (Word × σ) :=
  Seen.word (p.foldActions (walkGate known) walkRecord (fun _ => walkBranch next) Fin.val (Seen.start pub, s))

/-- Read one bit for each test that is not already known. -/
def fromBits : Source A V Word := fun _ _ known a =>
  match known, a with
  | some b, a => some (b, a)
  | none, b :: a => some (b, a)
  | none, [] => none

/-- Follow a full word and collect the bits that were not known. Refuse a word that contradicts one. -/
def toBits : Source A V (Word × Word) := fun _ _ known (a, kept) =>
  match a, known with
  | b :: a, some b' => if b = b' then some (b, (a, kept)) else none
  | b :: a, none => some (b, (a, b :: kept))
  | [], _ => none

section
variable [BooleanValue V] (known : ∀ {k}, A k → (Fin k → Option V) → Option V)

/-- Refuse leftover bits. -/
def lengthened : Option (Word × Word) → Option Word
  | some (full, []) => some full
  | _ => none
def shortened : Option (Word × (Word × Word)) → Option Word
  | some (_, ([], kept)) => some kept.reverse
  | _ => none

def lengthen (p : Program A n) (pub : Fin n → Option V) (a : Word) : Option Word :=
  lengthened (walk known fromBits p pub a)
def shorten (p : Program A n) (pub : Fin n → Option V) (full : Word) : Option Word :=
  shortened (walk known toBits p pub (full, []))

end
end Verity.Serving
