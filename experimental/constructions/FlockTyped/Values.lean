import verity.protocols.Message

/-! The statement, the table, and the values Flock's phases pass to one another: claims, messages, coins. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- A public region: in-block positions whose bits are public, one sequence of bits per block. -/
structure Region (kLog blocksLog : Nat) where
  positions : List (Fin (2^kLog))
  bits : Fin (2^blocksLog) → Fin positions.length → Bool

/-- A block-diagonal R1CS over GF(2): 2^blocksLog blocks of 2^kLog bits, each with the same A and B and a
    pinned one, and the public regions. -/
structure Statement where
  kLog : Nat
  blocksLog : Nat
  A : Fin (2^kLog) → Fin (2^kLog) → Bool
  B : Fin (2^kLog) → Fin (2^kLog) → Bool
  pin : Fin (2^kLog)
  regions : List (Region kLog blocksLog)

/-- log₂ of the table's bits. -/
def Statement.m (S : Statement) : Nat := S.blocksLog + S.kLog

/-- The evaluation claims a repetition opens: lincheck's, zerocheck's c, and two per region. -/
def Statement.claims (S : Statement) : Nat := 2 + 2 * S.regions.length

/-- The table the prover commits: block o, bit i. -/
abbrev Table (S : Statement) := Fin (2^S.blocksLog) → Fin (2^S.kLog) → Bool

/-- M·x over GF(2). -/
def apply {k : Nat} (M : Fin (2^k) → Fin (2^k) → Bool) (x : Fin (2^k) → Bool) (i : Fin (2^k)) : Bool :=
  (List.finRange (2^k)).foldl (fun acc j => acc ^^ (M i j && x j)) false

/-- **The relation**: every block satisfies A·z ∘ B·z = z, its pin is one, and every region holds its bits. -/
def Satisfies (S : Statement) (z : Table S) : Prop :=
  (∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i) ∧ (∀ o, z o S.pin = true) ∧
    ∀ R ∈ S.regions, ∀ o j, z o (R.positions.get j) = R.bits o j

/-- A Merkle root: a SHA-512 digest. -/
abbrev Root := Bits 512

/-- The numbers a phase sends, over the coins E: E itself in the clear, affine forms in the pads when masked. -/
class Sent (E A : Type) extends Add A, HAdd A E A, HMul A E A where
  zero : A

instance {E : Type} [Add E] [Mul E] [OfNat E 0] : Sent E E := { add := (· + ·), hAdd := (· + ·), hMul := (· * ·), zero := 0 }

/-- Two numbers that must be equal. -/
abbrev Equation (A : Type) := A × A

def Hold {A : Type} (es : List (Equation A)) : Prop := ∀ e ∈ es, e.1 = e.2

variable (E A : Type)

/-- A claim on the table: its extension, with weights `skip` on the six low address bits and multilinear in
    the others, is `value` at `point`. -/
structure Claim (S : Statement) where
  value : A
  skip : Fin 64 → E
  point : Fin (S.m - 6) → E

/-- What zerocheck leaves: A·z and B·z are a and b at (z, ρ); z is c at (z, outer). -/
structure Evaluations (S : Statement) where
  z : E
  ρ : Fin (S.m - 6) → E
  outer : Fin (S.m - 6) → E
  a : A
  b : A
  c : A

/-- What the ring switch leaves for the opening: Σ_y f(y)·basis(y) = total, f the packed table. -/
structure Batched (S : Statement) where
  total : A
  basis : Fin (2^(S.m - 7)) → E

/-- A sumcheck round's quadratic, at one and at infinity; its value at zero follows from the claim. -/
structure Quadratic where
  one : A
  infinity : A

structure ZerocheckResponse (S : Statement) where
  rowAB : Fin 64 → A
  rowC : Fin 64 → A
  rounds : Fin (S.m - 6) → Quadratic A
  a : A
  b : A

structure ZerocheckCoins (S : Statement) where
  outer : Fin (S.m - 13) → E
  z : E
  ρ : Fin (S.m - 6) → E

structure LincheckResponse (S : Statement) where
  rounds : Fin (S.kLog - 6) → Quadratic A
  row : Fin 64 → A

structure LincheckCoins (S : Statement) where
  α : E
  β : E
  rounds : Fin (S.kLog - 6) → E
  last : E

structure RingSwitchResponse (S : Statement) where
  slices : Fin S.claims → Fin 128 → A

structure RingSwitchCoins (S : Statement) where
  points : Fin S.claims → Fin 7 → E
  batch : Fin S.claims → E

/-- One level of the opening: its folding rounds, the folded table's root, its out-of-domain values. -/
structure Fold where
  rounds : List (Quadratic A)
  root : Root
  samples : List A

structure OpeningResponse where
  folds : List (Fold A)
  word : List A

/-- The opening's coins; its schedule, which m fixes, gives their lengths. -/
structure OpeningCoins where
  folds : List (List E)
  samples : List (List E)
  queries : List (List E)

/-- The answers to one level's queries: the rows and their Merkle paths. -/
structure Queried where
  rows : List (List A)
  paths : List (List Root)

abbrev Openings := List (Queried A)

/-- The two link points. -/
abbrev LinkPoints (S : Statement) := Fin 2 → Fin S.m → E

structure RepetitionResponse (S : Statement) where
  zerocheck : ZerocheckResponse A S
  lincheck : LincheckResponse A S
  ringSwitch : RingSwitchResponse A S
  opening : OpeningResponse A

structure RepetitionCoins (S : Statement) where
  zerocheck : ZerocheckCoins E S
  lincheck : LincheckCoins E S
  ringSwitch : RingSwitchCoins E S
  opening : OpeningCoins E

/-- A session's responses: the root, then both repetitions', then, after the last coin, both openings. -/
structure SessionResponse (S : Statement) where
  root : Root
  first : RepetitionResponse A S
  second : RepetitionResponse A S
  openings : Openings A × Openings A

structure SessionCoins (S : Statement) where
  points : LinkPoints E S
  first : RepetitionCoins E S
  second : RepetitionCoins E S

variable {E A}

/-- A public claim as one about sent numbers. -/
def Claim.lift [Sent E A] {S : Statement} (c : Claim E E S) : Claim E A S := ⟨(Sent.zero E : A) + c.value, c.skip, c.point⟩

/-- zerocheck's claim on c, which the ring switch takes; `lagrange z` is the skip weights at z. -/
def Evaluations.cClaim {S : Statement} (lagrange : E → Fin 64 → E) (e : Evaluations E A S) : Claim E A S :=
  ⟨e.c, lagrange e.z, e.outer⟩

variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]

/-- Bit a of the table, blocks in order; zero past its end. -/
def bit {S : Statement} (z : Table S) (a : Nat) : Bool :=
  if h : a / 2^S.kLog < 2^S.blocksLog then z ⟨_, h⟩ ⟨a % 2^S.kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩ else false

/-- eq(point, u) over a field of characteristic two. -/
def eqAt {n : Nat} (point : Fin n → F) (u : Nat) : F :=
  (List.finRange n).foldl (fun acc j => acc * if u.testBit j.val then point j else 1 + point j) 1

/-- The extension of a bit sequence of length 2^m that a claim reads, at the claim's weights and point. -/
def extension {m : Nat} (skip : Fin 64 → F) (point : Fin (m - 6) → F) (x : Nat → Bool) : F :=
  (List.range (2^m)).foldl (fun acc a =>
    if x a then acc + skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt point (a / 64) else acc) 0

def Claim.Holds {S : Statement} (c : Claim F F S) (z : Table S) : Prop :=
  extension (m := S.m) c.skip c.point (bit z) = c.value

/-- A·z and B·z, as bit sequences of the table's length. -/
def image {S : Statement} (M : Fin (2^S.kLog) → Fin (2^S.kLog) → Bool) (z : Table S) (a : Nat) : Bool :=
  bit (S := S) (fun o => apply M (z o)) a

def Evaluations.Holds {S : Statement} (lagrange : F → Fin 64 → F) (e : Evaluations F F S) (z : Table S) : Prop :=
  extension (m := S.m) (lagrange e.z) e.ρ (image S.A z) = e.a ∧ extension (m := S.m) (lagrange e.z) e.ρ (image S.B z) = e.b ∧
    (e.cClaim lagrange).Holds z

/-- `pack` takes 128 bits to one value of F. -/
def Batched.Holds {S : Statement} (pack : (Fin 128 → Bool) → F) (c : Batched F F S) (z : Table S) : Prop :=
  (List.finRange (2^(S.m - 7))).foldl (fun acc y => acc + pack (fun v => bit z (128 * y.val + v.val)) * c.basis y) 0
    = c.total

end Constructions.FlockTyped
