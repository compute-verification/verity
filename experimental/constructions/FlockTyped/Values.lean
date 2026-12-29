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

variable (F : Type)

/-- An equality between two values the verifier leaves to the inner proof. Flock leaves none. -/
abbrev Equation := F × F

/-- A check that can refuse, and records the equations it leaves to the inner proof. -/
abbrev Check := StateT (List (Equation F)) Option

/-- A claim on the table: its extension, with weights `skip` on the six low address bits and multilinear in
    the others, is `value` at `point`. -/
structure Claim (S : Statement) where
  value : F
  skip : Fin 64 → F
  point : Fin (S.m - 6) → F

/-- What zerocheck leaves for lincheck: A·z and B·z have the values a and b at one point. -/
structure Images (S : Statement) where
  skip : Fin 64 → F
  point : Fin (S.m - 6) → F
  a : F
  b : F

/-- What the ring switch leaves for the opening: Σ_y f(y)·basis(y) = total, f the packed table. -/
structure Batched (S : Statement) where
  total : F
  basis : Fin (2^(S.m - 7)) → F

/-- A sumcheck round's quadratic, at one and at infinity; its value at zero follows from the claim. -/
structure Quadratic where
  one : F
  infinity : F

structure ZerocheckMessages (S : Statement) where
  rowAB : Fin 64 → F
  rowC : Fin 64 → F
  rounds : Fin (S.m - 6) → Quadratic F
  a : F
  b : F

structure ZerocheckCoins (S : Statement) where
  outer : Fin (S.m - 13) → F
  skip : F
  rounds : Fin (S.m - 6) → F

structure LincheckMessages (S : Statement) where
  rounds : Fin (S.kLog - 6) → Quadratic F
  row : Fin 64 → F

structure LincheckCoins (S : Statement) where
  α : F
  β : F
  rounds : Fin (S.kLog - 6) → F
  last : F

structure RingSwitchMessages (S : Statement) where
  slices : Fin S.claims → Fin 128 → F

structure RingSwitchCoins (S : Statement) where
  points : Fin S.claims → Fin 7 → F
  batch : Fin S.claims → F

/-- One level of the opening: its folding rounds, the folded table's root, its out-of-domain values. -/
structure Fold where
  rounds : List (Quadratic F)
  root : Root
  samples : List F

structure OpeningMessages where
  folds : List (Fold F)
  word : List F

/-- The opening's coins; its schedule, which m fixes, gives their lengths. -/
structure OpeningCoins where
  folds : List (List F)
  samples : List (List F)
  queries : List (List F)

/-- The answers to one level's queries: the rows and their Merkle paths. -/
structure Queried where
  rows : List (List F)
  paths : List (List Root)

abbrev Openings := List (Queried F)

/-- The two link points. -/
abbrev LinkPoints (S : Statement) := Fin 2 → Fin S.m → F

structure RepetitionMessages (S : Statement) where
  zerocheck : ZerocheckMessages F S
  lincheck : LincheckMessages F S
  ringSwitch : RingSwitchMessages F S
  opening : OpeningMessages F

structure RepetitionCoins (S : Statement) where
  zerocheck : ZerocheckCoins F S
  lincheck : LincheckCoins F S
  ringSwitch : RingSwitchCoins F S
  opening : OpeningCoins F

/-- A session's messages. Both repetitions' openings come after the last coin, then the inner proof. -/
structure SessionMessages (S : Statement) (Inner : Type) where
  root : Root
  first : RepetitionMessages F S
  second : RepetitionMessages F S
  openings : Openings F × Openings F
  inner : Inner

structure SessionCoins (S : Statement) where
  points : LinkPoints F S
  first : RepetitionCoins F S
  second : RepetitionCoins F S

variable {F} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]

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

def Claim.Holds {S : Statement} (c : Claim F S) (z : Table S) : Prop :=
  extension (m := S.m) c.skip c.point (bit z) = c.value

/-- A·z and B·z, as bit sequences of the table's length. -/
def image {S : Statement} (M : Fin (2^S.kLog) → Fin (2^S.kLog) → Bool) (z : Table S) (a : Nat) : Bool :=
  bit (S := S) (fun o => apply M (z o)) a

def Images.Holds {S : Statement} (c : Images F S) (z : Table S) : Prop :=
  extension (m := S.m) c.skip c.point (image S.A z) = c.a ∧ extension (m := S.m) c.skip c.point (image S.B z) = c.b

/-- `pack` takes 128 bits to one value of F. -/
def Batched.Holds {S : Statement} (pack : (Fin 128 → Bool) → F) (c : Batched F S) (z : Table S) : Prop :=
  (List.finRange (2^(S.m - 7))).foldl (fun acc y => acc + pack (fun v => bit z (128 * y.val + v.val)) * c.basis y) 0
    = c.total

end Constructions.FlockTyped
