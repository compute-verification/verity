module

public import verity.protocols.Message
public import constructions.FlockTyped.Memo

/-! Flock's constraints, the table, and the values Flock's phases pass to one another: claims, messages, coins. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- x, then the values of v. A plain match: compiled, `Fin.cases` at an index evaluates its values at every index
below, so a nest of them doubles its time at each value. -/
def prepend {X : Type} {n : Nat} (x : X) (v : Fin n → X) : Fin (n + 1) → X
  | ⟨0, _⟩ => x
  | ⟨i + 1, h⟩ => v ⟨i, Nat.lt_of_succ_lt_succ h⟩

/-- A public region of every block: the in-block positions whose address bits off `free` are `fixed`'s, the i-th of
    them the one whose bit `free[t]` is bit t of i; one sequence of bits per block. The free bits are distinct and at
    most 24, the link points' coordinates for them. -/
structure Region (kLog blocksLog : Nat) where
  (free : List (Fin kLog))
  (fixed : Nat)
  (bits : Fin (2^blocksLog) → Fin (2^free.length) → Bool)
  (distinct : free.Nodup)
  (few : free.length ≤ 24)

/-- In-block address bit j of a region's i-th position. -/
def Region.bitAt {kLog blocksLog : Nat} (R : Region kLog blocksLog) (i : Nat) (j : Fin kLog) : Bool :=
  if j ∈ R.free then i.testBit (R.free.idxOf j) else R.fixed.testBit j.val

/-- In-block address c is the region's i-th position. -/
def Region.At {kLog blocksLog : Nat} (R : Region kLog blocksLog) (c : Fin (2^kLog)) (i : Fin (2^R.free.length)) : Prop :=
  ∀ j : Fin kLog, c.val.testBit j.val = R.bitAt i.val j

/-- A block-diagonal R1CS over GF(2): 2^blocksLog blocks of 2^kLog bits, each with the same A and B and a
    pinned one, and the public regions. A block holds at least the 64 bits of the skip index. A row of A or B is the
    list of its columns; a column listed twice cancels. -/
structure Constraints where
  (kLog blocksLog : Nat)
  (six : 6 ≤ kLog)
  (rowsA rowsB : Fin (2^kLog) → List (Fin (2^kLog)))
  (pin : Fin (2^kLog))
  (regions : List (Region kLog blocksLog))

/-- The bit a row has at column j: whether it lists j an odd number of times. -/
def rowBit {n : Nat} (row : List (Fin n)) (j : Fin n) : Bool := row.count j % 2 == 1

/-- A region of whole words: address bits 0 to 6 are free, so each region position's packed word lies in the region
    whole, and a link claim's slices read only region bits. -/
def Region.WholeWord {kLog blocksLog : Nat} (R : Region kLog blocksLog) : Prop := ∀ j : Fin kLog, j.val < 7 → j ∈ R.free

/-- Every region is of whole words. -/
def Constraints.WholeWords (S : Constraints) : Prop := ∀ R ∈ S.regions, R.WholeWord

/-- The matrices A and B, entry by entry. -/
def Constraints.A (S : Constraints) (i j : Fin (2^S.kLog)) : Bool := rowBit (S.rowsA i) j
def Constraints.B (S : Constraints) (i j : Fin (2^S.kLog)) : Bool := rowBit (S.rowsB i) j

/-- log₂ of the table's bits, and the claims a repetition opens: lincheck's, zerocheck's c, two per region. -/
def Constraints.m (S : Constraints) : Nat := S.blocksLog + S.kLog
def Constraints.claims (S : Constraints) : Nat := 2 + 2 * S.regions.length

/-- The table the prover commits: block o, bit i. -/
abbrev Table (S : Constraints) := Fin (2^S.blocksLog) → Fin (2^S.kLog) → Bool

/-- The prover's private input at the constraints: the table, and its random bits, the leaves' salts. The pads are
    `MaskedTape`'s. -/
structure Witness (S : Constraints) where (table : Table S) (tape : List Bool)

/-- M·x over GF(2). -/
def apply {k : Nat} (M : Fin (2^k) → Fin (2^k) → Bool) (x : Fin (2^k) → Bool) (i : Fin (2^k)) : Bool :=
  (List.finRange (2^k)).foldl (fun acc j => acc ^^ (M i j && x j)) false

/-- **The relation**: every block satisfies A·z ∘ B·z = z, its pin is one, and every region holds its bits. -/
def Satisfies (S : Constraints) (z : Table S) : Prop :=
  (∀ o i, (apply S.A (z o) i && apply S.B (z o) i) = z o i) ∧ (∀ o, z o S.pin = true) ∧
    ∀ R ∈ S.regions, ∀ o c i, R.At c i → z o c = R.bits o i

/-- The numbers a phase sends, over the coins E: E itself in Flock, affine forms in the pads when masked. -/
class Sent (E A : Type) extends Add A, HAdd A E A, HMul A E A where
  zero : A

-- A number is Sent to itself, so at the default priority a plain sum on E would be found here, through E's product.
attribute [instance low] Sent.toHAdd Sent.toHMul

instance instSentOfAddOfMulOfOfNatOfNatNat {E : Type} [Add E] [Mul E] [OfNat E 0] : Sent E E := { add := (· + ·), hAdd := (· + ·), hMul := (· * ·), zero := 0 }

/-- Two numbers that must be equal, and that they all are. -/
abbrev Equation (A : Type) := A × A

def Hold {A : Type} (es : List (Equation A)) : Prop := ∀ e ∈ es, e.1 = e.2

/-- That one number is the product of two others. Flock decides it; masked, the product of two forms in the pads is
    no form in them, so masked Flock hands it to the inner proof. -/
structure Product (A : Type) where (claim a b : A)

def Product.Holds {A : Type} [Mul A] (p : Product A) : Prop := p.claim = p.a * p.b

-- Digest: the commitment's digests, which a check hashes and compares and never reads the bits of.
variable (Digest E A : Type)
/-- A claim on the table: its extension, with weights `skip` on the six low address bits and multilinear in
    the others, is `value` at `point`. -/
structure Claim (S : Constraints) where (value : A) (skip : Fin 64 → E) (point : Fin (S.m - 6) → E)

/-- What zerocheck leaves: A·z and B·z are a and b at (z, ρ); z is c at (z, outer). -/
structure Evaluations (S : Constraints) where (z : E) (ρ outer : Fin (S.m - 6) → E) (a b c : A)

/-- What the ring switch leaves for the opening: Σ_y f(y)·basis(y) = total, f the packed table. The basis is a table, or
    what a reader of it holds in its place. -/
structure Batched (S : Constraints) (Basis : Type := Vector E (2^(S.m - 7))) where (total : A) (basis : Basis)

/-- A sumcheck round's quadratic, at one and at infinity; its value at zero follows from the claim. -/
abbrev Quadratic := A × A

structure ZerocheckResponse (S : Constraints) where
  (rowAB rowC : Fin 64 → A)
  (rounds : Fin (S.m - 6) → Quadratic A)
  (a b : A)

structure ZerocheckCoins (S : Constraints) where
  (outer : Fin (S.m - 13) → E)
  (z : E)
  (ρ : Fin (S.m - 6) → E)

structure LincheckResponse (S : Constraints) where
  (rounds : Fin (S.kLog - 6) → Quadratic A)
  (row : Fin 64 → A)

structure LincheckCoins (S : Constraints) where (α β last : E) (rounds : Fin (S.kLog - 6) → E)

structure RingSwitchResponse (S : Constraints) where (slices : Fin S.claims → Fin 128 → A)

structure RingSwitchCoins (S : Constraints) where
  (points : Fin S.claims → Fin 7 → E)
  (batch : Fin S.claims → E)

/-- A number of the opening's field K = E[u]/(u² + u + x⁻¹), c0 + c1·u: the deployed `F256`, two words. -/
structure Wide where (c0 c1 : A)

/-- What the opening says of a round: its polynomial at zero, and its leading coefficient. -/
abbrev Said := Wide A × Wide A

/-- A level of the opening below the last: after each of its lane coins a message; the next level's cap; that table's
    two out-of-domain values, each with its message; and the message of its queries' sum. -/
structure Fold where
  (rounds : List (Said A))
  (cap : List Digest)
  (samples : List (A × Said A))
  (batch : Said A)

/-- The opening's messages: level 0's out-of-domain value and first message, the levels below the last, the last
    level's messages after its lane coins, and the last word. -/
structure OpeningResponse where
  (value : A)
  (first : Said A)
  (folds : List (Fold Digest A))
  (last : List (Said A))
  (word : List A)

/-- A level's query coins, its consistency coins, and the coin that batches their sum. -/
structure QueryCoins where (queries alpha : List E) (batch : E)

/-- A level's coins below the last: its lane coins, the next table's two points with their batching coins, and its
    queries'. -/
structure FoldCoins where
  (rounds : List (Wide E))
  (samples : List (List E × E))
  (query : QueryCoins E)

/-- The opening's coins, in the order they are drawn; the schedule, which m fixes, gives their lengths. -/
structure OpeningCoins where
  (point : List E)
  (batch : E)
  (folds : List (FoldCoins E))
  (rounds : List (Wide E))
  (query : QueryCoins E)

/-- A codeword's entry as sent: 128 bits. -/
abbrev Word := Bits 128

/-- The answers to one level's queries, each its row, its leaf's salt and its Merkle path. -/
structure Queried where (rows : List (List Word)) (salts : List (List Bool)) (paths : List (List Digest))

/-- The openings, level 0 first. Rows are sent as words, in the clear and masked alike. -/
abbrev Openings := List (Queried Digest)

/-- The two link points: a region's free bits read coordinates 0 to 23, the block bits 24 on. -/
abbrev LinkPoints (S : Constraints) := Fin 2 → Fin (24 + S.blocksLog) → E

/-- A repetition's messages. The ring switch's slices are numbers of E, sent in the clear in masked Flock too. -/
structure RepetitionResponse (S : Constraints) where
  (zerocheck : ZerocheckResponse A S)
  (lincheck : LincheckResponse A S)
  (ringSwitch : RingSwitchResponse E S)
  (opening : OpeningResponse Digest A)

structure RepetitionCoins (S : Constraints) where
  (zerocheck : ZerocheckCoins E S)
  (lincheck : LincheckCoins E S)
  (ringSwitch : RingSwitchCoins E S)
  (opening : OpeningCoins E)

/-- A session's messages: the cap (the table's Merkle tree cut at a level, its digests in order), both repetitions',
    then, after the last coin, both openings. -/
structure SessionResponse (S : Constraints) where
  (root : List Digest)
  (first second : RepetitionResponse Digest E A S)
  (openings : Openings Digest × Openings Digest)

structure SessionCoins (S : Constraints) where
  (points : LinkPoints E S)
  (first second : RepetitionCoins E S)

variable {Digest E A}
/-- A public claim as one about sent numbers. -/
def Claim.lift [Sent E A] {S : Constraints} (c : Claim E E S) : Claim E A S := ⟨(Sent.zero E : A) + c.value, c.skip, c.point⟩

/-- zerocheck's claim on c, which the ring switch takes; `lagrange z` is the skip weights at z. -/
def Evaluations.cClaim {S : Constraints} (lagrange : E → Fin 64 → E) (e : Evaluations E A S) : Claim E A S :=
  ⟨e.c, lagrange e.z, e.outer⟩

/-! What makes a claim true of a table. -/
variable {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1]
/-- Bit a of a table, blocks in order; zero past its end. -/
def bit {S : Constraints} (z : Table S) (a : Nat) : Bool :=
  if h : a / 2^S.kLog < 2^S.blocksLog then z ⟨_, h⟩ ⟨a % 2^S.kLog, Nat.mod_lt _ (Nat.two_pow_pos _)⟩ else false

theorem bit_at (S : Constraints) (y : Table S) {o i : Nat} (ho : o < 2 ^ S.blocksLog) (hi : i < 2 ^ S.kLog) :
    bit y (o * 2 ^ S.kLog + i) = y ⟨o, ho⟩ ⟨i, hi⟩ := by
  have div : (o * 2 ^ S.kLog + i) / 2 ^ S.kLog = o := by
    rw [Nat.add_comm, Nat.add_mul_div_right _ _ (Nat.two_pow_pos _), Nat.div_eq_of_lt hi, Nat.zero_add]
  have mod : (o * 2 ^ S.kLog + i) % 2 ^ S.kLog = i := by rw [Nat.add_comm, Nat.add_mul_mod_self_right, Nat.mod_eq_of_lt hi]
  simp [bit, div, mod, ho]

/-- A table's bits in order, tabulated, are the table. -/
theorem memo_bit {S : Constraints} (z : Table S) (n : Nat) : (memo n (bit z)).fin2 = z := by
  rw [memo_fin2]
  funext o j
  rw [Nat.mul_comm]
  exact bit_at S z o.isLt j.isLt

/-- eq(point, u) over a field of characteristic two. -/
def eqAt {n : Nat} (point : Fin n → F) (u : Nat) : F :=
  (List.finRange n).foldl (fun acc j => acc * if u.testBit j.val then point j else 1 + point j) 1

/-- eq(point, u) at every u below 2^n (`eqTable_get`): each coordinate doubles the table, its bit 0's half first. -/
def eqTable : {n : Nat} → (Fin n → F) → Vector F (2^n)
  | 0, _ => #v[1]
  | n + 1, point =>
    let table := eqTable fun j => point j.castSucc
    let one := point (Fin.last n)
    let zero := 1 + one
    (table.map (· * zero) ++ table.map (· * one)).cast (by rw [Nat.pow_succ, Nat.mul_two])

omit [OfNat F 0] in
theorem eqAt_succ {n : Nat} (point : Fin (n + 1) → F) (u : Nat) : eqAt point u =
    eqAt (fun j => point j.castSucc) u * if u.testBit n then point (Fin.last n) else 1 + point (Fin.last n) := by
  simp [eqAt, List.finRange_succ_last, List.foldl_append, List.foldl_map]

omit [OfNat F 0] in
/-- eq reads its point's bits of u only. -/
theorem eqAt_congr {n : Nat} (point : Fin n → F) {u v : Nat} (same : ∀ j < n, u.testBit j = v.testBit j) :
    eqAt point u = eqAt point v := by
  unfold eqAt
  congr 1
  funext acc j
  rw [same j.val j.isLt]

omit [OfNat F 0] in
theorem eqTable_get : ∀ {n : Nat} (point : Fin n → F) (u : Nat) (hu : u < 2^n), (eqTable point)[u] = eqAt point u
  | 0, _, u, hu => by simp [eqTable, eqAt]
  | n + 1, point, u, hu => by
    rw [eqAt_succ]
    simp only [eqTable, Vector.getElem_cast, Vector.getElem_append, Vector.getElem_map, eqTable_get]
    split
    · next h => rw [Nat.testBit_lt_two_pow h]; rfl
    · next h =>
      obtain ⟨v, rfl⟩ := Nat.exists_eq_add_of_le (Nat.le_of_not_lt h)
      have low : v < 2^n := by rw [Nat.pow_succ] at hu; omega
      rw [Nat.testBit_two_pow_add_eq, Nat.testBit_lt_two_pow low]
      exact congrArg (· * _) (eqAt_congr _ fun j hj => by
        rw [Nat.add_sub_cancel_left, Nat.testBit_two_pow_add_gt hj])

omit [OfNat F 0] in
/-- eq at any u, from the table. -/
theorem eqTable_mod {n : Nat} (point : Fin n → F) (u : Nat) :
    (eqTable point)[u % 2^n]'(Nat.mod_lt _ (Nat.two_pow_pos n)) = eqAt point u := by
  rw [eqTable_get]
  exact eqAt_congr point fun j hj => by simp [Nat.testBit_mod_two_pow, hj]

omit [OfNat F 0] in
/-- eq, read from its table. -/
@[simp] theorem entryMod_eqTable {n : Nat} (point : Fin n → F) : entryMod (eqTable point) = eqAt point :=
  funext (eqTable_mod point)

/-- The extension of a sequence of 2^m bits at a claim's weights and point. -/
def extension {m : Nat} (skip : Fin 64 → F) (point : Fin (m - 6) → F) (x : Nat → Bool) : F :=
  (List.range (2^m)).foldl (fun acc a =>
    if x a then acc + skip ⟨a % 64, Nat.mod_lt _ (by decide)⟩ * eqAt point (a / 64) else acc) 0

def Claim.Holds {S : Constraints} (c : Claim F F S) (z : Table S) : Prop :=
  extension (m := S.m) c.skip c.point (bit z) = c.value

def Evaluations.Holds {S : Constraints} (lagrange : F → Fin 64 → F) (e : Evaluations F F S) (z : Table S) : Prop :=
  extension (m := S.m) (lagrange e.z) e.ρ (bit (S := S) fun o => apply S.A (z o)) = e.a ∧
    extension (m := S.m) (lagrange e.z) e.ρ (bit (S := S) fun o => apply S.B (z o)) = e.b ∧ (e.cClaim lagrange).Holds z

/-- `pack` takes 128 bits to one value of F. -/
def Batched.Holds {S : Constraints} (pack : (Fin 128 → Bool) → F) (c : Batched F F S) (z : Table S) : Prop :=
  (List.finRange (2^(S.m - 7))).foldl (fun acc y => acc + pack (fun v => bit z (128 * y.val + v.val)) * c.basis[y]) 0
    = c.total

end Constructions.FlockTyped
