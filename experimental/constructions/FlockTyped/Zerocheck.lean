module

public import constructions.FlockTyped.TableRounds

/-! Flock's zerocheck, over the coins E and the sent numbers A, which are E in the clear and affine forms in the pads when
masked. The honest prover's rounds run on two tables a, b of 2^n entries, the lowest bit first, against the equality
weights of the outer point x: the claim is Σ_j eq(x, j)·a(j)·b(j), and after n rounds it is a·b at the coins. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E A : Type} [Add A] [HMul A E A] {n m : Nat}

/-- The zerocheck's point on address bits 6 to m - 1: seven fixed coordinates, then coins. -/
def outerPoint (pinned : Fin 7 → E) (coins : Fin (m - 13) → E) : Fin (m - 6) → E :=
  fun i => if h : i.val < 7 then pinned ⟨i.val, h⟩ else coins ⟨i.val - 7, by omega⟩

/-- The skip round: a·b + c vanishes on the 64 skip nodes, so its values and c's at 64 other nodes give a·b at z. -/
def skipRound (dot : (Fin 64 → E) → (Fin 64 → A) → A) (vanishing other : Fin 64 → E) (ab c : Fin 64 → A) : A :=
  dot vanishing (fun i => ab i + c i) + dot other c

/-- One round at coordinate x: g holds the round polynomial, without its equality factor, at 1 and at infinity.
Its value at 0 follows from the claim, and the next claim is its value at r. -/
def zerocheckRound [Add E] [Mul E] [OfNat E 1] [Inv E] (x : E) (claim : A) (g : A × A) (r : E) : A :=
  let g₀ := (claim + g.1 * x) * (1 + x)⁻¹
  g₀ * (1 + r) + g.1 * r + g.2 * (r * (1 + r))

/-- The claim after the rounds with messages g at the coins r. -/
def zerocheckRounds [Add E] [Mul E] [OfNat E 1] [Inv E]
    (x : Fin n → E) (claim : A) (g : Fin n → A × A) (r : Fin n → E) : A := moveRounds zerocheckRound x claim g r

section honest
variable [Add E] [Mul E] [Zero E] [OfNat E 1]

/-- Fold the lowest bit of a table at the coin r: entries 2i and 2i + 1 become entry i. -/
def halveLow (r : E) (v : Nat → E) : Nat → E := fun i =>
  let low := v (2 * i)
  low + r * (v (2 * i + 1) + low)

/-- A table folded at n coins, the lowest bit first. -/
def foldLow (n : Nat) (r : Fin n → E) (v : Nat → E) : Nat → E := foldRounds (fun _ => halveLow) n r v

/-- A round's message on tables of 2h entries, against the weights e of the coordinates after it: the round polynomial
without its equality factor, at 1 and at infinity. -/
def zerocheckMessage (h : Nat) (e a b : Nat → E) : E × E :=
  (sum h fun i => e i * (a (2 * i + 1) * b (2 * i + 1)),
    sum h fun i => e i * ((a (2 * i) + a (2 * i + 1)) * (b (2 * i) + b (2 * i + 1))))

/-- The zerocheck's message with n rounds left after it, at their coordinates x. -/
abbrev zerocheckMessageAt (n : Nat) (x : Fin n → E) : (Nat → E) → (Nat → E) → E × E :=
  zerocheckMessage (2 ^ n) (entryMod (eqTable x))

/-- The messages of n rounds at the outer point x and the coins r. -/
def zerocheckMessages (n : Nat) (x r : Fin n → E) (a b : Nat → E) : Fin n → E × E :=
  sentRounds (fun _ => halveLow) zerocheckMessageAt n x r a b

/-- The two rows sent before the verifier releases z. -/
def skipRows (hats : E → Memo E × Memo E × Memo E) (nodes : Fin 64 → E) (x : Fin n → E) :
    Vector (E × E) 64 :=
  let eq := eqTable x
  let weighted (f : Nat → E) := sum (2 ^ n) fun j => entryMod eq j * f j
  Vector.ofFn fun i : Fin 64 =>
    let (a, b, c) := hats (nodes i)
    (weighted fun j => a.fn j * b.fn j, weighted c.fn)

/-- **The zerocheck** from the trace's three tables extended over the skip index: `hats y` is their extensions at the
point y, 2^n entries each. The rows are the skip round's two messages at the nodes; the rounds run on a and b, the
extensions at z, at the coins ρ. Its useful value is a and b at the coins; its response the rows, the round messages
and those two values. -/
def zerocheckFrom (hats : E → Memo E × Memo E × Memo E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E) (ρ : Fin n → E) :
    (E × E) × (((Fin 64 → E) × (Fin 64 → E)) × (Fin n → E × E) × (E × E)) :=
  let x := entry (Vector.ofFn x)
  let ρ := entry (Vector.ofFn ρ)
  let rows := skipRows hats nodes x
  let (a, b, _) := hats z
  let (sent, a, b) := runRounds (fun _ => halveLow) zerocheckMessageAt (2 ^ ·) n x ρ a b
  let ends := (a.fn 0, b.fn 0)
  (ends, ((entry (Vector.ofFn fun i => (rows[i]).1), entry (Vector.ofFn fun i => (rows[i]).2)),
    entry sent, ends))

/-- The zerocheck on extensions a, b, c is `foldLow` and `zerocheckMessages`, its tables apart. -/
theorem zerocheckFrom_eq (hats : E → Memo E × Memo E × Memo E) (a b c : E → Nat → E) (hatA : ∀ y, (hats y).1.fn = a y)
    (hatB : ∀ y, (hats y).2.1.fn = b y) (hatC : ∀ y, (hats y).2.2.fn = c y) (nodes : Fin 64 → E) (x : Fin n → E) (z : E)
    (ρ : Fin n → E) : zerocheckFrom hats nodes x z ρ =
      ((foldLow n ρ (a z) 0, foldLow n ρ (b z) 0),
        ((fun i => sum (2 ^ n) fun j => eqAt x j * (a (nodes i) j * b (nodes i) j),
            fun i => sum (2 ^ n) fun j => eqAt x j * c (nodes i) j),
          zerocheckMessages n x ρ (a z) (b z), (foldLow n ρ (a z) 0, foldLow n ρ (b z) 0))) := by
  obtain ⟨sent, left, right⟩ := runRounds_eq (fun _ => halveLow) zerocheckMessageAt (2 ^ ·) n x ρ (hats z).1 (hats z).2.1
  simp only [hatA, hatB] at sent left right
  simp only [zerocheckFrom, skipRows, entry_ofFn, entryMod_eqTable, Fin.getElem_fin, Vector.getElem_ofFn, hatA, hatB, hatC, sent, left,
    right]
  rfl

/-- The zerocheck of three tables az, bz, cz on the addresses s + 64·j, extended over the skip index at a point y by the
weights `weights y`. -/
def zerocheckTables (weights : E → Fin 64 → E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E) (ρ : Fin n → E)
    (az bz cz : Nat → E) : (E × E) × (((Fin 64 → E) × (Fin 64 → E)) × (Fin n → E × E) × (E × E)) :=
  let hat (t : Nat → E) (y : E) : Memo E := memo (2 ^ n) fun j => dot (weights y) fun s => t (s + 64 * j)
  zerocheckFrom (fun y => (hat az y, hat bz y, hat cz y)) nodes x z ρ

theorem zerocheckTables_eq (weights : E → Fin 64 → E) (nodes : Fin 64 → E) (x : Fin n → E) (z : E) (ρ : Fin n → E)
    (az bz cz : Nat → E) : zerocheckTables weights nodes x z ρ az bz cz =
      let hat (t : Nat → E) (y : E) (j : Nat) : E := dot (weights y) fun s => t (s + 64 * j)
      let ends := (foldLow n ρ (hat az z) 0, foldLow n ρ (hat bz z) 0)
      (ends, ((fun i => sum (2 ^ n) fun j => eqAt x j * (hat az (nodes i) j * hat bz (nodes i) j),
        fun i => sum (2 ^ n) fun j => eqAt x j * hat cz (nodes i) j), zerocheckMessages n x ρ (hat az z) (hat bz z), ends)) := by
  let hat (t : Nat → E) (y : E) (j : Nat) : E := dot (weights y) fun s => t (s + 64 * j)
  unfold zerocheckTables
  dsimp only
  rw [zerocheckFrom_eq _ (hat az) (hat bz) (hat cz) (fun y => ?_) (fun y => ?_) (fun y => ?_)]
  · exact memo_fn _ (hat az y)
  · exact memo_fn _ (hat bz y)
  · exact memo_fn _ (hat cz y)

end honest

end Constructions.FlockTyped

/-! ## The zerocheck phase

The tables are A·z, B·z and z, as numbers, on the table's addresses s + 64·j, s the skip index. The outer point is the
seven fixed coordinates, then the drawn ones. Coordinate i of both points is address bit 6 + i, and the claims' points
are the outer point and the round coins in order. The check's last equation, claim = a·b, is a product of two sent
numbers. -/
namespace Constructions.FlockTyped

/-- The skip domain's data over E: the 64 nodes beside the 64 skip points, and the two rows the skip round reads at
the coin z, `vanishing z` on a·b + c and `other z` on c. Its facts are `SkipFacts`. -/
structure SkipDomain (E : Type) where
  (nodes : Fin 64 → E)
  (vanishing other : E → Fin 64 → E)

section phase
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]

/-- Bits as numbers. -/
def ones (x : Nat → Bool) : Nat → E := fun a => if x a then 1 else 0

/-! The tables' extensions read their bits a byte at a time. -/

/-- Byte b of a sequence of bits, bit 8b + k its bit k. -/
def byteOf (x : Nat → Bool) (b : Nat) : Fin 256 :=
  Fin.ofNat 256 (Fin.foldl 8 (fun acc k => acc + if x (8 * b + k.val) then 2 ^ k.val else 0) 0)

/-- Eight tables of 256, one a byte: at 256j + b, the sum of the weights w(8j + k) at b's bits k. -/
def skipTable (w : Vector E 64) : Vector E (8 * 256) := Vector.ofFn fun i =>
  Fin.foldl 8 (fun acc k => if (i.val % 256).testBit k.val then acc + w[8 * (i.val / 256) + k.val] else acc) 0

/-- Σ_s w(s)·(bit s + 64j of a table), from w's `skipTable` and the table's bytes. -/
def skipSum (tables : Vector E (8 * 256)) (bytes : Nat → Fin 256) (j : Nat) : E :=
  Fin.foldl 8 (fun acc k => acc + tables[256 * k.val + (bytes (8 * j + k.val)).val]) 0

/-- The parity of the bits of x that a row lists. -/
def rowParity {k : Nat} (row : List (Fin k)) (x : Fin k → Bool) : Bool := row.foldl (fun acc j => acc ^^ x j) false

/-- The bytes of M·z, block by block, M a matrix by its rows and z by its bits in order. -/
def productBytes (S : Constraints) (rows : Fin (2^S.kLog) → List (Fin (2^S.kLog))) (z : Memo Bool) : Memo (Fin 256) :=
  let rows := Vector.ofFn rows
  let product := memo (2^S.m) (bit (S := S) fun o i => rowParity rows[i] (z.fin2 o))
  memo (8 * 2^(S.m - 6)) (byteOf product.fn)

/-- A row of 64 coins against 64 sent numbers. -/
def rowDot {A : Type} [Add A] [HMul A E A] [Zero A] (u : Fin 64 → E) (v : Fin 64 → A) : A :=
  dot v fun s => if h : s < 64 then u ⟨s, h⟩ else 0

/-- Extend all three Boolean tables over the skip coordinate. -/
def products (S : Constraints) (z : Table S) : Memo (Fin 256) × Memo (Fin 256) × Memo (Fin 256) :=
  let bits := memo (2^S.m) (bit z)
  let az := productBytes S S.rowsA bits
  let bz := productBytes S S.rowsB bits
  let cz := memo (8 * 2^(S.m - 6)) (byteOf bits.fn)
  (az,bz,cz)

def evaluateRows (S : Constraints) (bytes : Memo (Fin 256) × Memo (Fin 256) × Memo (Fin 256))
    (weights : Vector E 64) : Memo E × Memo E × Memo E :=
  let tables := skipTable weights
  let applyWeights := fun (t : Memo (Fin 256)) => memo (2^(S.m - 6)) (skipSum tables t.fn)
  (applyWeights bytes.1,applyWeights bytes.2.1,applyWeights bytes.2.2)

/-- **The zerocheck phase.** It binds address bit 6 first, as the deployed verifier does. Its useful value is A·z and
B·z at (z, ρ) and z at (z, outer); its response is the skip round's two rows, the rounds' messages, and a and b. -/
def zerocheck (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (S : Constraints) (z : Table S)
    (c : ZerocheckCoins E S) : Evaluations E E S × ZerocheckResponse E S :=
  let x := outerPoint pinned c.outer
  let bytes := products S z
  let hats y := evaluateRows S bytes (Vector.ofFn (lagrange y))
  let t := zerocheckFrom hats skip.nodes x c.z c.ρ
  (⟨c.z, c.ρ, x, t.1.1, t.1.2, rowDot (skip.other c.z) t.2.1.2⟩, ⟨t.2.1.1, t.2.1.2, t.2.2.1, t.1.1, t.1.2⟩)

/-- **The zerocheck's check**: the evaluations the response leaves, and the one equation, the last claim = a·b,
a product of two sent numbers. -/
def checkZerocheck (skip : SkipDomain E) (pinned : Fin 7 → E) {A : Type} [Sent E A] (S : Constraints)
    (m : ZerocheckResponse A S) (c : ZerocheckCoins E S) : Evaluations E A S × Product A :=
  letI : Zero A := ⟨Sent.zero E⟩
  let x := outerPoint pinned c.outer
  let claim := zerocheckRounds x (skipRound rowDot (skip.vanishing c.z) (skip.other c.z) m.rowAB m.rowC) m.rounds c.ρ
  (⟨c.z, c.ρ, x, m.a, m.b, rowDot (skip.other c.z) m.rowC⟩, ⟨claim, m.a, m.b⟩)

end phase

end Constructions.FlockTyped
