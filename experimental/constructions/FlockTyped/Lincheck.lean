import constructions.FlockTyped.TableRounds
/-! Flock's lincheck. A circuit table c and a witness table z, of 64·2^n entries each, have the claimed inner
product Σ c·z. Each round halves both tables at a coin, and the prover sends two numbers that move the claim
to the halves. After n rounds the claim is about 64 entries, and the prover sends the 64 entries of z.
Coins and the circuit are in E; the verifier holds what the prover sends in A, which is E in the clear and an affine
form in the pads when masked. No theorem here needs the field's laws. -/
set_option autoImplicit false
namespace Constructions.FlockTyped

section tables
variable {E A : Type} [Add E] [Mul E] [Zero E] [Add A] [HMul A E A] [Zero A] {n : Nat}

def sum (h : Nat) (f : Nat → E) : E := (List.range h).foldr (fun i s => f i + s) 0

/-- Fold the top bit of a table of 2h entries at the coin r. -/
def halve (h : Nat) (r : E) (v : Nat → E) : Nat → E := fun i =>
  let low := v i
  low + r * (v (i + h) + low)

/-- A table of b·2^n entries, folded at n coins, the top bit first. -/
def fold (b n : Nat) (r : Fin n → E) (v : Nat → E) : Nat → E := foldRounds (fun n => halve (b * 2 ^ n)) n r v

/-- A round's message on tables of 2h entries: the round polynomial at 1 and at infinity. -/
def message (h : Nat) (c z : Nat → E) : E × E :=
  (sum h fun i => c (i + h) * z (i + h), sum h fun i => (c i + c (i + h)) * (z i + z (i + h)))

/-- The halving of the lincheck's tables with n rounds left after it. -/
abbrev lincheckHalve (n : Nat) : E → (Nat → E) → Nat → E := halve (64 * 2 ^ n)

/-- The lincheck's message with n rounds left after it; its rounds have no public coordinate. -/
abbrev lincheckMessage (n : Nat) (_ : Fin n → Unit) : (Nat → E) → (Nat → E) → E × E := message (64 * 2 ^ n)

/-- The messages of n rounds on tables of 64·2^n entries at the coins r. -/
def messages (n : Nat) (r : Fin n → E) (c z : Nat → E) : Fin n → E × E :=
  sentRounds lincheckHalve lincheckMessage n (fun _ => ()) r c z

/-- A row of 64 against the first 64 entries of a table. -/
def dot (u : Fin 64 → A) (v : Nat → E) : A := (List.finRange 64).foldr (fun s acc => u s * v s.val + acc) 0

/-- **The lincheck.** Its useful value is the folded claim and the folded witness; its response is the round
messages and the folded witness's 64 entries. -/
def lincheckTables (r : Fin n → E) (c z : Nat → E) : (E × (Nat → E)) × ((Fin n → E × E) × (Fin 64 → E)) :=
  let r := entry (Vector.ofFn r)
  let (sent, c, z) := runRounds lincheckHalve lincheckMessage (64 * 2 ^ ·) n (fun _ => ()) r (memo (64 * 2 ^ n) c)
    (memo (64 * 2 ^ n) z)
  let row := entry (Vector.ofFn fun s : Fin 64 => z.fn s.val)
  ((dot row c.fn, z.fn), (entry sent, row))

/-- The lincheck is `fold` and `messages`, its tables apart. -/
theorem lincheckTables_eq (r : Fin n → E) (c z : Nat → E) : lincheckTables r c z =
    ((dot (fun s => fold 64 n r z s.val) (fold 64 n r c), fold 64 n r z),
      (messages n r c z, fun s => fold 64 n r z s.val)) := by
  obtain ⟨sent, left, right⟩ := runRounds_eq lincheckHalve lincheckMessage (64 * 2 ^ ·) n (fun _ => ()) r
    (memo (64 * 2 ^ n) c) (memo (64 * 2 ^ n) z)
  simp only [memo_fn] at sent left right
  simp only [lincheckTables, entry_ofFn, sent, left, right]
  rfl

/-- The claim after a round with message q at the coin r. In characteristic 2, q(0) = claim + q(1). -/
def update (claim : A) (q : A × A) (r : E) : A :=
  let e₀ := claim + q.1
  let e₁ := e₀ + q.1 + q.2
  q.2 * (r * r) + e₁ * r + e₀

/-- The claim after the rounds with messages q at the coins r. -/
def claimAfter (r : Fin n → E) (claim : A) (q : Fin n → A × A) : A := moveRounds (fun _ => update) (fun _ => ()) claim q r

/-- The verifier: the claim through the rounds, and the equation that must hold, that the circuit table folded at
the same coins gives it with the sent entries. Flock decides the equation; masked Flock hands it to the inner proof. -/
def check (r : Fin n → E) (c : Nat → E) (claim : A) (response : (Fin n → A × A) × (Fin 64 → A)) : A × (A × A) :=
  (claimAfter r claim response.1, (dot response.2 (fold 64 n r c), claimAfter r claim response.1))

end tables

/-! ## The lincheck phase

zerocheck leaves a = A·z and b = B·z at (z, ρ). Over the block's columns c, both are one sum against the witness
folded over the blocks at ρ's block coordinates, and with the pin, whose column is one in every block, α·a + b + β
is Σ_c circuit(c)·witness(c), where circuit(c) is Σ_i L_i(z)·eq(ρ's in-block coordinates, i)·(α·A[i, c] + B[i, c]),
plus β at the pin. The rounds fold both tables, the top bit first; the prover then sends the witness's 64 entries, and
the last coin reads them at its skip weights. Since the rounds bind the top bit first, the claim's point is the round
coins reversed, then ρ's block coordinates. -/
section phase
variable {E A : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1]

/-- ρ's coordinates on a column's bits above the six skip bits. -/
def Constraints.inner (S : Constraints) (ρ : Fin (S.m - 6) → E) : Fin (S.kLog - 6) → E :=
  fun j => ρ ⟨j.val, by have := j.isLt; unfold Constraints.m; omega⟩

/-- ρ's coordinates on the block bits. -/
def Constraints.outer (S : Constraints) (ρ : Fin (S.m - 6) → E) : Fin S.blocksLog → E :=
  fun j => ρ ⟨S.kLog - 6 + j.val, by have := j.isLt; have := S.six; unfold Constraints.m; omega⟩

/-- The circuit's table at zerocheck's point (z, ρ), batched by α and β. -/
def lincheckCircuit (lagrange : E → Fin 64 → E) (S : Constraints) (z : E) (ρ : Fin (S.m - 6) → E) (α β : E) :
    Nat → E := fun c =>
  if hc : c < 2 ^ S.kLog then
    sum (2 ^ S.kLog) (fun i => if hi : i < 2 ^ S.kLog then
        lagrange z ⟨i % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ρ) (i / 64) *
          ((if S.A ⟨i, hi⟩ ⟨c, hc⟩ then α else 0) + if S.B ⟨i, hi⟩ ⟨c, hc⟩ then 1 else 0)
      else 0) + if c = S.pin.val then β else 0
  else 0

/-- **The circuit's table folded at the rounds' coins r**, its 64 entries, from the matrices' rows: row i weighs
L_i(z)·eq(ρ's in-block coordinates, i), its entry at column c goes to entry c mod 64 times eq(r reversed, c / 64), and
β goes to the pin's. It is `lincheckCircuit` folded (`foldedRow_eq`). -/
def foldedRow (lagrange : E → Fin 64 → E) (S : Constraints) (z : E) (ρ : Fin (S.m - 6) → E) (α β : E)
    (r : Fin (S.kLog - 6) → E) : Vector E 64 :=
  let skip := Vector.ofFn (lagrange z)
  let rows := eqTable (S.inner ρ)
  let columns := eqTable fun j => r j.rev
  have above : ∀ i : Fin (2 ^ S.kLog), i.val / 64 < 2 ^ (S.kLog - 6) := fun i => by
    rw [Nat.div_lt_iff_lt_mul (by decide), show (64 : Nat) = 2 ^ 6 from rfl, ← Nat.pow_add, Nat.sub_add_cancel S.six]
    exact i.isLt
  let put := fun (w : E) (out : Vector E 64) (c : Fin (2 ^ S.kLog)) =>
    out.set (c.val % 64) (out[c.val % 64] + w * columns[c.val / 64]'(above c))
  let out := Fin.foldl (2 ^ S.kLog) (fun out i =>
    let w := skip[i.val % 64] * rows[i.val / 64]'(above i)
    (S.rowsB i).foldl (put w) ((S.rowsA i).foldl (put (w * α)) out)) (Vector.replicate 64 0)
  put β out S.pin

/-- The witness's columns, folded over the blocks at ρ's block coordinates. -/
def lincheckWitness (S : Constraints) (ρ : Fin (S.m - 6) → E) (z : Table S) : Nat → E := fun c =>
  if c < 2 ^ S.kLog then sum (2 ^ S.blocksLog) fun o => if bit z (o * 2 ^ S.kLog + c) then eqAt (S.outer ρ) o else 0
  else 0

/-- `lincheckCircuit`'s entries, from the matrices' rows (`circuitTable_eq`): row i adds its weight at each column it
lists. -/
def circuitTable (lagrange : E → Fin 64 → E) (S : Constraints) (z : E) (ρ : Fin (S.m - 6) → E) (α β : E) :
    Vector E (2 ^ S.kLog) :=
  let skip := Vector.ofFn (lagrange z)
  let rows := entryMod (eqTable (S.inner ρ))
  let put := fun (w : E) (out : Vector E (2 ^ S.kLog)) (c : Fin (2 ^ S.kLog)) => out.set c.val (out[c.val] + w)
  let out := Fin.foldl (2 ^ S.kLog) (fun out i =>
    let w := skip[i.val % 64] * rows (i.val / 64)
    (S.rowsB i).foldl (put w) ((S.rowsA i).foldl (put (w * α)) out)) (Vector.replicate _ 0)
  put β out S.pin

/-- `lincheckWitness`, tabulated (`witnessTable_fn`). -/
def witnessTable (S : Constraints) (ρ : Fin (S.m - 6) → E) (z : Table S) : Memo E :=
  let eq := entryMod (eqTable (S.outer ρ))
  memo (2 ^ S.kLog) fun c =>
    if c < 2 ^ S.kLog then sum (2 ^ S.blocksLog) fun o =>
      if bit z (o * 2 ^ S.kLog + c) then eq o else 0
    else 0

theorem witnessTable_fn (S : Constraints) (ρ : Fin (S.m - 6) → E) (z : Table S) :
    (witnessTable S ρ z).fn = lincheckWitness S ρ z := by
  simp only [witnessTable, memo_fn, entryMod_eqTable]
  rfl

/-- The skip weights at the last coin, on the first 64 entries. -/
def skipWeights (lagrange : E → Fin 64 → E) (last : E) : Nat → E := fun s => if h : s < 64 then lagrange last ⟨s, h⟩ else 0

/-- The rounds' point: their coins reversed, then ρ's block coordinates. -/
def lincheckPoint (S : Constraints) (r : Fin (S.kLog - 6) → E) (ρ : Fin (S.m - 6) → E) : Fin (S.m - 6) → E :=
  fun i => if h : i.val < S.kLog - 6 then r ⟨S.kLog - 6 - 1 - i.val, by omega⟩ else ρ i

/-- **The lincheck phase.** Its useful value is the claim on the table that the row's entries and the last coin give;
its response is the rounds' messages and the row. -/
def lincheck (lagrange : E → Fin 64 → E) (S : Constraints) (z : Table S) (ev : Evaluations E E S)
    (c : LincheckCoins E S) : Claim E E S × LincheckResponse E S :=
  let circuit := circuitTable lagrange S ev.z ev.ρ c.α c.β
  let witness := witnessTable S ev.ρ z
  let (_, (rounds, row)) := lincheckTables c.rounds (entryOr 0 circuit) witness.fn
  (⟨dot row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩, ⟨rounds, row⟩)

/-- What `foldedRow` computes at given constraints: the circuit's 64 entries, from z, ρ, α, β and the rounds' coins. -/
abbrev RowFold (E : Type) (S : Constraints) :=
  E → (Fin (S.m - 6) → E) → E → E → (Fin (S.kLog - 6) → E) → Vector E 64

/-- **The lincheck's check**: the claim the rounds and the row leave, and the one equation, the folded circuit's. The
    folded circuit is `fold`'s, for a caller that computes `foldedRow` another way. -/
def checkLincheck (lagrange : E → Fin 64 → E) {A : Type} [Sent E A] (S : Constraints) (ev : Evaluations E A S)
    (m : LincheckResponse A S) (c : LincheckCoins E S) (fold : RowFold E S := foldedRow lagrange S) :
    Claim E A S × List (Equation A) :=
  letI : Zero A := ⟨Sent.zero E⟩
  let row := fold ev.z ev.ρ c.α c.β c.rounds
  let equation := (dot m.row (row.toArray.getD · 0), claimAfter c.rounds (ev.a * c.α + ev.b + c.β) m.rounds)
  (⟨dot m.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩, [equation])

end phase

end Constructions.FlockTyped
