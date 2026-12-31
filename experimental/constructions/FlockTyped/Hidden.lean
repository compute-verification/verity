module

public import constructions.FlockTyped.OpeningProver

/-! Masked Flock's commitment. The table's mask slot holds uniform words that no constraint, pin or region reads; level
0's codeword carries four more lanes of uniform words, a pair a repetition, and every lane is padded before it is
encoded; level 0 has more queries (`hiddenSchedule`). The prover's uniform values are its tape's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## The mask slot -/

/-- A mask slot: the in-block positions `start` to `start + 2^log − 1` of every block. -/
structure MaskSlot where (start log : Nat)

def MaskSlot.has (sl : MaskSlot) (c : Nat) : Bool := decide (sl.start ≤ c) && decide (c < sl.start + 2 ^ sl.log)

/-- **The slot is of whole words, and enough of them**: it starts on a packed word and holds whole words, it lies in
    the block, and the table holds at least 512 slot words, the bits of the four masked claims' slices, so the rank test
    can pass. -/
def MaskSlot.Aligned (S : Constraints) (sl : MaskSlot) : Prop :=
  sl.start % 128 = 0 ∧ 7 ≤ sl.log ∧ sl.start + 2 ^ sl.log ≤ 2 ^ S.kLog ∧ 512 ≤ 2 ^ S.blocksLog * 2 ^ (sl.log - 7)

/-- The slot's packed words, block by block: block o's words from `start / 128`, at the packed index
    o·2^(kLog − 7) + word. -/
def MaskSlot.words (S : Constraints) (sl : MaskSlot) : List Nat :=
  (List.range (2 ^ S.blocksLog)).flatMap fun o =>
    (List.range (2 ^ sl.log / 128)).map fun j => o * 2 ^ (S.kLog - 7) + sl.start / 128 + j

/-- The constraints do not read the slot: each slot position's row is z_c = z_c·z_pin, no row outside the slot reads
    a slot position, and the pin and every region lie outside it. -/
def MaskSlot.Unread (S : Constraints) (sl : MaskSlot) : Prop :=
  (∀ c : Fin (2 ^ S.kLog), sl.has c.val → (∀ j, S.A c j = decide (j = c)) ∧ ∀ j, S.B c j = decide (j = S.pin)) ∧
    (∀ i c : Fin (2 ^ S.kLog), sl.has c.val → sl.has i.val = false → S.A i c = false ∧ S.B i c = false) ∧
    sl.has S.pin.val = false ∧ ∀ R ∈ S.regions, ∀ c i, R.At c i → sl.has c.val = false

/-- **The filled table**: bit t of block o's slot is `bits (o·2^log + t)`; every other bit is the table's. -/
def fillSlot {S : Constraints} (sl : MaskSlot) (bits : Nat → Bool) (z : Table S) : Table S :=
  fun o c => if sl.has c.val then bits (o.val * 2 ^ sl.log + (c.val - sl.start)) else z o c

/-! ## Level 0's codeword -/

/-- Level 0's queries in masked Flock, for 25 ≤ m ≤ 35: the least q₀ ≥ 218 with q₀·log₂(1/(√ρ' + 1/50)) ≥ 100,
    ρ' = (L + 2q₀)/2L the rate its padding leaves. -/
def hiddenQueries (m : Nat) : Nat :=
  if m = 25 then 277 else if m = 26 then 242 else if m = 27 then 229 else if m ≤ 31 then 219 else 218

/-- **The masked schedule**: Flock's, with level 0's queries `hiddenQueries`. -/
def hiddenSchedule (m : Nat) : List Level := (schedule m).modifyHead fun lv => { lv with queries := hiddenQueries m }

/-- Level 0 of the masked schedule, as `checkHidden` reads it; its cap, the first stratum of its queries, can differ from
the plain level 0's. -/
def hiddenLevel0 (m : Nat) : Level := (hiddenSchedule m).getD 0 noLevel

/-- A padded lane's coefficients: twice level 0's queries. -/
def Level.tPad (lv : Level) : Nat := 2 * lv.queries

/-- Level 0's extra lanes: four, a pair a repetition. -/
def extraLanes : Nat := 4

/-- What hides level 0: the extra lanes' entries, extra lane e at column c; and the padding coefficients, lane l's i-th,
    the table's lanes first, then the extra lanes. -/
structure Blinds (E : Type) where (extra : Nat → Nat → E) (pad : Nat → Nat → E)

section codeword
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (ω : Nat → E)

/-- **The padding's codeword** at the domain's point p: (Σ_i μ_i·X_i(ω_p))·(c + Ŵ_cols(ω_p)), X_i the novel basis's
    polynomials over cols + 1 bits and c the padding polynomial's constant. `wh` and `basis` are the point's Ŵ and X;
    a caller passes them once for many paddings at one point. -/
def padAt {V : Type} [Add V] [HMul V E V] (zero : V) (c : E) (cols : Nat) (mu : List V) (p : Nat)
    (wh : List E := whats ω (svTable ω (cols + 1)) p (cols + 1)) (basis : Nat → E := xhatFrom wh (cols + 1)) : V :=
  mu.zipIdx.foldl (fun acc (v, i) => acc + v * basis i) zero * (c + wh.getD cols 0)

/-- The extra lanes as a table of four lanes: entry 4c + e is extra lane e at column c. -/
def Blinds.table (bl : Blinds E) : Nat → E := fun i => bl.extra (i % extraLanes) (i / extraLanes)

/-- Lane l's padding coefficients. -/
def Blinds.lane (bl : Blinds E) (lv : Level) (l : Nat) : List E := (List.range lv.tPad).map (bl.pad l)

variable (c : E)

/-- **Row p of level 0's hidden codeword**: the table's lanes, then the four extra lanes, each its lane's encoding plus
    its padding's codeword, sent as `unpack` writes it. The numbers are computed first and `unpack` mapped
    over them, because a `Word` is a function of its bit: unpacked in the same step, a number would be computed again
    at every bit read. -/
def hiddenRow (unpack : E → Word) (lv : Level) (bl : Blinds E) (g : Nat → E) (p : Nat) : List Word :=
  let wh := whats ω (svTable ω (lv.cols + 1)) p (lv.cols + 1)
  let basis := memo lv.tPad (xhatFrom wh (lv.cols + 1))
  let row := (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).zipIdx.map fun (x, l) =>
    x + padAt ω 0 c lv.cols (bl.lane lv l) p wh basis.fn
  row.map unpack

theorem hiddenRow_eq (unpack : E → Word) (lv : Level) (bl : Blinds E) (g : Nat → E) (p : Nat) :
    hiddenRow ω c unpack lv bl g p =
      (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).zipIdx.map fun (x, l) =>
        unpack (x + padAt ω 0 c lv.cols (bl.lane lv l) p) := by
  simp only [hiddenRow, memo_fn, List.map_map]
  rfl

variable {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : Nat) (pack : Word → E) (unpack : E → Word)

/-- **Level 0's hidden commitment** of the table: its rows hidden, at the masked schedule. -/
def hiddenCommit (S : Constraints) (w : Witness S) (bl : Blinds E) : Committed Digest × List Digest :=
  let lv := (hiddenSchedule S.m).getD 0 noLevel
  let table := memo (2 ^ (S.m - 7)) (packed pack w)
  commitRows node leaf lv (hiddenRow ω c unpack lv bl table.fn) (saltsAt saltBits (hiddenSchedule S.m) w.tape 0)

theorem hiddenCommit_eq (S : Constraints) (w : Witness S) (bl : Blinds E) :
    hiddenCommit ω c node leaf saltBits pack unpack S w bl =
      let lv := (hiddenSchedule S.m).getD 0 noLevel
      commitRows node leaf lv (hiddenRow ω c unpack lv bl (packed pack w))
        (saltsAt saltBits (hiddenSchedule S.m) w.tape 0) := by
  simp only [hiddenCommit, memo_fn]

/-- **The hidden commitment**: level 0's cap. -/
def hiddenCommitment (S : Constraints) (w : Witness S) (bl : Blinds E) : List Digest :=
  (hiddenCommit ω c node leaf saltBits pack unpack S w bl).2

/-! ## The laws -/

/-- **The slot's law**: on a slot the constraints do not read, the filled table of a satisfying one satisfies them, and
    every region's bits are the table's. -/
def FillCorrect : Prop := ∀ (S : Constraints) (sl : MaskSlot) (bits : Nat → Bool) (z : Table S), sl.Unread S →
  Satisfies S z → Satisfies S (fillSlot sl bits z) ∧ ∀ R ∈ S.regions, ∀ o c i, R.At c i → fillSlot sl bits z o c = z o c

/-- **The hidden row's law**: where `pack` reads back what `unpack` writes, the hidden row's first 2^lanes entries are
    the plain row's plus each lane's padding, and four more follow. -/
def HiddenRowCorrect : Prop := ∀ (lv : Level) (bl : Blinds E) (g : Nat → E) (p : Nat), (∀ e, pack (unpack e) = e) →
  (hiddenRow ω c unpack lv bl g p).length = 2 ^ lv.lanes + extraLanes ∧
    ∀ l < 2 ^ lv.lanes, pack ((hiddenRow ω c unpack lv bl g p).getD l fun _ => false) =
      pack ((codeRow ω unpack lv g p).getD l fun _ => false) + padAt ω 0 c lv.cols (bl.lane lv l) p

end codeword

end Constructions.FlockTyped
