module

public import constructions.FlockTyped.Opening
public import constructions.FlockTyped.LincheckRound
public import constructions.Common.Oracle

/-! Flock's opening, the prover's side: the honest computation of `Opening.lean`'s check, and each piece's law. The
prover folds a `Front`, a word of K and the weight its claim is about, lowest bit first (`halveLow`); a level's last
coin splits the word into the next level's table. Every weight the verifier batches in is joined to the front's, so
the front's inner product is always the verifier's claim. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

instance instZeroWideOfOfNatOfNatNat {E : Type} [OfNat E 0] : Zero (Wide E) := ⟨⟨0, 0⟩⟩

/-! ## The computation's pieces, in the order the prover runs them -/
section prover
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-- What the prover folds: a word and the weight its claim is about, of `size` entries each. -/
structure Front (E : Type) where (size : Nat) (word weight : Nat → Wide E)

/-- The same front, its entries tabulated. -/
def Front.tabled (f : Front E) : Front E := ⟨f.size, (memo f.size f.word).fn, (memo f.size f.weight).fn⟩

omit [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] in
@[simp] theorem Front.tabled_eq (f : Front E) : f.tabled = f := by
  simp only [Front.tabled, memo_fn]

/-- Σ word·weight over the front: the claim it carries. -/
def Front.inner (f : Front E) : Wide E := (List.range f.size).foldl (fun acc y => acc + f.word y * f.weight y) 0

/-- The weight `more` at the coin β added to the front's. -/
def Front.join (f : Front E) (more : Nat → Wide E) (β : E) : Front E := { f with weight := fun y => f.weight y + more y * β }

/-- **The round message** of a front: its polynomial at zero, Σ of the even entries' products, and its leading
    coefficient. -/
def Front.message (f : Front E) : Said E :=
  (List.range (f.size / 2)).foldl (fun (m : Said E) i =>
    (m.1 + f.word (2 * i) * f.weight (2 * i),
      m.2 + (f.word (2 * i) + f.word (2 * i + 1)) * (f.weight (2 * i) + f.weight (2 * i + 1)))) (0, 0)

/-- The front's lowest bit folded at the coin r. -/
def Front.halve (r : Wide E) (f : Front E) : Front E := ⟨f.size / 2, halveLow r f.word, halveLow r f.weight⟩

/-- A word of K as the table of its words: entry 2y + b is word y's word b. -/
def splitOf (word : Nat → Wide E) : Nat → E := fun i => if i % 2 = 0 then (word (i / 2)).c0 else (word (i / 2)).c1

/-- **The split**: each number of K becomes its two words, and its weight w becomes w and u·w on them. -/
def Front.split (f : Front E) : Front E :=
  ⟨2 * f.size, Wide.ofE ∘ splitOf f.word, fun i => if i % 2 = 0 then f.weight (i / 2) else Wide.u * f.weight (i / 2)⟩

/-- The table of a split front's word. -/
def Front.table (f : Front E) : Nat → E := fun i => (f.word i).c0

/-- One exchange per lane. The prover carries a table, while the
verifier needs only the current challenge and the order of transfers. -/
def Lanes.roundsM {M : Type → Type} [Monad M] {S R : Type}
    (receive : Wide E → S → M S) (prepare : Bool → S → S) (send : S → M R)
    (s : S) (challenges : List (Wide E)) : M (S × List R) := do
  match challenges with
  | [] => return (s, [])
  | r :: rs =>
    let half ← receive r s
    let g := prepare rs.isEmpty half
    let m ← send g
    let (h, ms) ← roundsM receive prepare send g rs
    return (h, m :: ms)

/-- The last lane splits the table only when another level follows. -/
def Front.roundsM {M : Type → Type} [Monad M] (split : Bool) (f : Front E)
    (challenges : List (Wide E)) (receive : Wide E → Front E → M (Front E))
    (send : Front E → M (Said E)) : M (Front E × List (Said E)) :=
  Lanes.roundsM receive (fun last half =>
    (if split && last then half.tabled.split else half).tabled) send f challenges

def Front.rounds (split : Bool) (f : Front E) (challenges : List (Wide E))
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) : Front E × List (Said E) :=
  Id.run (Front.roundsM split f challenges halve reply)

omit [Inv E] in
theorem Front.rounds_nil (split : Bool) (f : Front E) : f.rounds split [] = (f, []) := rfl

omit [Inv E] in
theorem Front.rounds_cons (split : Bool) (f : Front E) (r : Wide E) (rs : List (Wide E)) : f.rounds split (r :: rs) =
    let g := if split && rs.isEmpty then (f.halve r).split else f.halve r
    ((g.rounds split rs).1, g.message :: (g.rounds split rs).2) := by
  simp only [Front.rounds, Front.roundsM, Lanes.roundsM, bind, pure, Front.tabled_eq]
  rfl

omit [Inv E] in
theorem Front.length_rounds (split : Bool) (f : Front E) (rs : List (Wide E)) :
    (f.rounds split rs).2.length = rs.length := by
  induction rs generalizing f with
  | nil => rfl
  | cons r rs ih => rw [Front.rounds_cons]; exact congrArg (· + 1) (ih _)

/-- **An out-of-domain sample** of a table at a point: its weight, eq at the point, and its value, the table's sum
    against it. -/
def sample (g : Nat → E) (z : List E) : (Nat → Wide E) × E :=
  let eq := entryMod (eqTable z.get)
  (Wide.ofE ∘ eq, (List.range (2 ^ z.length)).foldl (fun acc y => acc + g y * eq y) 0)

omit [Inv E] [Extension E] in
theorem sample_eq (g : Nat → E) (z : List E) : sample g z =
    (fun y => Wide.ofE (eqList z y), (List.range (2 ^ z.length)).foldl (fun acc y => acc + g y * eqList z y) 0) := by
  simp only [sample, entryMod_eqTable]
  rfl

namespace Lanes
open Verity.Circuit Arithmetic Linear
open Shape (axis)
open scoped Program

abbrev SampleInput (n : Nat) := (axis n).sum (Scalar.sum (Size n))

/-- Only the point crosses to the prover. Return its evaluation to the
verifier and keep the same equality table for the next batch. -/
def evaluateAt (n : Nat) : Circuit (SampleInput n) (Scalar.sum (Size n)) :=
  Program.annotate prover <| program (point,one,table) do
    let weights ← equality n (one,point)
    let value ← innerProduct (2^n) (table,weights)
    return (value,weights)

def sampleInputs (g : Nat → E) (z : List E) : (SampleInput z.length).Pos → E :=
  Sum.elim z.get (Sum.elim (scalar 1) (fun i => g i.val))

omit [Inv E] [Extension E] in
theorem evaluateAt_eq (g : Nat → E) (z : List E) :
    letI : Zero E := ⟨0⟩
    run (evaluateAt z.length) (sampleInputs g z) =
      Sum.elim (scalar (sample g z).2) (fun i => eqList z i.val) := by
  letI : Zero E := ⟨0⟩
  have idx : List.range (2^z.length) = (List.finRange (2^z.length)).map Fin.val := by
    apply List.ext_getElem <;> simp
  unfold evaluateAt run sampleInputs
  rw [Program.run_annotate]
  refine Program.run_call (equality_eq _ z.get) ?_
  refine Program.run_call (innerProduct_eq _ (fun i => g i.val) (fun i => eqAt z.get i.val)) ?_
  rw [sample_eq,idx,List.foldl_map,Program.run_ret]
  funext j
  cases j <;> simp -index only [Program.feed,Function.comp_apply,Wiring.get_append,Wiring.get_right,
    Wiring.get_left,Wiring.get_id,Sum.elim_inl,Sum.elim_inr,eqList]

def sampled {n : Nat} (out : (Scalar.sum (Size n)).Pos → E) : (Nat → Wide E) × E :=
  (Wide.ofE ∘ entryMod (Vector.ofFn (fun i => out (.inr i))),out (.inl 0))

def readSample (g : Nat → E) (z : List E) : (Nat → Wide E) × E :=
  letI : Zero E := ⟨0⟩
  collect (M := Id) (evaluateAt z.length) (sampleInputs g z) sampled

@[csimp] theorem sample_circuit : @sample = @readSample := by
  funext E _ _ _ _ g z
  letI : Zero E := ⟨0⟩
  unfold readSample
  erw [collect_eq,evaluateAt_eq]
  simp only [sampled,sample_eq,Sum.elim_inr,Sum.elim_inl,scalar]
  refine Prod.ext (funext fun i => ?_) rfl
  simp only [Function.comp_apply,entryMod,Vector.getElem_ofFn,eqList]
  exact congrArg Wide.ofE (eqAt_congr _ fun j hj => by simp [Nat.testBit_mod_two_pow,hj])

end Lanes

variable (ω : Nat → E)

/-- The novel basis's polynomial c, of `cols` bits, at the point where the subspace polynomials take the values `wh`. -/
def xhatFrom (wh : List E) (cols c : Nat) : E :=
  (List.range cols).foldl (fun acc i => if c.testBit i then acc * wh.getD i 0 else acc) 1

/-- X̂_c(ω_p): the novel basis's polynomial c, of `cols` bits, at the domain's point p. -/
def xhat (sv : List E) (cols p c : Nat) : E := xhatFrom (whats ω sv p cols) cols c

/-- X̂_c(ω_p) at every c of `cols` bits, tabulated. -/
def xhatTable (sv : List E) (cols p : Nat) : Memo E :=
  let wh := whats ω sv p cols
  letI : Zero E := ⟨0⟩
  memo (2 ^ cols) fun c =>
    Linear.foldProduct ((List.range cols).filter c.testBit) (fun i => wh.getD i 0) 1

omit [Extension E] in
@[simp] theorem xhatTable_fn (sv : List E) (cols p : Nat) : (xhatTable ω sv cols p).fn = xhat ω sv cols p := by
  letI : Zero E := ⟨0⟩
  simp only [xhatTable, memo_fn, Linear.foldProduct_eq, List.foldl_filter]
  rfl

/-- The weight a level's queries put on the next table: Σ_j eq(α, j)·X̂_c(ω_pos_j) at column c, times u on a split
    word's second word. -/
def consistency (lv : Level) (pos : List Nat) (alpha : List E) (i : Nat) : Wide E :=
  let v := pos.zipIdx.foldl (fun acc (p, j) => acc + eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols p (i / 2)) 0
  if i % 2 = 0 then Wide.ofE v else Wide.u * Wide.ofE v

/-- `consistency`, tabulated on the next table's entries. -/
def consistencyTable (lv : Level) (pos : List Nat) (alpha : List E) : Memo (Wide E) :=
  let sv := svTable ω (lv.cols + 1)
  letI : Zero E := ⟨0⟩
  let weights := Linear.weightTable alpha
  let queries := pos.zipIdx.map fun (p, j) => (weights j, xhatTable ω sv lv.cols p)
  let column := memo (2 ^ lv.cols) fun c => Linear.sumProducts queries Prod.fst (fun x => x.2.fn c)
  memo (2 ^ (lv.cols + 1)) fun i =>
    let v := column.fn (i / 2)
    if i % 2 = 0 then Wide.ofE v else Wide.u * Wide.ofE v

theorem consistencyTable_fn (lv : Level) (pos : List Nat) (alpha : List E) :
    (consistencyTable ω lv pos alpha).fn = consistency ω lv pos alpha := by
  letI : Zero E := ⟨0⟩
  simp only [consistencyTable, memo_fn, Linear.sumProducts_eq, Linear.weightTable_eq, List.foldl_map, xhatTable_fn]
  rfl

/-- What a level's commitment keeps to answer queries: its codeword's rows, their salts, and the tree's layers from
    the leaves to the cap. -/
abbrev Committed (Digest : Type) := Common.Merkle.Tree (List Word) (List Bool) Digest

variable {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)

export Common.Merkle (above layersUp siblings)

/-- Row p of a level's codeword: lane l is column l of the table, entries c·2^lanes + l, encoded at the domain's
    point p, each word sent as `unpack` writes it. -/
def codeRow {α : Type} (unpack : E → α) (lv : Level) (g : Nat → E) (p : Nat) : List α :=
  let basis := xhatTable ω (svTable ω (lv.cols + 1)) lv.cols p
  (List.range (2 ^ lv.lanes)).map fun l => unpack <|
    (List.range (2 ^ lv.cols)).foldl (fun acc c => acc + g (c * 2 ^ lv.lanes + l) * basis.fn c) 0

omit [Extension E] in
theorem codeRow_eq {α : Type} (unpack : E → α) (lv : Level) (g : Nat → E) (p : Nat) : codeRow ω unpack lv g p =
    (List.range (2 ^ lv.lanes)).map fun l => unpack <| (List.range (2 ^ lv.cols)).foldl
      (fun acc c => acc + g (c * 2 ^ lv.lanes + l) * xhat ω (svTable ω (lv.cols + 1)) lv.cols p c) 0 := by
  simp only [codeRow, xhatTable_fn]

/-- **A level's commitment of its rows**: each row's leaf under its salt, and the tree down to the cap, its 2^cap
    digests. -/
def commitRows (lv : Level) (row : Nat → List Word) (ss : List (List Bool)) : Committed Digest × List Digest :=
  let rows := (List.range (2 ^ lv.d)).map row
  let tree := Common.Merkle.publish node leaf (lv.d - lv.cap) rows ss
  (tree, tree.cap)

/-- **A level's commitment**: its codeword's rows, committed. -/
def commitLevel (unpack : E → Word) (lv : Level) (g : Nat → E) (ss : List (List Bool)) : Committed Digest × List Digest :=
  commitRows node leaf lv (codeRow ω unpack lv g) ss

variable (low : E → Nat)

/-- Convert the ordered answers into the three columns of the wire format. -/
def answersAt (tree : Committed Digest) (lv : Level) (pos : List Nat) : Queried Digest :=
  let xs := tree.batch (lv.d - lv.cap) pos
  ⟨xs.map Prod.fst, xs.map (·.2.1), xs.map (·.2.2)⟩

/-- **A level's queries**: the weight their sum puts on the next table, and each queried row, its salt and its path. -/
def ask (lv : Level) (cm : Committed Digest) (c : QueryCoins E) : (Nat → Wide E) × Queried Digest :=
  let pos := positions low lv c.queries
  ((consistencyTable ω lv pos c.alpha).fn, answersAt cm lv pos)

theorem ask_eq (lv : Level) (cm : Committed Digest) (c : QueryCoins E) : ask ω low lv cm c =
    let pos := positions low lv c.queries
    (consistency ω lv pos c.alpha,
      ⟨pos.map (cm.rows.getD · []), pos.map (cm.salts.getD · []), pos.map (siblings cm.layers (lv.d - lv.cap))⟩) := by
  simp only [ask, consistencyTable_fn, answersAt, Common.Merkle.Tree.batch, Common.Oracle.gather_eq, List.map_map]
  rfl

variable (saltBits : Nat)

/-- The first n pieces of `width` bits of a tape, one after another. -/
def pieces (width n : Nat) (tape : List Bool) : List (List Bool) :=
  ((List.range n).foldl (fun (rest, out) _ => (rest.drop width, out.push (rest.take width)))
    (tape, (#[] : Array (List Bool)))).2.toList

theorem pieces_eq (width n : Nat) (tape : List Bool) :
    pieces width n tape = (List.range n).map fun p => (tape.drop (p * width)).take width := by
  have go : ∀ n, (List.range n).foldl (fun (rest, out) _ => (rest.drop width, out.push (rest.take width)))
      (tape, (#[] : Array (List Bool))) =
        (tape.drop (n * width), ((List.range n).map fun p => (tape.drop (p * width)).take width).toArray) := by
    intro n
    induction n with
    | zero => simp
    | succ n ih =>
      rw [List.range_succ, List.foldl_append, ih]
      simp [List.drop_drop, Nat.succ_mul]
  rw [pieces, go]

/-- Level l's salts, its codeword's rows' many, read from the tape after the earlier levels'. -/
def saltsAt (sch : List Level) (tape : List Bool) (l : Nat) : List (List Bool) :=
  let start := ((sch.take l).map fun lv => 2 ^ lv.d * saltBits).sum
  pieces saltBits (2 ^ (sch.getD l noLevel).d) (tape.drop start)

theorem saltsAt_eq (sch : List Level) (tape : List Bool) (l : Nat) : saltsAt saltBits sch tape l =
    let start := ((sch.take l).map fun lv => 2 ^ lv.d * saltBits).sum
    (List.range (2 ^ (sch.getD l noLevel).d)).map fun p => ((tape.drop (start + p * saltBits)).take saltBits) := by
  simp only [saltsAt, pieces_eq, List.drop_drop]

/-- Level zero is shared. Each repetition takes a fresh block for the
remaining levels. This is the start of block r, also the end of r blocks. -/
def saltOffset (sch : List Level) (r : Nat) : Nat :=
  let sizes := sch.map fun lv => 2 ^ lv.d * saltBits
  let first := sizes.headD 0
  first + r * (sizes.sum - first)

/-- Both modes use one commitment and two repetitions. -/
def tapeBits (S : Constraints) : Nat := saltOffset saltBits (schedule S.m) 2

/-- Repetition r retains the shared prefix and skips r private blocks. -/
def repetitionTape (tape : List Bool) (r : Nat) (sch : List Level) : List Bool :=
  tape.take (saltOffset saltBits sch 0) ++ tape.drop (saltOffset saltBits sch r)

/-- A repetition has exactly the space it needs once its block ends
within the tape. This includes empty schedules and zero-width salts. -/
theorem repetitionTape_fits (sch : List Level) (tape : List Bool) (r : Nat) :
    (sch.map fun lv => 2 ^ lv.d * saltBits).sum ≤ (repetitionTape saltBits tape r sch).length ↔
      saltOffset saltBits sch (r + 1) ≤ tape.length := by
  simp only [repetitionTape,saltOffset,List.length_append,List.length_take,List.length_drop,
    Nat.zero_mul,Nat.add_zero,Nat.succ_mul]
  generalize sch.map (fun lv => 2 ^ lv.d * saltBits) = sizes
  have h : sizes.headD 0 ≤ sizes.sum := by cases sizes <;> simp
  by_cases zero : sizes.sum = sizes.headD 0
  · simp only [zero,Nat.sub_self,Nat.mul_zero]
    omega
  omega

def Witness.repetition {S : Constraints} (w : Witness S) (r : Nat) (sch : List Level := schedule S.m) : Witness S :=
  ⟨w.table, repetitionTape saltBits w.tape r sch⟩

variable (pack : Word → E) (unpack : E → Word)

/-- **A level below the last**: its lane rounds and split, the next table's commitment, its two samples, and this level's
    queries, each batched with its message. -/
def foldLevel (sch : List Level) (l : Nat) (tape : List Bool) (cm : Committed Digest) (f : Front E) (c : FoldCoins E)
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) :
    (Front E × Committed Digest) × (Fold Digest E × Queried Digest) :=
  let lv := sch.getD l noLevel
  let (f, ms) := f.rounds true c.rounds halve reply
  let (cm', cap) := commitLevel ω node leaf unpack (sch.getD (l + 1) noLevel) f.table (saltsAt saltBits sch tape (l + 1))
  let (f, ys) := c.samples.foldl (fun (f, ys) (z, β) =>
    let (more, y) := sample f.table z
    ((f.join more β).tabled, ys ++ [(y, reply { f with weight := more })])) (f, [])
  let (more, o) := ask ω low lv cm c.query
  (((f.join more c.query.batch).tabled, cm'), (⟨ms, cap, ys, reply { f with weight := more }⟩, o))

/-- **The levels below the last**, at the schedule `sch`, from level 0's front `f` and commitment `cm`: each level's
    rounds and split, the next commitment, samples and queries. It leaves the front, the last level's commitment, and
    the levels' messages and answers. -/
def levelsFrom (sch : List Level) (tape : List Bool) (f : Front E) (cm : Committed Digest) (folds : List (FoldCoins E))
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) :
    Front E × Committed Digest × List (Fold Digest E) × Openings Digest :=
  ((List.range (sch.length - 1)).zip folds).foldl (fun (f, cm, folds, os) (l, fc) =>
    let ((f, cm), (fd, o)) := foldLevel ω node leaf low saltBits unpack sch l tape cm f fc halve reply
    (f, cm, folds ++ [fd], os ++ [o])) (f, cm, [], [])

/-- The table the opening commits: entry y is bits 128y to 128y + 127 of the table, packed. -/
def packed {S : Constraints} (w : Witness S) : Nat → E := fun y => pack fun v => bit w.table (128 * y + v.val)

/-- Start the opening from the actual sample, retaining the weights locally. -/
def initialFront (S : Constraints) (g : Nat → E) (b : Batched E E S) (β : E)
    (more : Nat → Wide E) : Front E :=
  let basis : Nat → E := fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0
  (⟨2 ^ (S.m - 7), Wide.ofE ∘ g, fun y => Wide.ofE (basis y) + more y * β⟩ : Front E).tabled

def firstFront (S : Constraints) (g : Nat → E) (b : Batched E E S) (c : OpeningCoins E) : Front E × E :=
  let (more, value) := sample g c.point
  (initialFront S g b c.batch more, value)

omit [Inv E] [Extension E] in
theorem firstFront_eq (S : Constraints) (g : Nat → E) (b : Batched E E S) (c : OpeningCoins E) : firstFront S g b c =
    (⟨2 ^ (S.m - 7), Wide.ofE ∘ g, fun y => Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) +
      (sample g c.point).1 y * c.batch⟩, (sample g c.point).2) := by
  simp only [firstFront, initialFront, Front.tabled_eq]

/-- Compute once, before the first challenge. Keep the packed table and tree
private. Send only the cap, shared by both repetitions. -/
def prepareOpening (S : Constraints) (w : Witness S) (sch : List Level := schedule S.m) :
    (Memo E × Committed Digest) × List Digest :=
  let table := memo (2 ^ (S.m - 7)) (packed pack w)
  let (cm, cap) := commitLevel ω node leaf unpack (sch.getD 0 noLevel) table.fn (saltsAt saltBits sch w.tape 0)
  ((table, cm), cap)

/-- **The opening's levels below the last**: level 0's commitment and sample, then each level's rounds, commitment,
    samples and queries. It leaves the front, the last level's commitment, the levels' messages and answers, level 0's
    value and its front. -/
def openingLevels (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E)
    (sch : List Level := schedule S.m)
    (state : Memo E × Committed Digest := (prepareOpening ω node leaf saltBits pack unpack S w sch).1)
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) :
    Front E × Committed Digest × List (Fold Digest E) × Openings Digest × E × Front E :=
  let (f₀, value) := firstFront S state.1.fn b c
  let (f, cm, folds, os) := levelsFrom ω node leaf low saltBits unpack sch w.tape f₀ state.2 c.folds halve reply
  (f, cm, folds, os, value, f₀)

/-- **The last level**: its lane rounds, its word, which is sent, and its queries' answers. -/
def lastLevel (sch : List Level) (f : Front E) (cm : Committed Digest) (c : OpeningCoins E)
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) :
    List (Said E) × List E × Queried Digest :=
  let (f, last) := f.rounds false c.rounds halve reply
  let (_, o) := ask ω low (sch.getD (sch.length - 1) noLevel) cm c.query
  (last, (List.range (2 * f.size)).map (splitOf f.word), o)

/-- **The opening**: the levels below the last, and the last level. Its first component is the openings, which are
    sent after every coin. -/
def opening (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E)
    (sch : List Level := schedule S.m)
    (state : Memo E × Committed Digest := (prepareOpening ω node leaf saltBits pack unpack S w sch).1)
    (halve : Wide E → Front E → Front E := Front.halve)
    (reply : Front E → Said E := Front.message) :
    Openings Digest × OpeningResponse Digest E :=
  let (f, cm, folds, os, value, f₀) := openingLevels ω node leaf low saltBits pack unpack S w b c sch state halve reply
  let (last, word, o) := lastLevel ω low sch f cm c halve reply
  (os ++ [o], ⟨value, reply f₀, folds, last, word⟩)

/-- **The commitment** of the table: level 0's cap. -/
def commitment (S : Constraints) (w : Witness S) : List Digest :=
  (prepareOpening ω node leaf saltBits pack unpack S w).2

omit [Extension E] in
theorem commitment_eq (S : Constraints) (w : Witness S) : commitment ω node leaf saltBits pack unpack S w =
    (commitLevel ω node leaf unpack ((schedule S.m).getD 0 noLevel) (packed pack w)
      (saltsAt saltBits (schedule S.m) w.tape 0)).2 := by
  simp only [commitment, prepareOpening, memo_fn]

/-- Repetitions use the original salts at the first level. Even a short
tape has exactly the same prefix before and after splitting. -/
theorem firstSalts (S : Constraints) (w : Witness S) (r : Nat) (sch : List Level) :
    saltsAt saltBits sch (w.repetition saltBits r sch).tape 0 = saltsAt saltBits sch w.tape 0 := by
  cases sch with
  | nil => simp [Witness.repetition,repetitionTape,saltOffset]
  | cons lv ls =>
    simp only [saltsAt_eq,List.take_zero,List.map_nil,List.sum_nil,Nat.zero_add,List.getD_cons_zero,
      Witness.repetition,repetitionTape,saltOffset,List.map_cons,List.headD_cons,Nat.zero_mul,Nat.add_zero]
    by_cases h : 2^lv.d * saltBits ≤ w.tape.length
    · apply List.map_congr_left
      intro p hp
      have hk : p * saltBits + saltBits ≤ 2^lv.d * saltBits := by
        rw [← Nat.succ_mul]
        exact Nat.mul_le_mul_right _ (List.mem_range.mp hp)
      rw [List.drop_append_of_le_length (by simp; omega),
        List.take_append_of_le_length (by simp; omega),List.drop_take,List.take_take,Nat.min_eq_left (by omega)]
    · rw [List.take_of_length_le (by omega),List.drop_of_length_le (by omega),List.append_nil]

omit [Extension E] in
theorem prepareOpening_repetition (S : Constraints) (w : Witness S) (r : Nat) (sch : List Level) :
    prepareOpening ω node leaf saltBits pack unpack S (w.repetition saltBits r sch) sch =
      prepareOpening ω node leaf saltBits pack unpack S w sch := by
  simp only [prepareOpening,firstSalts]
  rfl

/-- Both repetitions may read the same packed table and tree. The entire
opening, including every authentication path, is unchanged. -/
theorem opening_cached (S : Constraints) (w : Witness S) (r : Nat) (sch : List Level)
    (b : Batched E E S) (c : OpeningCoins E) :
    opening ω node leaf low saltBits pack unpack S (w.repetition saltBits r sch) b c sch
        (prepareOpening ω node leaf saltBits pack unpack S w sch).1 =
      opening ω node leaf low saltBits pack unpack S (w.repetition saltBits r sch) b c sch := by
  rw [prepareOpening_repetition]

end prover

/-! ## Each piece's law, in the form of `noisyMatmul_correct` -/
section laws
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (ω : Nat → E) (low : E → Nat)
  (pack : Word → E) (unpack : E → Word)

/-- **The lane rounds' law**: from a front's claim and message, the check's rounds on the messages the rounds send
    leave the claim and the message of the front they leave, wherever the front halves as many times as there are
    coins. -/
def RoundsCorrect : Prop := ∀ split (f : Front E) coins, 2 ^ coins.length ∣ f.size →
  let r := f.rounds split coins
  lanes (A := E) (f.inner, f.message) r.2 coins = (r.1.inner, r.1.message)

/-- **A sample's law**: its weight is eq at its point, and its value is the table's sum against it, on a table of as
    many bits as the point has coordinates. -/
def SampleCorrect : Prop := ∀ (g : Nat → E) (z : List E),
  let r := sample g z
  r.1 = (fun y => Wide.ofE (eqList z y)) ∧ Wide.ofE r.2 = (⟨2 ^ z.length, Wide.ofE ∘ g, r.1⟩ : Front E).inner

/-- **A level's commitment and queries' law**: on salts of the level's sizes, where `pack` reads back what `unpack`
    writes, the answers open to the cap, the asked weight is the queries' consistency weight, and the sum their rows
    enforce, at lane coins of the level's many, is the next table's against it: the folded table, split. -/
def AskCorrect [DecidableEq Digest] : Prop := ∀ (lv : Level) (g : Nat → E) (ss : List (List Bool)) (fold : List (Wide E)) (c : QueryCoins E),
  lv.cap ≤ lv.d → ss.length = 2 ^ lv.d → (∀ s ∈ ss, s.length = saltBits) → fold.length = lv.lanes →
  (∀ e, pack (unpack e) = e) →
  let (cm, cap) := commitLevel ω node leaf unpack lv g ss
  let (more, o) := ask ω low lv cm c
  let next := splitOf (foldLow lv.lanes (fun i => fold.getD i.val 0) (Wide.ofE ∘ g))
  paths node leaf saltBits lv cap (positions low lv c.queries) o = true ∧
    more = consistency ω lv (positions low lv c.queries) c.alpha ∧
    Wide.lift (A := E) (enforced pack fold c.alpha o.rows) = (⟨2 ^ (lv.cols + 1), Wide.ofE ∘ next, more⟩ : Front E).inner

/-- The coins have the lengths the schedule `sch` gives. -/
def OpeningCoins.FitAt (sch : List Level) (S : Constraints) (c : OpeningCoins E) : Prop :=
  let fits := fun (lv : Level) (q : QueryCoins E) =>
    q.queries.length = lv.queries ∧ q.alpha.length = Nat.log2 (lv.queries - 1) + 1
  c.point.length = S.m - 7 ∧ c.folds.length = sch.length - 1 ∧
    (∀ l (h : l < c.folds.length), (c.folds.get ⟨l, h⟩).rounds.length = (sch.getD l noLevel).lanes ∧
      (c.folds.get ⟨l, h⟩).samples.length = 2 ∧
      (∀ zb ∈ (c.folds.get ⟨l, h⟩).samples, zb.1.length = (sch.getD (l + 1) noLevel).cols + 4) ∧
      fits (sch.getD l noLevel) (c.folds.get ⟨l, h⟩).query) ∧
    c.rounds.length = 4 ∧ fits (sch.getD (sch.length - 1) noLevel) c.query

/-- The coins have the schedule's lengths. -/
def OpeningCoins.Fit (S : Constraints) (c : OpeningCoins E) : Prop := c.FitAt (schedule S.m) S

/-- **The last weight's law**: the honest weight on the last word, folded through every level and split, with the last
    level's queries' weight batched in, is the check's `residual` at the coins: level 0's lane coins, the others', the
    out-of-domain samples, level 0's first, and every level's queries. -/
def ResidualCorrect : Prop := ∀ (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E),
  22 ≤ S.m → S.m ≤ 35 → c.Fit S →
  let sch := schedule S.m
  let R := sch.length - 1
  let lvAt := fun l => sch.getD l noLevel
  let f := ((openingLevels ω node leaf low saltBits pack unpack S w b c).1.rounds false c.rounds).1
  let basis : Nat → E := fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0
  let each := (List.range R).zip c.folds
  let samples := (⟨c.point, c.batch, none⟩ : Sample E) ::
    each.flatMap fun (l, fc) => fc.samples.map fun (z, β) => (⟨z, β, some l⟩ : Sample E)
  let cons := (each.map fun (l, fc) =>
      (⟨(lvAt l).cols, positions low (lvAt l) fc.query.queries, fc.query.alpha, fc.query.batch, l⟩ : Consistency E)) ++
    [⟨(lvAt R).cols, positions low (lvAt R) c.query.queries, c.query.alpha, c.query.batch, R⟩]
  ∀ y < 2 ^ lastCols S.m,
    f.weight y + consistency ω (lvAt R) (positions low (lvAt R) c.query.queries) c.query.alpha (2 * y) * c.query.batch =
      residual ω (S.m - 7) (lastCols S.m) basis (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds
        (c.folds.tail.map (·.rounds) ++ [c.rounds]) samples cons y

/-- The tape holds every level's salts. -/
def Witness.Salted {S : Constraints} (w : Witness S) : Prop :=
  ((schedule S.m).map fun lv => 2 ^ lv.d * saltBits).sum ≤ w.tape.length

/-- **The opening's law**, at the commitment: on a true batched claim, coins of the schedule's lengths and a tape that
    holds the salts, where `pack` reads back what `unpack` writes, the last equation holds and every path verifies. -/
def OpeningHolds [DecidableEq Digest] : Prop := ∀ (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E),
  22 ≤ S.m → S.m ≤ 35 → c.Fit S → w.Salted saltBits → (∀ e, pack (unpack e) = e) → b.Holds pack w.table →
  let r := opening ω node leaf low saltBits pack unpack S w b c
  let v := checkOpening ω pack low node leaf saltBits S (commitment ω node leaf saltBits pack unpack S w) b r.2 c r.1
  Hold v.1 ∧ v.2 = true

end laws

end Constructions.FlockTyped
