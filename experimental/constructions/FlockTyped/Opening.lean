import constructions.FlockTyped.Zerocheck

/-! Flock's opening. The ring switch leaves a claim Σ_y f(y)·b(y) = T on the packed table f, of 2^n words, n = m − 7.
The opening proves it of the committed table in levels. A level is a table of 2^cols columns of 2^lanes words, encoded
column by column in the novel basis and committed as a Merkle tree, of which its cap is sent. Its lane coins fold the
lowest bits of the word first, as the zerocheck's do (`halveLow`), and after each coin the prover sends the round
message of what the word and the weight leave; a level's last coin splits each folded number of K into its two words,
the next level's table. The next table's two out-of-domain values, and the sum the queries of this level enforce on
its opened rows, are batched into the claim with their messages. The last level sends its word in the clear, and one
equation on it ends the opening.

The numbers are in K = E[u]/(u² + u + x), two words each (`Wide`); the coins are in E or in K. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## The schedule -/

/-- A level: log₂ of its inverse rate, its queries, its columns and its lanes, log₂ both. -/
structure Level where (rate queries cols lanes : Nat)

/-- log₂ of its codeword's rows. -/
def Level.d (lv : Level) : Nat := lv.cols + lv.rate

/-- The queries in strata of 2^c each, greedily, c at most d. -/
def strataOf (d : Nat) : Nat → Nat → List Nat
  | 0, _ => []
  | fuel + 1, rem =>
    if rem = 0 then [] else
      let c := min (Nat.log2 rem) d
      c :: strataOf d fuel (rem - 2 ^ c)

def Level.strata (lv : Level) : List Nat := strataOf lv.d lv.queries lv.queries

/-- The depth of the level's cap: its first stratum. -/
def Level.cap (lv : Level) : Nat := lv.strata.headD 0

def queriesAt : List Nat := [218, 106, 71, 53, 43, 36, 32]

def levelsAt (m : Nat) : Nat := if m ≤ 24 then 3 else if m ≤ 27 then 4 else if m ≤ 30 then 5 else if m ≤ 33 then 6 else 7

/-- Level 0's lanes. -/
def firstLanes (m : Nat) : Nat := if m = 28 then 4 else if m = 29 then 5 else 6

def levelAt (m l : Nat) : Level where
  rate := if m = 22 ∧ l = 2 then 4 else l + 1
  queries := if m = 22 ∧ l = 2 then 53 else queriesAt.getD l 32
  cols := m - 7 - firstLanes m - 3 * l
  lanes := if l = 0 then firstLanes m else 4

/-- **The schedule** at m, for 22 ≤ m ≤ 35: each level folds its lanes and splits, so the next has three columns'
    bits fewer; the last level's columns are the last word's. -/
def schedule (m : Nat) : List Level := (List.range (levelsAt m)).map (levelAt m)

def lastCols (m : Nat) : Nat := (levelAt m (levelsAt m - 1)).cols

/-! ## The opening's field -/

/-- K's constant: u² = u + x. -/
class Extension (E : Type) where x : E

section field
variable {E A : Type}

instance instAddWide [Add A] : Add (Wide A) := ⟨fun a b => ⟨a.c0 + b.c0, a.c1 + b.c1⟩⟩

/-- A number of K times a number of E, word by word. -/
instance instHMulWide [HMul A E A] : HMul (Wide A) E (Wide A) := ⟨fun a s => ⟨a.c0 * s, a.c1 * s⟩⟩

/-- A number of K times a coin of K. -/
def Wide.times [Add A] [HMul A E A] [Add E] [Mul E] [Extension E] (a : Wide A) (r : Wide E) : Wide A :=
  ⟨a.c0 * r.c0 + a.c1 * r.c1 * (Extension.x : E), (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0⟩

instance instHMulWideOfAddOfMulOfExtension [Add A] [HMul A E A] [Add E] [Mul E] [Extension E] : HMul (Wide A) (Wide E) (Wide A) := ⟨Wide.times⟩
instance instMulWideOfAddOfExtension [Add E] [Mul E] [Extension E] : Mul (Wide E) := ⟨Wide.times⟩
instance instOfNatWideOfNatNat [OfNat E 0] : OfNat (Wide E) 0 := ⟨⟨0, 0⟩⟩
instance instOfNatWideOfNatNat_1 [OfNat E 0] [OfNat E 1] : OfNat (Wide E) 1 := ⟨⟨1, 0⟩⟩

def Wide.u [OfNat E 0] [OfNat E 1] : Wide E := ⟨0, 1⟩
def Wide.ofE [OfNat E 0] (a : E) : Wide E := ⟨a, 0⟩

/-- A coin as a sent number. -/
def Wide.lift [Sent E A] (a : Wide E) : Wide A := ⟨(Sent.zero E : A) + a.c0, (Sent.zero E : A) + a.c1⟩

def Said.add [Add A] (m n : Said A) : Said A := (m.1 + n.1, m.2 + n.2)
end field

/-! ## The domain: the novel basis's normalisers and its polynomials at a row's point -/
section domain
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E]

/-- The first k subspace polynomials' steps from y: y ← y² + sv[j]·y. -/
def sIter (sv : List E) : Nat → E → E
  | 0, y => y
  | k + 1, y => let z := sIter sv k y; z * z + sv.getD k 0 * z

/-- The normalisers s_i(v_i), i < n; `ω q` is the domain's q-th point, `ω (2^i)` the basis vector v_i. -/
def svTable (ω : Nat → E) : Nat → List E
  | 0 => []
  | n + 1 => let sv := svTable ω n; sv ++ [sIter sv n (ω (2 ^ n))]

def whatsGo (sv : List E) : Nat → Nat → E → List E → List E
  | 0, _, _, out => out
  | fuel + 1, i, s, out => whatsGo sv fuel (i + 1) (s * s + sv.getD i 0 * s) (out ++ [s * (sv.getD i 0)⁻¹])

/-- Ŵ_i(ω_q), i < n. -/
def whats (ω : Nat → E) (sv : List E) (q n : Nat) : List E := whatsGo sv n 0 (ω q) []
end domain

/-! ## The paths -/
section paths
variable {Digest : Type} (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)

/-- The digest a path climbs to from `acc` at index `idx`, leaf side first. -/
def climb : Digest → Nat → List Digest → Digest
  | acc, _, [] => acc
  | acc, idx, s :: rest => climb (if idx % 2 = 0 then node acc s else node s acc) (idx / 2) rest

/-- A query at `pos` opens: its row has `lanes` words, its salt `saltBits` bits, and its leaf climbs its d − c siblings to
    its entry of the cap. -/
def opens [DecidableEq Digest] (cap : List Digest) (c d lanes pos : Nat) (row : List Word) (salt : List Bool) (path : List Digest) : Bool :=
  row.length == lanes && path.length == d - c && salt.length == saltBits &&
    match cap[pos >>> (d - c)]? with
    | some e => decide (climb node (leaf row salt) pos path = e)
    | none => false

/-- **The paths of a level**, its rows `width` words: the cap has 2^c entries, and every query opens to it; salted
    schemes only. -/
def pathsAt [DecidableEq Digest] (width : Nat) (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest) :
    Bool :=
  cap.length == 2 ^ lv.cap && o.rows.length == pos.length && o.salts.length == pos.length &&
    o.paths.length == pos.length &&
    ((pos.zip (o.rows.zip (o.salts.zip o.paths))).all fun (p, row, salt, path) =>
      opens node leaf saltBits cap lv.cap lv.d width p row salt path)

/-- The paths of a level whose rows are its 2^lanes lanes. -/
def paths [DecidableEq Digest] (lv : Level) (cap : List Digest) (pos : List Nat) (o : Queried Digest) : Bool :=
  pathsAt node leaf saltBits (2 ^ lv.lanes) lv cap pos o

/-- **Every level's paths**, level l's rows `width l lv` words, from each level's cap and positions. -/
def opened [DecidableEq Digest] (width : Nat → Level → Nat) (levels : List (Level × List Digest × List Nat))
    (o : Openings Digest) : Bool :=
  levels.zipIdx.all fun ((lv, cp, ps), l) => pathsAt node leaf saltBits (width l lv) lv cp ps (o.getD l ⟨[], [], []⟩)
end paths

/-! ## The check's pieces, in the order the verifier runs them -/
section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  {Digest : Type}

/-- **A lane round**: the claim at the coin r of the message's polynomial. The opening sends q(0); `update` reads
    q(1) = claim + q(0). -/
def lane (claim : Wide A) (m : Said A) (r : Wide E) : Wide A :=
  letI : Zero (Wide A) := ⟨⟨Sent.zero E, Sent.zero E⟩⟩
  update claim (claim + m.1, m.2) r

/-- **The lane rounds**: from the claim and its message, each coin, then the message after it. -/
def lanes : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A
  | s, m :: ms, r :: rs => lanes (lane s.1 s.2 r, m) ms rs
  | s, _, _ => s

/-- **A batch**: a claim of value y and message m, at the coin β, joined to the running one. -/
def join (s : Wide A × Said A) (y : Wide A) (m : Said A) (β : E) : Wide A × Said A :=
  (s.1 + y * β, s.2.add (m.1 * β, m.2 * β))

/-- The query positions: stratum by stratum, slot s of stratum c is s·2^(d−c) plus the low d − c bits of its coin,
    read by `low`. -/
def positions (low : E → Nat) (lv : Level) (coins : List E) : List Nat :=
  let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
  (slots.zip coins).map fun ((c, s), coin) => (s <<< (lv.d - c)) ||| low coin % 2 ^ (lv.d - c)

/-- eq over a list of coordinates, the lowest bit first. -/
def eqList {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] (point : List F) (u : Nat) : F :=
  eqAt (n := point.length) (fun j => point.get j) u

/-- **The queries' sum**: each opened row folded by the level's lane coins, then the rows by the consistency coins. -/
def enforced (pack : Word → E) (fold : List (Wide E)) (alpha : List E) (rows : List (List Word)) : Wide E :=
  rows.zipIdx.foldl (fun e (row, j) =>
    e + (row.zipIdx.foldl (fun acc (w, l) => acc + eqList fold l * pack w) (0 : Wide E)) * eqList alpha j) (0 : Wide E)

/-- An out-of-domain point, with the level it binds: none for level 0's. -/
structure Sample (E : Type) where (point : List E) (β : E) (split : Option Nat)

/-- A level's queries as the last word's weight reads them. -/
structure Consistency (E : Type) where (cols : Nat) (positions : List Nat) (alpha : List E) (β : E) (start : Nat)

/-- `1 + c·(1 + u)`: the weight of a split bit at its coin c. -/
def cff (c : Wide E) : Wide E := 1 + c * (1 + Wide.u)

/-- The batched basis b at a point of K, its coordinates the table's bits, the lowest first. -/
def basisAt (n : Nat) (b : Nat → E) (point : List (Wide E)) : Wide E :=
  let weights := eqTable point.get
  (List.range (2 ^ n)).foldl (fun acc y =>
    acc + weights[y % 2 ^ point.length]'(Nat.mod_lt _ (Nat.two_pow_pos _)) * b y) (0 : Wide E)

omit [Inv E] in
theorem basisAt_sum (n : Nat) (b : Nat → E) (point : List (Wide E)) :
    basisAt n b point = (List.range (2 ^ n)).foldl (fun acc y => acc + eqList point y * b y) (0 : Wide E) := by
  simp only [basisAt, eqTable_mod]; rfl

/-- **The last word's weight** at y: the basis, the out-of-domain samples' and the queries' weights, each at the
    coins that folded what it reads. `initial` is level 0's lane coins, `levels` the others'. -/
def residual (ω : Nat → E) (n ext : Nat) (b : Nat → E) (initial : List (Wide E)) (levels : List (List (Wide E)))
    (samples : List (Sample E)) (cons : List (Consistency E)) (y : Nat) : Wide E :=
  let orig := levels.foldl (fun acc l => acc ++ l.tail) initial
  let heads := levels.map (·.headD 0)
  let prodFrom := fun (a : Nat) => (heads.drop a).foldl (fun acc c => acc * cff c) (1 : Wide E)
  let bits := (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide E) else 0
  let sv := svTable ω (n + 1)
  let ood := fun (o : Sample E) =>
    let (fixed, scale) := match o.split with
      | none => (orig, prodFrom 0)
      | some s => ((levels.drop s).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) [], prodFrom (s + 1))
    let head := (List.range fixed.length).foldl (fun acc t =>
      acc * (1 + Wide.ofE (o.point.getD t 0) + fixed.getD t 0)) (1 : Wide E)
    let tail := (List.range ext).foldl (fun acc j =>
      let zj := o.point.getD (fixed.length + j) 0
      acc * (if (y >>> j) % 2 = 1 then zj else 1 + zj)) (1 : E)
    head * scale * o.β * tail
  let query := fun (cs : Consistency E) =>
    let fixed := (levels.drop cs.start).foldl (fun acc l => acc ++ l.tail) []
    let add := cs.positions.zipIdx.foldl (fun acc (p, j) =>
      let wh := whats ω sv p cs.cols
      let pj := (List.range fixed.length).foldl (fun acc i =>
        acc * (1 + fixed.getD i 0 * Wide.ofE (1 + wh.getD i 0))) (1 : Wide E)
      let tj := (List.range ext).foldl (fun acc i =>
        if (y >>> i) % 2 = 1 then acc * wh.getD (fixed.length + i) 0 else acc) (1 : E)
      acc + pj * eqList cs.alpha j * tj) (0 : Wide E)
    add * prodFrom cs.start * cs.β
  let r := samples.foldl (fun r o => r + ood o) (basisAt n b (orig ++ bits) * prodFrom 0)
  cons.foldl (fun r cs => r + query cs) r

/-- **The last equation**: the word, two words a number, against its weight, is the claim. -/
def lastEquation (ext : Nat) (weight : Nat → Wide E) (word : List A) (claim : Wide A) : List (Equation A) :=
  letI : OfNat (Wide A) 0 := ⟨⟨Sent.zero E, Sent.zero E⟩⟩
  let lhs := (List.range (2 ^ ext)).foldl (fun acc y =>
    acc + (⟨word.getD (2 * y) (Sent.zero E), word.getD (2 * y + 1) (Sent.zero E)⟩ : Wide A) * weight y) 0
  [(lhs.c0, claim.c0), (lhs.c1, claim.c1)]

/-- What the check carries through the levels: the claim and its message, the levels' lane coins, and the samples
    and queries the last weight reads. -/
structure Carried (E A : Type) where
  (claim : Wide A × Said A)
  (levels : List (List (Wide E)))
  (samples : List (Sample E))
  (cons : List (Consistency E))

variable (ω : Nat → E) (pack : Word → E) (low : E → Nat)

/-- **Level 0's start**: its out-of-domain value, batched into T, and the first message. -/
def begin (T : A) (value : A) (first : Said A) (point : List E) (β : E) : Carried E A :=
  ⟨(⟨T, Sent.zero E⟩ + (⟨value, Sent.zero E⟩ : Wide A) * β, first), [], [⟨point, β, none⟩], []⟩

/-- **A level's queries**: their positions, and the sum they enforce, batched with the message m when there is one. -/
def query (l : Nat) (lv : Level) (fold : List (Wide E)) (o : Queried Digest) (c : QueryCoins E) (m : Option (Said A))
    (s : Carried E A) : Carried E A × List Nat :=
  let pos := positions low lv c.queries
  let e := Wide.lift (enforced pack fold c.alpha o.rows)
  let claim := match m with
    | some m => join s.claim e m c.batch
    | none => (s.claim.1 + e * c.batch, s.claim.2)
  (⟨claim, s.levels, s.samples, s.cons ++ [⟨lv.cols, pos, c.alpha, c.batch, l⟩]⟩, pos)

/-- **A level below the last**: its lane rounds, the next table's two samples, and its queries. -/
def level (l : Nat) (lv : Level) (f : Fold Digest A) (c : FoldCoins E) (o : Queried Digest)
    (s : Carried E A) : Carried E A × List Nat :=
  let claim := lanes s.claim f.rounds c.rounds
  let s := { s with claim := claim, levels := if l = 0 then s.levels else s.levels ++ [c.rounds] }
  let s := (f.samples.zip c.samples).foldl (fun s ((y, m), (z, β)) =>
    { s with claim := join s.claim ⟨y, Sent.zero E⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }) s
  query pack low l lv c.rounds o c.query (some f.batch) s

/-- **The opening's check from level 0's start**, at the schedule `sch`: the levels below the last, the last level
    and its word. It gives the last equation; that the lists have the schedule's lengths; and each level with its cap
    and its queries' positions, whose paths `opened` verifies. -/
def checkFrom (sch : List Level) (S : Constraints) (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A)
    (c : OpeningCoins E) (o : Openings Digest) (start : Carried E A) :
    List (Equation A) × Bool × List (Level × List Digest × List Nat) :=
  let n := S.m - 7
  let ext := lastCols S.m
  let R := sch.length - 1
  let (s, caps, pos) := ((List.range R).zip (r.folds.zip c.folds)).foldl (fun (s, caps, pos) (l, f, fc) =>
    let (s, p) := level pack low l (sch.getD l ⟨0, 0, 0, 0⟩) f fc (o.getD l ⟨[], [], []⟩) s
    (s, caps ++ [f.cap], pos ++ [p])) (start, [cap], [])
  let s := { s with claim := lanes s.claim r.last c.rounds, levels := s.levels ++ [c.rounds] }
  let (s, p) := query pack low R (sch.getD R ⟨0, 0, 0, 0⟩) c.rounds (o.getD R ⟨[], [], []⟩) c.query none s
  let initial := (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds
  let weight := residual ω n ext (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) initial s.levels
    s.samples s.cons
  let shapes := r.folds.length == R && c.folds.length == R && o.length == R + 1 && r.last.length == 4 &&
    r.word.length == 2 ^ (ext + 1) && r.folds.all (·.samples.length == 2)
  (lastEquation ext weight r.word s.claim.1, shapes, sch.zip (caps.zip (pos ++ [p])))

/-- **The opening's check**: level 0's start, then `checkFrom` at the schedule. Its equations are the last one's; its
    bit, that the lists have the schedule's lengths and every path verifies, each row its level's lanes. -/
def checkOpening [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints)
    (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A) (c : OpeningCoins E) (o : Openings Digest) :
    List (Equation A) × Bool :=
  let (eqs, shapes, levels) := checkFrom ω pack low (schedule S.m) S cap b r c o
    (begin b.total r.value r.first c.point c.batch)
  (eqs, shapes && opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o)

end check

end Constructions.FlockTyped
