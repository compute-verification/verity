import constructions.FlockTyped.Session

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

instance [Add A] : Add (Wide A) := ⟨fun a b => ⟨a.c0 + b.c0, a.c1 + b.c1⟩⟩

/-- A number of K times a number of E, word by word. -/
instance [HMul A E A] : HMul (Wide A) E (Wide A) := ⟨fun a s => ⟨a.c0 * s, a.c1 * s⟩⟩

/-- A number of K times a coin of K. -/
def Wide.times [Add A] [HMul A E A] [Add E] [Mul E] [Extension E] (a : Wide A) (r : Wide E) : Wide A :=
  ⟨a.c0 * r.c0 + a.c1 * r.c1 * (Extension.x : E), (a.c0 + a.c1) * (r.c0 + r.c1) + a.c0 * r.c0⟩

instance [Add A] [HMul A E A] [Add E] [Mul E] [Extension E] : HMul (Wide A) (Wide E) (Wide A) := ⟨Wide.times⟩
instance [Add E] [Mul E] [Extension E] : Mul (Wide E) := ⟨Wide.times⟩
instance [OfNat E 0] : OfNat (Wide E) 0 := ⟨⟨0, 0⟩⟩
instance [OfNat E 0] [OfNat E 1] : OfNat (Wide E) 1 := ⟨⟨1, 0⟩⟩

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
variable (node : Root → Root → Root) (leaf : List Word → List Bool → Root) (saltBits : Nat)

/-- Two digests agree. -/
def agree (a b : Root) : Bool := (List.finRange 512).all fun i => a i == b i

/-- The digest a path climbs to from `acc` at index `idx`, leaf side first. -/
def climb : Root → Nat → List Root → Root
  | acc, _, [] => acc
  | acc, idx, s :: rest => climb (if idx % 2 = 0 then node acc s else node s acc) (idx / 2) rest

/-- A query at `pos` opens: its row has `lanes` words, its salt `saltBits` bits, and its leaf climbs its d − c siblings to
    its entry of the cap. -/
def opens (cap : List Root) (c d lanes pos : Nat) (row : List Word) (salt : List Bool) (path : List Root) : Bool :=
  row.length == lanes && path.length == d - c && salt.length == saltBits &&
    match cap[pos >>> (d - c)]? with
    | some e => agree (climb node (leaf row salt) pos path) e
    | none => false

/-- **The paths of a level**: the cap has 2^c entries, and every query opens to it. -/
def paths (lv : Level) (cap : List Root) (pos : List Nat) (o : Queried) : Bool :=
  cap.length == 2 ^ lv.cap && o.rows.length == pos.length && o.salts.length == pos.length &&
    o.paths.length == pos.length &&
    ((pos.zip (o.rows.zip (o.salts.zip o.paths))).all fun (p, row, salt, path) =>
      opens node leaf saltBits cap lv.cap lv.d (2 ^ lv.lanes) p row salt path)
end paths

/-! ## The check's pieces, in the order the verifier runs them -/
section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]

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
  (List.range (2 ^ n)).foldl (fun acc y => acc + eqList point y * b y) (0 : Wide E)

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
def query (l : Nat) (lv : Level) (fold : List (Wide E)) (o : Queried) (c : QueryCoins E) (m : Option (Said A))
    (s : Carried E A) : Carried E A × List Nat :=
  let pos := positions low lv c.queries
  let e := Wide.lift (enforced pack fold c.alpha o.rows)
  let claim := match m with
    | some m => join s.claim e m c.batch
    | none => (s.claim.1 + e * c.batch, s.claim.2)
  (⟨claim, s.levels, s.samples, s.cons ++ [⟨lv.cols, pos, c.alpha, c.batch, l⟩]⟩, pos)

/-- **A level below the last**: its lane rounds, the next table's two samples, and its queries. -/
def level (l : Nat) (lv : Level) (f : Fold A) (c : FoldCoins E) (o : Queried)
    (s : Carried E A) : Carried E A × List Nat :=
  let claim := lanes s.claim f.rounds c.rounds
  let s := { s with claim := claim, levels := if l = 0 then s.levels else s.levels ++ [c.rounds] }
  let s := (f.samples.zip c.samples).foldl (fun s ((y, m), (z, β)) =>
    { s with claim := join s.claim ⟨y, Sent.zero E⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }) s
  query pack low l lv c.rounds o c.query (some f.batch) s

/-- **The opening's check**: level 0's start, the levels below the last, the last level and its word. Its equations are
    the last one's; its bit, that the lists have the schedule's lengths and every path verifies. -/
def checkOpening (node : Root → Root → Root) (leaf : List Word → List Bool → Root) (saltBits : Nat) (S : Constraints)
    (cap : List Root) (b : Batched E A S) (r : OpeningResponse A) (c : OpeningCoins E) (o : Openings A) :
    List (Equation A) × Bool :=
  let sch := schedule S.m
  let n := S.m - 7
  let ext := lastCols S.m
  let R := sch.length - 1
  let start := begin b.total r.value r.first c.point c.batch
  let (s, caps, pos) := ((List.range R).zip (r.folds.zip c.folds)).foldl (fun (s, caps, pos) (l, f, fc) =>
    let (s, p) := level pack low l (sch.getD l ⟨0, 0, 0, 0⟩) f fc (o.getD l ⟨[], [], []⟩) s
    (s, caps ++ [f.cap], pos ++ [p])) (start, [cap], [])
  let s := { s with claim := lanes s.claim r.last c.rounds, levels := s.levels ++ [c.rounds] }
  let (s, p) := query pack low R (sch.getD R ⟨0, 0, 0, 0⟩) c.rounds (o.getD R ⟨[], [], []⟩) c.query none s
  let initial := (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds
  let weight := residual ω n ext (fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0) initial s.levels
    s.samples s.cons
  let shapes := r.folds.length == R && c.folds.length == R && o.length == R + 1 && r.last.length == 4 &&
    r.word.length == 2 ^ (ext + 1) && r.folds.all (·.samples.length == 2)
  (lastEquation ext weight r.word s.claim.1,
    shapes && ((sch.zip (caps.zip (pos ++ [p]))).zipIdx.all fun ((lv, cp, ps), l) =>
      paths node leaf saltBits lv cp ps (o.getD l ⟨[], [], []⟩)))

end check

/-! ## The computation's pieces, in the order the prover runs them -/
section prover
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-- What the prover folds: a word and the weight its claim is about, of `size` entries each. -/
structure Front (E : Type) where (size : Nat) (word weight : Nat → Wide E)

/-- Σ word·weight over the front: the claim it carries. -/
def Front.inner (f : Front E) : Wide E := (List.range f.size).foldl (fun acc y => acc + f.word y * f.weight y) 0

/-- The weight `more` at the coin β added to the front's. -/
def Front.join (f : Front E) (more : Nat → Wide E) (β : E) : Front E := { f with weight := fun y => f.weight y + more y * β }

/-- A word of K as the table of its words: entry 2y + b is word y's word b. -/
def splitOf (word : Nat → Wide E) : Nat → E := fun i => if i % 2 = 0 then (word (i / 2)).c0 else (word (i / 2)).c1

/-- What a level's commitment keeps to answer queries: its codeword's rows, their salts, and the tree's layers. -/
structure Committed where (rows : List (List Word)) (salts : List (List Bool)) (layers : List (List Root))

variable
  -- encode the table at the level, hash each row's leaf with its salt, build the tree: (what it keeps, its cap)
  (commit : Level → (Nat → E) → List (List Bool) → Committed × List Root)
  -- the round message of a front: its polynomial at zero and its leading coefficient
  (message : Front E → Said E)
  -- the lane rounds at the coins, the last splitting the word when asked: (the front they leave, the message after
  -- each coin)
  (rounds : Bool → Front E → List (Wide E) → Front E × List (Said E))
  -- an out-of-domain sample of the table at a point: (its weight on the word, its value)
  (sample : (Nat → E) → List E → (Nat → Wide E) × E)
  -- a level's queries of what its commitment kept, its word folded at the lane coins: (the weight of their sum on the
  -- next table, the answers)
  (ask : Level → Committed → List (Wide E) → QueryCoins E → (Nat → Wide E) × Queried)
  -- the leaves' salts of level l, from the tape
  (salts : List Bool → Nat → List (List Bool))
  (pack : Word → E)

/-- **A level below the last**: its lane rounds and split, the next table's commitment, its two samples, and this level's
    queries, each batched with its message. -/
def foldLevel (l : Nat) (lv next : Level) (tape : List Bool) (cm : Committed) (f : Front E) (c : FoldCoins E) :
    (Front E × Committed) × (Fold E × Queried) :=
  let (f, ms) := rounds true f c.rounds
  let g := splitOf f.word
  let (cm', cap) := commit next g (salts tape (l + 1))
  let (f, ys) := c.samples.foldl (fun (f, ys) (z, β) =>
    let (more, y) := sample g z
    (f.join more β, ys ++ [(y, message { f with weight := more })])) (f, [])
  let (more, o) := ask lv cm c.rounds c.query
  ((f.join more c.query.batch, cm'), (⟨ms, cap, ys, message { f with weight := more }⟩, o))

/-- **The opening**: level 0's commitment and sample, the levels below the last, and the last level, whose word is sent.
    Its first component is the openings, which are sent after every coin. -/
def opening (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E) : Openings E × OpeningResponse E :=
  let sch := schedule S.m
  let g : Nat → E := fun y => pack fun v => bit w.table (128 * y + v.val)
  let basis : Nat → E := fun y => if h : y < 2 ^ (S.m - 7) then b.basis ⟨y, h⟩ else 0
  let (cm, _) := commit (sch.getD 0 ⟨0, 0, 0, 0⟩) g (salts w.tape 0)
  let (more, value) := sample g c.point
  let f : Front E := ⟨2 ^ (S.m - 7), Wide.ofE ∘ g, fun y => Wide.ofE (basis y) + more y * c.batch⟩
  let (f, cm, folds, os) := ((List.range (sch.length - 1)).zip c.folds).foldl (fun (f, cm, folds, os) (l, fc) =>
    let ((f, cm), (fd, o)) := foldLevel commit message rounds sample ask salts l (sch.getD l ⟨0, 0, 0, 0⟩)
      (sch.getD (l + 1) ⟨0, 0, 0, 0⟩) w.tape cm f fc
    (f, cm, folds ++ [fd], os ++ [o])) (f, cm, [], [])
  let (f, last) := rounds false f c.rounds
  let (_, o) := ask (sch.getD (sch.length - 1) ⟨0, 0, 0, 0⟩) cm c.rounds c.query
  (os ++ [o], ⟨value, message f, folds, last, (List.range (2 * f.size)).map (splitOf f.word)⟩)

/-- **The commitment** of the table: level 0's cap. -/
def commitment (S : Constraints) (w : Witness S) : List Root :=
  (commit ((schedule S.m).getD 0 ⟨0, 0, 0, 0⟩) (fun y => pack fun v => bit w.table (128 * y + v.val)) (salts w.tape 0)).2

end prover

/-! ## Each piece's law, in the form of `noisyMatmul_correct` -/
section laws
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (commit : Level → (Nat → E) → List (List Bool) → Committed × List Root) (message : Front E → Said E)
  (rounds : Bool → Front E → List (Wide E) → Front E × List (Said E)) (sample : (Nat → E) → List E → (Nat → Wide E) × E)
  (ask : Level → Committed → List (Wide E) → QueryCoins E → (Nat → Wide E) × Queried)
  (salts : List Bool → Nat → List (List Bool)) (pack : Word → E)
  (node : Root → Root → Root) (leaf : List Word → List Bool → Root) (saltBits : Nat) (ω : Nat → E) (low : E → Nat)

/-- X̂_c(ω_p): the novel basis's polynomial c, of `cols` bits, at the domain's point p. -/
def xhat (sv : List E) (cols p c : Nat) : E :=
  let wh := whats ω sv p cols
  (List.range cols).foldl (fun acc i => if c.testBit i then acc * wh.getD i 0 else acc) 1

/-- The weight a level's queries put on the next table: Σ_j eq(α, j)·X̂_c(ω_pos_j) at column c, times u on a split
    word's second word. -/
def consistency (lv : Level) (pos : List Nat) (alpha : List E) (i : Nat) : Wide E :=
  let v := pos.zipIdx.foldl (fun acc (p, j) => acc + eqList alpha j * xhat ω (svTable ω (lv.cols + 1)) lv.cols p (i / 2)) 0
  if i % 2 = 0 then Wide.ofE v else Wide.u * Wide.ofE v

/-- **The lane rounds' law**: from a front's claim and message, the check's rounds on the messages the rounds send
    leave the claim and the message of the front they leave. -/
def RoundsCorrect : Prop := ∀ split (f : Front E) coins,
  let r := rounds split f coins
  lanes (A := E) (f.inner, message f) r.2 coins = (r.1.inner, message r.1)

/-- **A sample's law**: its weight is eq at its point, and its value is the table's sum against it. -/
def SampleCorrect : Prop := ∀ (n : Nat) (g : Nat → E) (z : List E),
  let r := sample g z
  r.1 = (fun y => Wide.ofE (eqList z y)) ∧ Wide.ofE r.2 = (⟨2 ^ n, Wide.ofE ∘ g, r.1⟩ : Front E).inner

/-- **A level's commitment and queries' law**: on a table and salts of the level's sizes, the answers open to the cap,
    the asked weight is the queries' consistency weight, and the sum their rows enforce is the next table's against it. -/
def AskCorrect : Prop := ∀ (lv : Level) (g : Nat → E) (ss : List (List Bool)) (fold : List (Wide E)) (c : QueryCoins E),
  ss.length = 2 ^ lv.d → (∀ s ∈ ss, s.length = saltBits) → fold.length = lv.lanes →
  let (cm, cap) := commit lv g ss
  let (more, o) := ask lv cm fold c
  let next := splitOf (foldLow lv.lanes (fun i => fold.getD i.val 0) (Wide.ofE ∘ g))
  paths node leaf saltBits lv cap (positions low lv c.queries) o = true ∧
    more = consistency ω lv (positions low lv c.queries) c.alpha ∧
    Wide.lift (A := E) (enforced pack fold c.alpha o.rows) = (⟨2 ^ (lv.cols + 1), Wide.ofE ∘ next, more⟩ : Front E).inner

/-- The coins have the schedule's lengths. -/
def OpeningCoins.Fit (S : Constraints) (c : OpeningCoins E) : Prop :=
  let sch := schedule S.m
  let fits := fun (lv : Level) (q : QueryCoins E) =>
    q.queries.length = lv.queries ∧ q.alpha.length = Nat.log2 (lv.queries - 1) + 1
  c.point.length = S.m - 7 ∧ c.folds.length = sch.length - 1 ∧
    (∀ l (h : l < c.folds.length), (c.folds.get ⟨l, h⟩).rounds.length = (sch.getD l ⟨0, 0, 0, 0⟩).lanes ∧
      (c.folds.get ⟨l, h⟩).samples.length = 2 ∧ fits (sch.getD l ⟨0, 0, 0, 0⟩) (c.folds.get ⟨l, h⟩).query) ∧
    c.rounds.length = 4 ∧ fits (sch.getD (sch.length - 1) ⟨0, 0, 0, 0⟩) c.query

/-- **The opening's law**, at the commitment: on a true batched claim and coins of the schedule's lengths, the last
    equation holds and every path verifies. The top screen's `OpeningCorrect` at `commitment` for `root`. -/
def OpeningHolds : Prop := ∀ (S : Constraints) (w : Witness S) (b : Batched E E S) (c : OpeningCoins E),
  22 ≤ S.m → S.m ≤ 35 → c.Fit S → b.Holds pack w.table →
  let r := opening commit message rounds sample ask salts pack S w b c
  let v := checkOpening ω pack low node leaf saltBits S (commitment commit salts pack S w) b r.2 c r.1
  Hold v.1 ∧ v.2 = true

end laws

end Constructions.FlockTyped
