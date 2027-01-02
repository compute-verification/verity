module

public import constructions.FlockTyped.Multilinear
public import constructions.FlockTyped.Subspace
public import constructions.FlockTyped.Memo
public import constructions.FlockTyped.OpeningPaths
public import constructions.FlockTyped.Zerocheck

/-! Flock's opening. The ring switch leaves a claim Σ_y f(y)·b(y) = T on the packed table f, of 2^n words, n = m − 7.
The opening proves it of the committed table in levels. A level is a table of 2^cols columns of 2^lanes words, encoded
column by column in the novel basis and committed as a Merkle tree, of which its cap is sent. Its lane coins fold the
lowest bits of the word first, as the zerocheck's do (`halveLow`), and after each coin the prover sends the round
message of what the word and the weight leave; a level's last coin splits each folded number of K into its two words,
the next level's table. The next table's two out-of-domain values, and the sum the queries of this level enforce on
its opened rows, are batched into the claim with their messages. The last level sends its word in the clear, and one
equation on it ends the opening.

The numbers are in K = E[u]/(u² + u + x⁻¹), two words each (`Wide`); the coins are in E or in K. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-! ## The opening's field -/

/-- K's constant, u² + u: the field `x` is E's x⁻¹. -/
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

/-! ## The check's pieces, in the order the verifier runs them -/
section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  {Digest : Type}

/-- **A lane round**: the claim at the coin r of the message's polynomial. The opening sends q(0); `update` reads
    q(1) = claim + q(0). -/
def lane (claim : Wide A) (m : Said A) (r : Wide E) : Wide A :=
  letI : Zero (Wide A) := ⟨⟨Sent.zero E, Sent.zero E⟩⟩
  update claim (claim + m.1, m.2) r

/-- **The lane rounds**: from the claim and its message, each coin, then the message after it. `keep` stores each round's
    claim, for numbers that are functions and would be evaluated again at every round. -/
def lanes (s : Wide A × Said A) (ms : List (Said A)) (rs : List (Wide E)) (keep : Wide A → Wide A := id) : Wide A × Said A :=
  match ms, rs with
  | m :: ms, r :: rs => lanes (keep (lane s.1 s.2 r), m) ms rs keep
  | _, _ => s

/-- **A batch**: a claim of value y and message m, at the coin β, joined to the running one. -/
def join (s : Wide A × Said A) (y : Wide A) (m : Said A) (β : E) : Wide A × Said A :=
  (s.1 + y * β, s.2.add (m.1 * β, m.2 * β))

/-- The query positions: stratum by stratum, slot s of stratum c is s·2^(d−c) plus the low d − c bits of its coin,
    read by `low`. -/
def positions (low : E → Nat) (lv : Level) (coins : List E) : List Nat :=
  let slots := lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)
  (slots.zip coins).map fun ((c, s), coin) => (s <<< (lv.d - c)) ||| low coin % 2 ^ (lv.d - c)

namespace IOP

def rounds (sch : List Level) (c : OpeningCoins E) :=
  (List.range (sch.length - 1)).zip c.folds

def requestAt (low : E → Nat) (sch : List Level) (l : Nat) (q : QueryCoins E) :=
  let lv := sch.getD l noLevel
  (lv,positions low lv q.queries)

/-- The final query uses the last level. Every earlier query uses the
table fixed *before* the corresponding fold. -/
def requests (low : E → Nat) (sch : List Level) (c : OpeningCoins E) : List (Level × List Nat) :=
  ((rounds sch c).map fun (l,fc) => requestAt low sch l fc.query) ++
    [requestAt low sch (sch.length-1) c.query]

end IOP

/-- Each available fold supplies the cap for the next table. If the
folds end early the checker still processes the terminal query. Pair
those positions with the available levels, even on a rejected run. -/
def checkedLevels (low : E → Nat) (sch : List Level) (cap : List Digest)
    (caps : List (List Digest)) (c : OpeningCoins E) : List (Level × List Digest × List Nat) :=
  let qs := IOP.requests low sch { c with folds := c.folds.take caps.length }
  sch.zip ((cap :: caps).zip (qs.map Prod.snd))

/-- eq over a list of coordinates, the lowest bit first. -/
def eqList {F : Type} [Add F] [Mul F] [OfNat F 0] [OfNat F 1] (point : List F) (u : Nat) : F :=
  eqAt (n := point.length) (fun j => point.get j) u

/-- **The queries' sum**: each opened row folded by the level's lane coins, then the rows by the consistency coins. -/
def enforced (pack : Word → E) (fold : List (Wide E)) (alpha : List E) (rows : List (List Word)) : Wide E :=
  rows.zipIdx.foldl (fun e (row, j) =>
    e + (row.zipIdx.foldl (fun acc (w, l) => acc + eqList fold l * pack w) (0 : Wide E)) * eqList alpha j) (0 : Wide E)

namespace Lanes
open Verity.Circuit Arithmetic
open scoped Verity.Circuit.Program

/-- A base-field scalar multiplies both coordinates of the extension element. -/
def addScaled : Circuit (Pair.sum (Pair.sum Scalar)) (Pair.sum Scalar) :=
  program ((a,b),(x,y),w) do
    let (u,unused0) ← mulAdd (a,x,w)
    let (v,unused1) ← mulAdd (b,y,w)
    return ((u,v),w)

def coords (a : Wide E) : Pair.Pos → E := Sum.elim (fun _ => a.c0) (fun _ => a.c1)

def inputsScaled (x : Wide E × E) : (Pair.sum Scalar).Pos → E :=
  Sum.elim (coords x.1) (fun _ => x.2)

local instance : Zero E := ⟨0⟩

omit [OfNat E 1] [Inv E] [Extension E] in
theorem addScaled_eq (a : Wide E) (x : Wide E × E) :
    run addScaled (Sum.elim (coords a) (inputsScaled x)) ∘ Sum.inl = coords (a + x.1 * x.2) := by
  funext i
  rcases i with i | i <;>
    simp only [addScaled,mulAdd,run,Function.comp_apply,Program.run_let,Program.run_ret,Program.feed] <;>
    simp -index [← run.eq_def,runMul,runAdd,coords,inputsScaled] <;> rfl

def weighted {X : Type} (xs : List X) (term : X → Wide E × E) : Wide E :=
  collect (M := Id) (Program.scan xs.length addScaled)
    (Sum.elim (coords 0) fun (i,j) => inputsScaled (term (xs.get i)) j)
    fun out => ⟨out (.inl (.inl 0)),out (.inl (.inr 0))⟩

omit [OfNat E 1] [Inv E] [Extension E] in
theorem weighted_eq {X : Type} (xs : List X) (term : X → Wide E × E) :
    weighted xs term = xs.foldl (fun a x => a + (term x).1 * (term x).2) 0 := by
  have h := Program.run_scan_foldl (eval := @eval E _ _ _) (test := fun _ => false)
    addScaled coords (fun x => inputsScaled (term x))
    (fun a x => a + (term x).1 * (term x).2) (fun a x => addScaled_eq a (term x)) xs 0
  unfold weighted
  erw [collect_eq]
  exact congrArg (fun f => (⟨f (.inl 0),f (.inr 0)⟩ : Wide E)) h

def querySum (pack : Word → E) (fold : List (Wide E)) (alpha : List E) (rows : List (List Word)) : Wide E :=
  letI : Zero (Wide E) := ⟨⟨0,0⟩⟩
  let columns := Linear.weightTable fold
  let queries := Linear.weightTable alpha
  weighted rows.zipIdx fun (row,j) =>
    (weighted row.zipIdx (fun (w,l) => (columns l,pack w)),queries j)

@[csimp] theorem enforced_eq : @enforced = @querySum := by
  funext E _ _ _ _ _ pack fold alpha rows
  simp only [querySum,weighted_eq,Linear.weightTable_eq]
  rfl

end Lanes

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

/-- The batched basis as the last word's weight reads it: from a point, what `basisAt` gives at that point followed by y's
    bits, for each y. -/
abbrev BasisSums (E : Type) := List (Wide E) → Memo (Wide E)

/-- The sums of the basis b, each computed where it is read. -/
def sumsOf (n ext : Nat) (b : Nat → E) : BasisSums E := fun point =>
  ⟨2 ^ ext, fun y => basisAt n b (point ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide E) else 0)⟩

/-- A batched claim's basis as the opening's check reads it. -/
def Batched.sums {S : Constraints} (b : Batched E A S) : BasisSums E :=
  sumsOf (S.m - 7) (lastCols S.m) fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0

/-- What the last word's weight reads at every y, computed once: the coins that folded the original table, the splits'
    product; a sample's fixed factor and its other coordinates, numbered; and a level's queries, each its fixed factor
    and its subspace values at y's bits, with their two factors. -/
structure ResidualParts (E : Type) where
  (orig : List (Wide E))
  (split : Wide E)
  (samples : List (Wide E × List (Nat × E)))
  (cons : List (List (Wide E × List (Nat × E)) × Wide E × E))

/-- The weight's parts: `initial` is level 0's lane coins, `levels` the others', and each sample and each level's queries
    are weighed at the coins that folded what they read. -/
def residualParts (ω : Nat → E) (n ext : Nat) (initial : List (Wide E)) (levels : List (List (Wide E)))
    (samples : List (Sample E)) (cons : List (Consistency E)) : ResidualParts E :=
  let orig := levels.foldl (fun acc l => acc ++ l.tail) initial
  let heads := levels.map (·.headD 0)
  let prodFrom := fun (a : Nat) => (heads.drop a).foldl (fun acc c => acc * cff c) (1 : Wide E)
  let sv := svTable ω (n + 1)
  let sample := fun (o : Sample E) =>
    let (fixed, scale) := match o.split with
      | none => (orig, prodFrom 0)
      | some s => ((levels.drop s).foldl (fun acc l => if acc.isEmpty then l else acc ++ l.tail) [], prodFrom (s + 1))
    let head := (List.range fixed.length).foldl (fun acc t =>
      acc * (1 + Wide.ofE (o.point.getD t 0) + fixed.getD t 0)) (1 : Wide E)
    (head * scale * o.β, (List.range ext).map fun j => (j, o.point.getD (fixed.length + j) 0))
  let query := fun (cs : Consistency E) =>
    let fixed := (levels.drop cs.start).foldl (fun acc l => acc ++ l.tail) []
    (cs.positions.zipIdx.map fun (p, j) =>
      let wh := whats ω sv p cs.cols
      let pj := (List.range fixed.length).foldl (fun acc i =>
        acc * (1 + fixed.getD i 0 * Wide.ofE (1 + wh.getD i 0))) (1 : Wide E)
      (pj * eqList cs.alpha j, (List.range ext).map fun i => (i, wh.getD (fixed.length + i) 0)),
      prodFrom cs.start, cs.β)
  ⟨orig, prodFrom 0, samples.map sample, cons.map query⟩

/-- **The last word's weight** at y, from its parts: the basis, the out-of-domain samples' and the queries' weights. -/
def ResidualParts.at (r : ResidualParts E) (basis : Memo (Wide E)) (y : Nat) : Wide E :=
  let out := r.samples.foldl (fun out (scale, zs) =>
    out + scale * zs.foldl (fun acc (j, zj) => acc * (if (y >>> j) % 2 = 1 then zj else 1 + zj)) (1 : E)) (basis.fn y * r.split)
  r.cons.foldl (fun out (queries, split, β) =>
    out + queries.foldl (fun acc (pj, wh) =>
      acc + pj * wh.foldl (fun acc (i, w) => if (y >>> i) % 2 = 1 then acc * w else acc) (1 : E)) (0 : Wide E) * split * β) out

/-- The last word's weight at y, of the basis b. -/
def residual (ω : Nat → E) (n ext : Nat) (b : Nat → E) (initial : List (Wide E)) (levels : List (List (Wide E)))
    (samples : List (Sample E)) (cons : List (Consistency E)) (y : Nat) : Wide E :=
  let parts := residualParts ω n ext initial levels samples cons
  parts.at (sumsOf n ext b parts.orig) y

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
    (s : Carried E A)
    (advance : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A := fun s ms rs => lanes s ms rs) : Carried E A × List Nat :=
  let claim := advance s.claim f.rounds c.rounds
  let s := { s with claim := claim, levels := if l = 0 then s.levels else s.levels ++ [c.rounds] }
  let s := (f.samples.zip c.samples).foldl (fun s ((y, m), (z, β)) =>
    { s with claim := join s.claim ⟨y, Sent.zero E⟩ m β, samples := s.samples ++ [⟨z, β, some l⟩] }) s
  query pack low l lv c.rounds o c.query (some f.batch) s

/-- **A fold sends its level's lane messages**: at level l of the schedule `sch`, its round messages number the level's
    lanes, one for each lane coin. -/
def Fold.Sends (sch : List Level) (f : Fold Digest A) (l : Nat) : Bool := f.rounds.length == (sch.getD l noLevel).lanes

/-- **The opening's check from level 0's start**, at the schedule `sch`: the levels below the last, the last level's
    messages and its word, the basis read by its sums. It gives the last equation; the shapes; and each level with its
    cap and its queries' positions, whose paths `opened` verifies. The shapes test every list of the response whose
    length a phase reads against the schedule: the folds, their samples and, from level 1 on, their round messages
    (`Fold.Sends`), the last level's messages and the word; level 0's round messages are its caller's to test. -/
def checkFrom (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest A)) (last : List (Said A)) (word : List A) (c : OpeningCoins E) (o : Openings Digest) (start : Carried E A)
    (advance : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A := fun s ms rs => lanes s ms rs)
    (finish : Nat → (Nat → Wide E) → List A → Wide A → List (Equation A) := lastEquation) :
    List (Equation A) × Bool × List (Level × List Digest × List Nat) :=
  let n := S.m - 7
  let ext := lastCols S.m
  let R := sch.length - 1
  let (s, caps, pos) := ((List.range R).zip (folds.zip c.folds)).foldl (fun (s, caps, pos) (l, f, fc) =>
    let (s, p) := level pack low l (sch.getD l noLevel) f fc (o.getD l ⟨[], [], []⟩) s advance
    (s, caps ++ [f.cap], pos ++ [p])) (start, [cap], [])
  let s := { s with claim := advance s.claim last c.rounds, levels := s.levels ++ [c.rounds] }
  let (s, p) := query pack low R (sch.getD R noLevel) c.rounds (o.getD R ⟨[], [], []⟩) c.query none s
  let initial := (c.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds
  let parts := residualParts ω n ext initial s.levels s.samples s.cons
  let weight := parts.at (basis parts.orig)
  let shapes := folds.length == R && c.folds.length == R && o.length == R + 1 && last.length == 4 &&
    word.length == 2 ^ (ext + 1) && folds.all (·.samples.length == 2) &&
    (folds.zipIdx.drop 1).all fun (f, l) => f.Sends sch l
  (finish ext weight word s.claim.1, shapes, sch.zip (caps.zip (pos ++ [p])))

private theorem foldl_tails_eq {σ α β γ : Type} (f : σ × List β × List γ → α → σ × List β × List γ) (g : α → β) (h : α → γ)
    (step : ∀ acc a, (f acc a).2.1 = acc.2.1 ++ [g a] ∧ (f acc a).2.2 = acc.2.2 ++ [h a]) :
    ∀ (l : List α) (init : σ × List β × List γ),
      (l.foldl f init).2.1 = init.2.1 ++ l.map g ∧ (l.foldl f init).2.2 = init.2.2 ++ l.map h
  | [], _ => by simp
  | a :: l, init => by
    rw [List.foldl_cons, (foldl_tails_eq f g h step l _).1, (foldl_tails_eq f g h step l _).2, (step init a).1,
      (step init a).2]
    simp

private theorem visited {I F C L D P : Type} (cap : F → D) (pos : I × C → P)
    (last : P) (is : List I) (fs : List F) (cs : List C) (sch : List L) (root : D) :
    let steps := is.zip (fs.zip cs)
    sch.zip ((root :: steps.map (fun x => cap x.2.1)).zip ((steps.map fun x => pos (x.1,x.2.2)) ++ [last])) =
      sch.zip ((root :: fs.map cap).zip (((is.zip (cs.take fs.length)).map pos) ++ [last])) := by
  induction is generalizing fs cs sch root with
  | nil => cases sch <;> simp
  | cons i is ih =>
    cases sch with
    | nil => simp
    | cons l sch =>
      cases fs with
      | nil => simp
      | cons f fs =>
        cases cs with
        | nil => simp
        | cons c cs =>
          simpa using congrArg (List.cons (l, root, pos (i,c))) (ih fs cs sch (cap f))

/-- Authentication depends only on the caps and challenges. This holds
for every implementation of the arithmetic, even on malformed inputs. -/
theorem checkFrom_levels (sch : List Level) (S : Constraints) (cap : List Digest) (basis : BasisSums E)
    (folds : List (Fold Digest A)) (last : List (Said A)) (word : List A) (c : OpeningCoins E) (o : Openings Digest)
    (start : Carried E A)
    (advance : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A)
    (finish : Nat → (Nat → Wide E) → List A → Wide A → List (Equation A)) :
    (checkFrom ω pack low sch S cap basis folds last word c o start advance finish).2.2 =
      checkedLevels low sch cap (folds.map (·.cap)) c := by
  unfold checkFrom
  dsimp only
  rw [(foldl_tails_eq _ (fun x => x.2.1.cap) (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries)
    (fun acc a => ⟨rfl, rfl⟩) _ _).1, (foldl_tails_eq _ (fun x => x.2.1.cap)
      (fun x => positions low (sch.getD x.1 noLevel) x.2.2.query.queries) (fun acc a => ⟨rfl, rfl⟩) _ _).2]
  simp only [checkedLevels, IOP.requests, IOP.rounds, IOP.requestAt, List.length_map, List.map_append,
    List.map_cons, List.map_nil, List.map_map, Function.comp_def]
  exact visited (fun f : Fold Digest A => f.cap)
    (fun x : Nat × FoldCoins E => positions low (sch.getD x.1 noLevel) x.2.query.queries)
    _ _ folds c.folds sch cap

abbrev CheckTables (Digest : Type) := List (Level × List Digest × List Nat) → Bool

def checkOpeningWith (S : Constraints)
    (cap : List Digest) (total : A) (basis : BasisSums E) (r : OpeningResponse Digest A) (c : OpeningCoins E)
    (o : Openings Digest) (sch : List Level := schedule S.m)
    (advance : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A := fun s ms rs => lanes s ms rs)
    (finish : Nat → (Nat → Wide E) → List A → Wide A → List (Equation A) := lastEquation)
    (tables : CheckTables Digest) : List (Equation A) × Bool :=
  let (eqs, shapes, levels) := checkFrom ω pack low sch S cap basis r.folds r.last r.word c o
    (begin total r.value r.first c.point c.batch) advance finish
  (eqs, shapes && tables levels &&
    (r.folds.zipIdx.take 1).all fun (f, l) => f.Sends sch l)

/-- **The opening's check** of a claim given by its total and its basis's sums: level 0's start, then `checkFrom` at the
    schedule. Its equations are the last one's; its bit, that every list of the response whose length a phase reads
    has the schedule's length, level 0's round messages among them (`Fold.Sends`), and every path verifies, each row
    its level's lanes. -/
def checkOpeningOn [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints)
    (cap : List Digest) (total : A) (basis : BasisSums E) (r : OpeningResponse Digest A) (c : OpeningCoins E)
    (o : Openings Digest) (sch : List Level := schedule S.m)
    (advance : Wide A × Said A → List (Said A) → List (Wide E) → Wide A × Said A := fun s ms rs => lanes s ms rs)
    (finish : Nat → (Nat → Wide E) → List A → Wide A → List (Equation A) := lastEquation)
    (authenticate : CheckPath Digest := opens node leaf saltBits) : List (Equation A) × Bool :=
  checkOpeningWith ω pack low S cap total basis r c o sch advance finish fun levels =>
    opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o authenticate

/-- The opening's check of a batched claim. -/
def checkOpening [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat) (S : Constraints)
    (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A) (c : OpeningCoins E) (o : Openings Digest) :
    List (Equation A) × Bool :=
  checkOpeningOn ω pack low node leaf saltBits S cap b.total b.sums r c o

end check

end Constructions.FlockTyped
