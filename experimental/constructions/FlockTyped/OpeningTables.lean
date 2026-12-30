import constructions.FlockTyped.Opening
import constructions.FlockTyped.Memo

/-! The opening's check with the last word's weight computed in parts: what does not depend on the entry y once
(`residualParts`), then each y from them (`ResidualParts.at`). At y the batched basis's point ends in y's bits, so it
reads the slice of the basis at y alone, where `basisAt` reads all of it for every y. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- What the last word's weight reads at every y: the coins that folded the original table, their weights, the splits'
    product; a sample's fixed factor and its other coordinates, numbered; and a level's queries, each its fixed factor
    and its subspace values at y's bits, with their two factors. -/
structure ResidualParts (E : Type) where
  (orig : List (Wide E))
  (weights : Vector (Wide E) (2 ^ orig.length))
  (split : Wide E)
  (samples : List (Wide E × List (Nat × E)))
  (cons : List (List (Wide E × List (Nat × E)) × Wide E × E))

section residual
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]

/-- `residual`'s parts, computed once. -/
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
  ⟨orig, eqTable orig.get, prodFrom 0, samples.map sample, cons.map query⟩

/-- The slice of the basis b at y, summed at the weights of the coordinates below it. -/
def basisSlice {len : Nat} (b : Nat → E) (weights : Vector (Wide E) (2 ^ len)) (y : Nat) : Wide E :=
  (List.range (2 ^ len)).foldl (fun acc u => acc + entryMod weights u * b (u + 2 ^ len * y)) 0

/-- The basis b at the point `orig` followed by y's bits, from the table of `orig`'s weights: a slice, where the point has
    the basis's length. -/
def basisBits (n ext : Nat) (b : Nat → E) (orig : List (Wide E)) (weights : Vector (Wide E) (2 ^ orig.length)) (y : Nat) : Wide E :=
  if orig.length + ext = n ∧ y < 2 ^ ext then basisSlice b weights y else
    basisAt n b (orig ++ (List.range ext).map fun j => if (y >>> j) % 2 = 1 then (1 : Wide E) else 0)

/-- **`residual` at y, from its parts.** -/
def ResidualParts.at (r : ResidualParts E) (n ext : Nat) (b : Nat → E) (y : Nat) : Wide E :=
  let out := r.samples.foldl (fun out (scale, zs) =>
    out + scale * zs.foldl (fun acc (j, zj) => acc * (if (y >>> j) % 2 = 1 then zj else 1 + zj)) (1 : E)) (basisBits n ext b r.orig r.weights y * r.split)
  r.cons.foldl (fun out (queries, split, β) =>
    out + queries.foldl (fun acc (pj, wh) =>
      acc + pj * wh.foldl (fun acc (i, w) => if (y >>> i) % 2 = 1 then acc * w else acc) (1 : E)) (0 : Wide E) * split * β) out

end residual

section check
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A] {Digest : Type}
  (ω : Nat → E) (pack : Word → E) (low : E → Nat)

/-- `checkFrom`, the last weight from its parts. -/
def checkFromTables (sch : List Level) (S : Constraints) (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A)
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
  let weight := (residualParts ω n ext initial s.levels s.samples s.cons).at n ext
    (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
  let shapes := r.folds.length == R && c.folds.length == R && o.length == R + 1 && r.last.length == 4 &&
    r.word.length == 2 ^ (ext + 1) && r.folds.all (·.samples.length == 2)
  (lastEquation ext weight r.word s.claim.1, shapes, sch.zip (caps.zip (pos ++ [p])))

/-- `checkOpening`, the last weight from its parts. -/
def checkOpeningTables [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
    (S : Constraints) (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A) (c : OpeningCoins E)
    (o : Openings Digest) : List (Equation A) × Bool :=
  let (eqs, shapes, levels) := checkFromTables ω pack low (schedule S.m) S cap b r c o
    (begin b.total r.value r.first c.point c.batch)
  (eqs, shapes && opened node leaf saltBits (fun _ lv => 2 ^ lv.lanes) levels o)

end check

end Constructions.FlockTyped
