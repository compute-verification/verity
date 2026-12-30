import constructions.FlockTyped.Opening

/-! The opening's check as one text: `checkOpening` is `checkFrom` from level 0's start at the schedule, every path
verified at its level's lanes (`checkOpening_body`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] {A : Type} [Sent E A]
  {Digest : Type} [DecidableEq Digest] (ω : Nat → E) (pack : Word → E) (low : E → Nat)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)

theorem checkOpening_body (S : Constraints) (cap : List Digest) (b : Batched E A S) (r : OpeningResponse Digest A)
    (c : OpeningCoins E) (o : Openings Digest) :
    checkOpening ω pack low node leaf saltBits S cap b r c o =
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
      let weight := residual ω n ext (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) initial s.levels
        s.samples s.cons
      let shapes := r.folds.length == R && c.folds.length == R && o.length == R + 1 && r.last.length == 4 &&
        r.word.length == 2 ^ (ext + 1) && r.folds.all (·.samples.length == 2)
      (lastEquation ext weight r.word s.claim.1,
        shapes && ((sch.zip (caps.zip (pos ++ [p]))).zipIdx.all fun ((lv, cp, ps), l) =>
          paths node leaf saltBits lv cp ps (o.getD l ⟨[], [], []⟩))) := rfl

end Constructions.FlockTyped
