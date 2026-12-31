module

public import Proofs.Constructions.FlockTyped.DrawsBack

/-! The opening's levels below the last as the prover computes them, one at a time: a level at its two samples
(`foldLevel_two`), and the levels a fold of it (`levelStep`, `levelsFrom_eq`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-! ## A level's lanes -/

section lanes
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Extension E]

theorem Front.length_rounds (split : Bool) : ∀ (f : Front E) (rs : List (Wide E)), (f.rounds split rs).2.length = rs.length
  | _, [] => rfl
  | f, r :: rs => by
    rw [Front.rounds_cons]
    simp only [List.length_cons, Front.length_rounds split _ rs]

end lanes

/-! ## A level below the last, and the levels -/

section levels
variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [Inhabited Digest]
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (low : E → Nat)
  (saltBits : Nat) (unpack : E → Word)

/-- A level below the last at its two samples, in the order it computes. -/
theorem foldLevel_two (sch : List Level) (l : Nat) (tape : List Bool) (cm : Committed Digest) (f : Front E)
    (rs : List (Wide E)) (z₀ z₁ : List E) (β₀ β₁ : E) (q : QueryCoins E) :
    foldLevel ω node leaf low saltBits unpack sch l tape cm f ⟨rs, [(z₀, β₀), (z₁, β₁)], q⟩ =
      let ra := f.rounds true rs
      let cm' := commitLevel ω node leaf unpack (sch.getD (l + 1) noLevel) ra.1.table (saltsAt saltBits sch tape (l + 1))
      let s₀ := sample ra.1.table z₀
      let f₁ := ra.1.join s₀.1 β₀
      let s₁ := sample f₁.table z₁
      let f₂ := f₁.join s₁.1 β₁
      let a := ask ω low (sch.getD l noLevel) cm q
      ((f₂.join a.1 q.batch, cm'.1), (⟨ra.2, cm'.2, [(s₀.2, ({ ra.1 with weight := s₀.1 } : Front E).message),
        (s₁.2, ({ f₁ with weight := s₁.1 } : Front E).message)], ({ f₂ with weight := a.1 } : Front E).message⟩, a.2)) := by
  simp only [foldLevel, List.foldl_cons, List.foldl_nil, Front.tabled_eq, List.nil_append, List.cons_append]

/-- One level of `levelsFrom`'s fold. -/
def levelStep (sch : List Level) (tape : List Bool)
    (s : Front E × Committed Digest × List (Fold Digest E) × Openings Digest) (p : Nat × FoldCoins E) :
    Front E × Committed Digest × List (Fold Digest E) × Openings Digest :=
  let r := foldLevel ω node leaf low saltBits unpack sch p.1 tape s.2.1 s.1 p.2
  (r.1.1, r.1.2, s.2.2.1 ++ [r.2.1], s.2.2.2 ++ [r.2.2])

theorem levelsFrom_eq (sch : List Level) (tape : List Bool) (f : Front E) (cm : Committed Digest)
    (folds : List (FoldCoins E)) :
    levelsFrom ω node leaf low saltBits unpack sch tape f cm folds =
      ((List.range (sch.length - 1)).zip folds).foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], []) :=
  rfl

theorem levelStep_folds (sch : List Level) (tape : List Bool) : ∀ (xs : List (Nat × FoldCoins E)) f cm acc os,
    (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, acc, os)).2.2.1 =
      acc ++ (xs.foldl (levelStep ω node leaf low saltBits unpack sch tape) (f, cm, [], [])).2.2.1
  | [], _, _, _, _ => by simp
  | x :: xs, f, cm, acc, os => by
    simp only [List.foldl_cons, levelStep]
    rw [levelStep_folds sch tape xs _ _ (acc ++ _), levelStep_folds sch tape xs _ _ ([] ++ _)]
    simp

theorem drawCount_laneTurns (m l bits : Nat) : drawCount (laneTurns m l bits) = lanesAt m l := by
  have := lanesAt_pos m l
  rw [laneTurns, drawCount_draw, drawCount_rounds]
  omega

theorem sendCount_laneTurns (m l bits : Nat) : sendCount (laneTurns m l bits) = lanesAt m l - 1 := by
  rw [laneTurns, sendCount_draw, sendCount_rounds]

end levels

end Constructions.FlockTyped
