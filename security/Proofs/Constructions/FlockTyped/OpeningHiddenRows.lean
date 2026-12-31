module

public import Proofs.Constructions.FlockTyped.OpeningCarried
public import constructions.FlockTyped.OpeningHidden

/-! The rows authenticated by the masked verifier at every level. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- The same levels supply the authenticated entries and the rows used
in the query test. Only level zero includes the four extra words. -/
theorem hidden_rows_words {F Digest : Type} [Field F] [Extension F] [DecidableEq F] [DecidableEq Digest]
    (ω : ℕ → F) (pack : Word → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (bit : (checkHidden ω pack low padding node leaf saltBits S rep cap b r k o).2.2 = true) :
    let sch := hiddenSchedule S.m
    let width := fun l (lv : Level) => 2 ^ lv.lanes + if l = 0 then extraLanes else 0
    ∃ levels, opened node leaf saltBits width levels o = true ∧
      ∀ l < sch.length,
        let lv := sch.getD l noLevel
        let q := if l < sch.length - 1 then (foldCoinsAt k.opening l).query else k.opening.query
        let pos := positions low lv q.queries
        (∃ cp, levels[l]? = some (lv, cp, pos)) ∧
        ∀ w₀ ws, RowsOn w₀ ws (entries levels o) →
          (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
          ∀ p ∈ pos, (wordAt w₀ ws l p).length = width l lv := by
  intro sch width
  simp only [checkHidden, checkHiddenOn, Bool.and_eq_true] at bit
  obtain ⟨⟨⟨⟨⟨⟨shapes, _⟩, _⟩, _⟩, _⟩, _⟩, paths⟩ := bit
  have levelsAt := fun (start : Carried F F)
      (ok : (checkFrom ω pack low sch S cap b.sums (r.folds.modifyHead fun f => { f with rounds := [] })
        r.last r.word k.opening (cutRows (2 ^ (sch.getD 0 noLevel).lanes) o) start).2.1 = true)
      (l : ℕ) (hl : l < sch.length) =>
    let sizes := checkFrom_shapes ω low pack _ _ _ _ _ _ _ _ _ _ ok
    checkFrom_level ω low pack sch S cap b.sums (r.folds.modifyHead fun f => { f with rounds := [] })
      r.last r.word k.opening (cutRows (2 ^ (sch.getD 0 noLevel).lanes) o) start l hl sizes.1 sizes.2.1
  refine ⟨_, paths, ?_⟩
  intro l hl lv q pos
  obtain ⟨cp, level⟩ := levelsAt _ shapes l hl
  exact ⟨⟨cp, level⟩, fun w₀ ws rows => opened_rows node leaf saltBits width _ o w₀ ws paths rows l lv cp pos level⟩

end Constructions.FlockTyped
