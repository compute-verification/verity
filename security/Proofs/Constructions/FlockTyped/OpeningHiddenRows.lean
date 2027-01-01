module

public import Proofs.Constructions.FlockTyped.OpeningAgreement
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
    let folds := r.folds.modifyHead fun f => { f with rounds := [] }
    let levels := checkedLevels low sch cap folds k.opening
    opened node leaf saltBits width levels o = true ∧
      ∀ l < sch.length,
        let lv := sch.getD l noLevel
        let q := if l < sch.length - 1 then (foldCoinsAt k.opening l).query else k.opening.query
        let pos := positions low lv q.queries
        (∃ cp, levels[l]? = some (lv, cp, pos)) ∧
        ∀ w₀ ws, RowsOn w₀ ws (entries levels o) →
          (o.getD l ⟨[], [], []⟩).rows = pos.map (wordAt w₀ ws l) ∧
          ∀ p ∈ pos, (wordAt w₀ ws l p).length = width l lv := by
  intro sch width folds levels
  simp only [checkHidden, checkHiddenOn, checkHiddenWith, Bool.and_eq_true] at bit
  obtain ⟨⟨⟨⟨⟨⟨shapes, _⟩, _⟩, _⟩, _⟩, _⟩, paths⟩ := bit
  obtain ⟨rf, cf, _, _⟩ := checkFrom_shapes ω low pack sch S cap b.sums folds r.last r.word k.opening
    (cutRows (2 ^ (sch.getD 0 noLevel).lanes) o) _ shapes
  rw [checkFrom_levels] at paths
  refine ⟨paths, ?_⟩
  intro l hl lv q pos
  obtain ⟨cp, level⟩ := checked_level low sch cap folds k.opening l hl rf cf
  exact ⟨⟨cp, level⟩, fun w₀ ws rows => opened_rows node leaf saltBits width _ o w₀ ws paths rows l lv cp pos level⟩

/-- On the complement of the two recovery events, the rows used by
the masked verifier are precisely the words extracted from reruns
under the initial cap and the successive caps sent in the folds. -/
theorem hidden_rows_recovered {F Digest : Type} [Field F] [Extension F] [DecidableEq F] [DecidableEq Digest]
    (ω : ℕ → F) (pack : Word → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (pool : ℕ → List (Entry Digest))
    (bit : (checkHidden ω pack low padding node leaf saltBits S rep cap b r k o).2.2 = true) :
    let sch := hiddenSchedule S.m
    let width := fun l (lv : Level) => 2 ^ lv.lanes + if l = 0 then extraLanes else 0
    let folds := r.folds.modifyHead fun f => { f with rounds := [] }
    let levels := checkedLevels low sch cap folds k.opening
    let caps := fun l => (cap :: r.folds.map (·.cap)).getD l []
    let shape := fun l => sch.getD l noLevel
    let words := fun l => recoveredWord node leaf saltBits (caps l) (shape l) (width l (shape l)) (pool l)
    (∀ l < sch.length, ¬ rowDisagrees node leaf saltBits (shape l) (width l (shape l)) l
      (pool l) (entries levels o)) →
    ∀ l < sch.length,
      let lv := shape l
      let q := if l < sch.length - 1 then (foldCoinsAt k.opening l).query else k.opening.query
      let pos := positions low lv q.queries
      (o.getD l ⟨[], [], []⟩).rows = pos.map (words l) ∧
        ∀ p ∈ pos, (words l p).length = width l lv := by
  intro sch width folds levels caps shape words agree l hl
  obtain ⟨paths, atLevel⟩ := hidden_rows_words ω pack low padding node leaf saltBits S rep cap b r k o bit
  have unchanged : folds.map (·.cap) = r.folds.map (·.cap) := by
    unfold folds
    cases r.folds <;> rfl
  have fixed : ∀ e ∈ entries levels o, e.cap = caps e.level ∧ e.lv = shape e.level := by
    intro e mem
    obtain ⟨_, lv, cp⟩ := checked_entry low sch cap folds k.opening o mem
    rw [unchanged] at cp
    exact ⟨cp, lv⟩
  have ok := (verified_rows_iff node leaf saltBits low sch cap folds k.opening o pool width
    (fun _ _ => Nat.add_pos_left (by positivity) _) paths).mp agree
  have rows := rowsOn_recovered node leaf saltBits width levels caps shape o pool paths fixed
    (fun e h => (ok e h).1) (fun e h => (ok e h).2)
  have eq : wordAt (words 0) words l = words l := by
    unfold wordAt
    split
    · rename_i zero
      rw [zero]
    · rfl
  have h := (atLevel l hl).2 (words 0) words rows
  rw [eq] at h
  exact h

end Constructions.FlockTyped
