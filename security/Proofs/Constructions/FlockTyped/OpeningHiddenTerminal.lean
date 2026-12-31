module

public import Proofs.Constructions.FlockTyped.OpeningHiddenLast
public import Proofs.Constructions.FlockTyped.OpeningTerminal
public import Proofs.Constructions.FlockTyped.OpeningHiddenRows
public import Proofs.Constructions.FlockTyped.OpeningTerminalOrder

/-! The masked verifier's last equation on the rows recovered from reruns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- When every authenticated row agrees with its pool, the verifier
tests the recovered word, including the widths of all requested rows. -/
theorem hidden_terminal {F Digest : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
    [DecidableEq Digest] (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : ℕ)
    (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (pool : ℕ → List (Entry Digest))
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (bit : (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o).2.2 = true)
    (hold : Hold (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o).2.1) :
    let sch := hiddenSchedule S.m
    let R := sch.length - 1
    let lv := sch.getD R noLevel
    let W := weightAt ω low S b k.opening R (fun l => sch.getD l noLevel)
    let width := fun l (v : Level) => 2 ^ v.lanes + if l = 0 then extraLanes else 0
    let levels := checkedLevels low sch cap (r.folds.modifyHead fun f => { f with rounds := [] }) k.opening
    let shape := fun l => sch.getD l noLevel
    let cp := (cap :: r.folds.map (·.cap)).getD R []
    let word := recoveredWord node leaf saltBits cp lv (width R lv) (pool R)
    let st := hiddenBefore packing ω low padding S rep r k o R
    let A := (lanes st.claim r.last k.opening.rounds).1
    (∀ l < sch.length, ¬ rowDisagrees node leaf saltBits (shape l) (width l (shape l)) l
      (pool l) (entries levels o)) →
    Terminal packing ω low (levelOf S.m (lastIndex S.m)) word W k.opening.rounds A
      (fun i => r.word.getD i 0) k.opening.query := by
  intro sch R lv W width levels shape cp word st A agree
  have hs := schedule_shape S.m h1 h2
  have len : sch.length = levelsAt S.m := hiddenSchedule_length _
  have valid : R < sch.length := by unfold R; omega
  have ne : R ≠ 0 := by unfold R; omega
  have index : lastIndex S.m = R := by simp [lastIndex, R, len, length_schedule]
  have levelEq : levelOf S.m (lastIndex S.m) = lv := by
    rw [index]
    unfold lv sch
    rw [hiddenSchedule_getD _ _ (by omega), ite_eq_right ne]
    exact schedule_getD _ _ (by omega)
  have rows := hidden_rows_recovered ω packing.pack low padding node leaf saltBits S rep cap b r k o
    pool bit agree R valid
  let pos := positions low lv k.opening.query.queries
  change (o.getD R ⟨[], [], []⟩).rows =
    (positions low lv (if R < R then (foldCoinsAt k.opening R).query else k.opening.query).queries).map word ∧
    ∀ p ∈ positions low lv (if R < R then (foldCoinsAt k.opening R).query else k.opening.query).queries,
      (word p).length = width R lv at rows
  simp only [lt_irrefl, ↓reduceIte, width, ne, Nat.add_zero] at rows
  have eq := hidden_last packing ω low padding node leaf saltBits S rep cap b r k o h1 h2 fit bit hold
  rw [levelEq]
  refine ⟨rows.2, ?_⟩
  have cut : ((cutRows (2 ^ (sch.getD 0 noLevel).lanes) o).getD R ⟨[], [], []⟩).rows = pos.map word := by
    rw [cutRows_getD, ite_eq_right ne]
    exact rows.1
  change A + Wide.lift (A := F) (enforced packing.pack k.opening.rounds k.opening.query.alpha
    (pos.map word)) * k.opening.query.batch = _
  rw [← cut]
  exact eq

end Constructions.FlockTyped
