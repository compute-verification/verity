module

public import Proofs.Constructions.FlockTyped.OpeningHiddenTrack

/-! What the masked check does after its levels below the last (`hiddenRest`, `checkHidden_eq`), and the masked
front's weight, Flock's at the masked schedule (`hidden_weight`), at a field of characteristic 2. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] (ω : ℕ → F) (c : F) {Digest : Type}
  [Inhabited Digest] [DecidableEq Digest] (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (pack : Word → F) (unpack : F → Word)

/-- What the masked check does after its levels below the last. -/
def hiddenRest (S : Constraints) (rep : ℕ) (b : Batched F F S) (r : HiddenResponse Digest F F) (k : HiddenCoins F)
    (o : Openings Digest) (st : Carried F F × List (List Digest) × List (List ℕ)) : List (Equation F) × Bool :=
  let sch := hiddenSchedule S.m
  let R := sch.length - 1
  let lv := sch.getD 0 noLevel
  let o' := cutRows (2 ^ lv.lanes) o
  let folds := r.folds.modifyHead fun f => { f with rounds := [] }
  let s := { st.1 with claim := lanes st.1.claim r.last k.opening.rounds, levels := st.1.levels ++ [k.opening.rounds] }
  let qp := query pack low R (sch.getD R noLevel) k.opening.rounds (o'.getD R ⟨[], [], []⟩) k.opening.query none s
  let weight := residual ω (S.m - 7) (lastCols S.m) (fun y => if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0)
    (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).rounds qp.1.levels qp.1.samples qp.1.cons
  let shapes := folds.length == R && k.opening.folds.length == R && o'.length == R + 1 && r.last.length == 4 &&
    r.word.length == 2 ^ (lastCols S.m + 1) && folds.all (·.samples.length == 2) &&
    (folds.zipIdx.drop 1).all fun (f, l) => f.Sends sch l
  (lastEquation (lastCols S.m) weight r.word qp.1.claim.1,
    shapes && decide (rep < 2) && r.lanes.length + 1 == lv.lanes && (r.folds.take 1).all (·.rounds.isEmpty) &&
      r.handOver.padding.length == lv.tPad &&
      independent k.pair &&
      opened node leaf saltBits (fun l lv => 2 ^ lv.lanes + if l = 0 then extraLanes else 0)
        (sch.zip (st.2.1.zip (st.2.2 ++ [qp.2]))) o)

omit [CharP F 2] [Inhabited Digest] in
/-- What the masked check computes past the hand-over, its fold named. -/
theorem checkHidden_eq (S : Constraints) (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest) :
    let sch := hiddenSchedule S.m
    let lv := sch.getD 0 noLevel
    let q := (k.opening.folds.headD ⟨[], [], ⟨[], [], 0⟩⟩).query
    let start : Carried F F := ⟨(r.handOver.blinded + blindSum ω pack c lv rep k.pair r.handOver.padding
      (positions low lv q.queries) q.alpha (o.headD ⟨[], [], []⟩).rows * q.batch, r.after), [],
      [⟨k.opening.point, k.opening.batch, none⟩], []⟩
    (checkHidden ω pack low c node leaf saltBits S rep cap b r k o).2 =
      hiddenRest ω node leaf saltBits low pack S rep b r k o
        (((List.range (sch.length - 1)).zip ((r.folds.modifyHead fun f => { f with rounds := [] }).zip
          k.opening.folds)).foldl (chStep low pack sch (cutRows (2 ^ lv.lanes) o)) (start, [cap], [])) := rfl

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem zip_spent (k : HiddenCoins F) (R : ℕ) (h : k.opening.folds.length = R) :
    (List.range R).zip (k.opening.folds.modifyHead fun fc => { fc with rounds := [] }) =
      (List.range R).map fun l => (l, spentAt k l) := by
  apply List.ext_getElem (by simp [h])
  intro i h₁ h₂
  simp only [List.getElem_zip, List.getElem_range, List.getElem_map, spentAt, List.getD_eq_getElem?_getD]
  rw [List.getElem?_eq_getElem (by simp at h₁ ⊢; omega), Option.getD_some]

omit [CharP F 2] [DecidableEq F] [DecidableEq Digest] in
/-- **The masked front's weight** is Flock's at the masked schedule: level 0's lane rounds fold and split it before
    the shared levels, which spend no lane coin at level 0. -/
theorem hidden_weight (S : Constraints) (w : Witness S) (bl : Blinds F) (rep : ℕ) (b : Batched F F S)
    (k : HiddenCoins F) (R : ℕ) (hR : 1 ≤ R) (hlen : k.opening.folds.length = R) (hne : k.opening.lanes0 ≠ []) :
    (hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k R).1.weight =
      ((List.range R).zip k.opening.folds).foldl (fun W p => stepW ω low (hiddenSchedule S.m) p.1 p.2 W)
        (fun y => Wide.ofE (if h : y < 2 ^ (S.m - 7) then b.basis[y] else 0) +
          Wide.ofE (eqList k.opening.point y) * k.opening.batch) := by
  have hzip : (List.range R).zip k.opening.folds = (List.range R).map fun l => (l, fcAt k.opening l) := by
    apply List.ext_getElem (by simp [hlen])
    intro i h₁ h₂
    simp only [List.getElem_zip, List.getElem_range, List.getElem_map, fcAt, List.getD_eq_getElem?_getD]
    rw [List.getElem?_eq_getElem (by simp at h₁ ⊢; omega), Option.getD_some]
  have hP : (hProverAt ω c node leaf saltBits low pack unpack S w bl rep b k R).1.weight =
      ((List.range R).map fun l => (l, spentAt k l)).foldl (fun W a => stepW ω low (hiddenSchedule S.m) a.1 a.2 W)
        (hFront pack S w bl rep b k).weight :=
    foldl_front (lvStep ω node leaf saltBits low unpack (hiddenSchedule S.m) w.tape)
      (fun (a : ℕ × FoldCoins F) W => stepW ω low (hiddenSchedule S.m) a.1 a.2 W)
      (fun x a => foldLevel_weight ω node leaf saltBits low unpack _ a.1 w.tape x.2.1 x.1 a.2) _ _
  obtain ⟨R', rfl⟩ : ∃ R', R = R' + 1 := ⟨R - 1, by omega⟩
  rw [hP, hzip, List.range_succ_eq_map, List.map_cons, List.map_cons, List.foldl_cons, List.foldl_cons, List.map_map,
    List.map_map]
  have hfront : (hFront pack S w bl rep b k).weight = roundsW true k.opening.lanes0
      (firstFront S (packed pack w) b k.opening).1.weight := by
    simp only [hFront, hiddenRounds_eq]
    rw [show ((Front.rounds false (firstFront S (packed pack w) b k.opening).1 k.opening.lanes0.dropLast).1.halve
      (k.opening.lanes0.getLastD 0)) = halveAll k.opening.lanes0 (firstFront S (packed pack w) b k.opening).1 by
        rw [(rounds_halves _ _).1]
        conv_rhs => rw [show k.opening.lanes0 = k.opening.lanes0.dropLast ++ [k.opening.lanes0.getLastD 0] by
          rw [List.getLastD_eq_getLast?, List.getLast?_eq_some_getLast hne, Option.getD_some, List.dropLast_append_getLast]]
        simp [halveAll, List.foldl_append]]
    rw [roundsW_true _ hne]
    have hweight : ∀ (rs : List (Wide F)) (f : Front F), (halveAll rs f).weight = foldList rs f.weight := by
      intro rs
      induction rs with
      | nil => intro f; rfl
      | cons r rs ih => intro f; exact ih (f.halve r)
    simp only [Front.split, hweight]
    rfl
  rw [hfront, lanes0_eq]
  congr 1
  · rw [spentAt_zero, firstFront_eq, sample_eq]; rfl
  · refine List.map_congr_left fun l _ => ?_
    rw [Function.comp_apply, Function.comp_apply, spentAt_succ]

end Constructions.FlockTyped
