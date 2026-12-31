module

public import Proofs.Constructions.FlockTyped.OpeningTerminalOrder
public import Proofs.Constructions.FlockTyped.OpeningSuffixBound

/-! After the hand-over the masked verifier uses ordinary level transitions. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

variable {F Digest : Type} [Field F] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ) (padding : F)
  (S : Constraints) (rep : ℕ)

/-- Only the first level changes its query count. -/
theorem hidden_level_eq (m l : ℕ) (pos : 0 < l) (hl : l < levelsAt m) :
    (hiddenSchedule m).getD l noLevel = levelOf m l := by
  rw [hiddenSchedule_getD m l hl, ite_eq_right pos.ne', levelOf, schedule_getD _ _ hl]

/-- Neither truncation of the first row nor removal of the first fold's
rounds affects the transition at a later level. -/
theorem hiddenBefore_succ (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (shape : r.Shaped S.m) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (l : ℕ) (pos : 0 < l) (hl : l < lastIndex S.m) :
    hiddenBefore packing ω low padding S rep r k o (l + 1) =
      (level packing.pack low l (levelOf S.m l) (r.folds.getD l ⟨[], [], [], (0, 0)⟩)
        (foldCoinsAt k.opening l) (o.getD l ⟨[], [], []⟩)
        (hiddenBefore packing ω low padding S rep r k o l)).1 := by
  simp only [lastIndex, length_schedule] at hl
  unfold hiddenBefore
  dsimp only
  rw [beforeLevel_succ packing low _ _ _ _ _ _ fit.2.1 l (by rw [hiddenSchedule_length]; omega),
    hidden_level_eq _ l pos (by omega), cutRows_getD, ite_eq_right pos.ne']
  · have msg : (r.folds.modifyHead fun f => { f with rounds := [] }).getD l ⟨[], [], [], (0, 0)⟩ =
        r.folds.getD l ⟨[], [], [], (0, 0)⟩ := by
      cases l with
      | zero => omega
      | succ => cases r.folds <;> rfl
    simp only [foldMessagesAt, msg]
  · simp only [List.length_modifyHead, shape.2.1, hiddenSchedule_length]

variable (rad : ℕ → ℕ) (word : ℕ → ℕ → List Word) (b : Batched F F S)
  (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)

local notation "W" => weightAt ω low S b k.opening (atLevel := fun j => List.getD (hiddenSchedule S.m) j noLevel)
local notation "state" => hiddenBefore packing ω low padding S rep r k o

/-- No nearby table explains the claim at the start of the level. -/
def HiddenDoomed (l : ℕ) : Prop :=
  Doomed packing ω S rad (word l) l (state l).claim.1 (W l)

/-- A table on the blinded claim whose encoding agrees with the
folded first word except at the allowed number of positions. -/
def HandoverMatches : Prop :=
  let lv := hiddenLevel0 S.m
  let rs := (foldCoinsAt k.opening 0).rounds
  ∃ g, r.handOver.blinded = (((W 0).rounds true rs).1.withTable g).inner ∧
    hits (List.range (2 ^ lv.d)) (fun j =>
      (word 0 j).length ≠ 2 ^ lv.lanes + extraLanes ∨
      hiddenFold packing ω padding lv rep k.pair r.handOver.padding rs (word 0) j ≠ encodeAt ω lv g j) ≤ rad 0

/-- At the hand-over the claim is blinded. Later levels use ordinary
folding and exclude every nearby table on the lane claim. -/
def HiddenLanesDoomed (l : ℕ) : Prop :=
  if l = 0 then ¬ HandoverMatches packing ω low padding S rep rad word b r k
  else
    let rs := laneCoins S k.opening l
    let ms := laneMessages S ⟨r.value, r.first, r.folds, r.last, r.word⟩ l
    Folds packing ω S rad (word l) l (W l) rs ∧
      ∀ g, Near packing ω (levelOf S.m l) (rad l) (word l) g →
        (lanes (state l).claim ms rs).1 ≠ (foldedAt (W l) rs g).inner

/-- The event charged to the samples and queries is exactly the loss
of the invariant at the next masked verifier state. -/
theorem hidden_next_iff (shape : r.Shaped S.m) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (l : ℕ) (pos : 0 < l) (hl : l < lastIndex S.m) :
    HiddenDoomed packing ω low padding S rep rad word b r k o (l + 1) ↔
      Doomed packing ω S rad (word (l + 1)) (l + 1)
        (level packing.pack low l (levelOf S.m l) (r.folds.getD l ⟨[], [], [], (0, 0)⟩)
          (foldCoinsAt k.opening l) (o.getD l ⟨[], [], []⟩) (state l)).1.claim.1
        ((W l).close ω low (levelOf S.m l) (foldCoinsAt k.opening l)) := by
  unfold HiddenDoomed
  simp only [hiddenBefore_succ packing ω low padding S rep r k o shape fit l pos hl, weightAt,
    hidden_level_eq S.m l pos (by simp only [lastIndex, length_schedule] at hl; omega)]

/-- Starting after the hand-over, any recovery must occur in a lane
block or between two consecutive levels, unless the terminal event holds. -/
theorem hidden_suffix_chain :
    let P := HiddenDoomed packing ω low padding S rep rad word b r k o
    let A := HiddenLanesDoomed packing ω low padding S rep rad word b r k o
    let R := lastIndex S.m
    P 1 → (∃ l, 0 < l ∧ l ≤ R ∧ P l ∧ ¬ A l) ∨
      (∃ l, 0 < l ∧ l < R ∧ A l ∧ ¬ P (l + 1)) ∨ A R := by
  intro P A R start
  have pos : 0 < R := by
    have := levelsAt_ge S.m
    simp only [R, lastIndex, length_schedule]
    omega
  rcases steps_chain (R - 1) (fun j => P (j + 1)) (fun j => A (j + 1))
      (fun j => A (j + 1)) False start with
    ⟨j, hj, pre, lost⟩ | ⟨_, _, a, na⟩ | ⟨j, hj, a, lost⟩ | ⟨last, _⟩ | impossible
  · exact .inl ⟨j + 1, by omega, by omega, pre, lost⟩
  · exact (na a).elim
  · exact .inr (.inl ⟨j + 1, by omega, by omega, a, lost⟩)
  · rw [Nat.sub_add_cancel pos] at last
    exact .inr (.inr last)
  · contradiction

end Constructions.FlockTyped
