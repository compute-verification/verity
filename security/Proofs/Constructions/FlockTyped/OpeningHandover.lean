module

public import Proofs.Constructions.FlockTyped.OpeningBlocks
public import Proofs.Constructions.FlockTyped.OpeningTerminalBound

/-! The first masked query uses a different number of positions but
the ordinary sample dimension and weight update. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

abbrev hiddenSlots (m : ℕ) :=
  ((hiddenLevel0 m).strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length

abbrev hiddenAlpha (m : ℕ) := Nat.log2 ((hiddenLevel0 m).queries - 1) + 1

theorem hidden_slots_le (m : ℕ) : hiddenSlots m ≤ 2 ^ hiddenAlpha m := by
  have len : hiddenSlots m = (hiddenLevel0 m).queries := Deployed.slots_length _
  have := Nat.lt_log2_self (n := (hiddenLevel0 m).queries - 1)
  unfold hiddenAlpha
  omega

theorem hidden_columns (m : ℕ) (h1 : 22 ≤ m) (h2 : m ≤ 35) :
    (hiddenLevel0 m).cols + 1 = (levelAt m 1).cols + 4 ∧ (levelOf m 1).lanes = 4 := by
  have n := levelsAt_ge m
  have h := next_columns m 0 h1 h2 (by rw [lastIndex, length_schedule]; omega)
  rw [levelOf, schedule_getD _ _ (by omega), levelOf, schedule_getD _ _ (by omega)] at h
  rw [hiddenLevel0, hiddenSchedule_zero, levelOf, schedule_getD _ _ (by omega)]
  exact h

variable {F Digest : Type}

def handoverDraws (elements : List F) (m : ℕ) :=
  Transfer.pairs (sampleDraws elements ((hiddenLevel0 m).cols + 1))
    (draws elements (hiddenSlots m + hiddenAlpha m + 1))

theorem handover_blocks [OfNat F 0] (elements : List F) (S : Constraints) (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) :
    InBlocks (everyOpening elements (hiddenSchedule S.m) S) (handoverDraws elements S.m) fun f =>
      (∀ t, (foldCoinsAt (f t) 0).samples = t.1 ∧
        (foldCoinsAt (f t) 0).query = toQueryCoins (hiddenSlots S.m) (hiddenAlpha S.m) t.2) ∧
      ∀ t u, openingPrefix 0 (f t) = openingPrefix 0 (f u) := by
  have n := levelsAt_ge S.m
  refine opening_sample_blocks elements S 0 _ (by rw [hiddenSchedule_length]; omega) _ _ _ ?_
    (Deployed.slots_length _) rfl
  rw [hiddenSchedule_succ _ _ (by omega)]
  exact (hidden_columns S.m h1 h2).1

variable [Field F] [Extension F] (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)
  (padding : F) (S : Constraints) (rep : ℕ)

/-- Read the hand-over directly from the verifier, before any subsequent
lane messages. The blind reads the full rows, the ordinary step their prefixes. -/
theorem hiddenBefore_one (r : HiddenResponse Digest F F) (k : HiddenCoins F) (o : Openings Digest)
    (f : Fold Digest F) (fc : FoldCoins F)
    (shape : r.Shaped S.m) (fit : k.opening.FitAt (hiddenSchedule S.m) S)
    (msg : r.folds.head? = some f) (draw : k.opening.folds.head? = some fc) :
    let lv := hiddenLevel0 S.m
    let q := fc.query
    let z := o.getD 0 ⟨[], [], []⟩
    let extra := blindSum ω packing.pack padding lv rep k.pair r.handOver.padding
      (positions low lv q.queries) q.alpha z.rows
    let start : Carried F F := ⟨(r.handOver.blinded + extra * q.batch, r.after), [],
        [⟨k.opening.point, k.opening.batch, none⟩], []⟩
    hiddenBefore packing ω low padding S rep r k o 1 =
      (level packing.pack low 0 lv { f with rounds := [] } fc
        { z with rows := z.rows.map (·.take (2 ^ lv.lanes)) } start).1 := by
  have n := levelsAt_ge S.m
  have head : o.headD ⟨[], [], []⟩ = o.getD 0 ⟨[], [], []⟩ := by cases o <;> rfl
  unfold hiddenBefore
  dsimp only
  rw [beforeLevel_succ packing low _ _ _ _ _ _ fit.2.1 0 (by rw [hiddenSchedule_length]; omega),
    cutRows_getD, ite_eq_left rfl, head]
  · rw [List.head?_eq_getElem?] at msg draw
    simp only [foldMessagesAt, foldCoinsAt, List.getD_eq_getElem?_getD, List.getElem?_modifyHead_zero,
      List.headD_eq_head?_getD, List.head?_eq_getElem?, msg, draw, Option.getD_some, Option.map_some]
    rfl
  · simp only [List.length_modifyHead, shape.2.1, hiddenSchedule_length]

end Constructions.FlockTyped
