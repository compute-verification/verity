module

public import Proofs.Constructions.FlockTyped.OpeningHandoverOrder

/-! The first masked sample and query count on the verifier's own state. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {F Digest ι : Type}

def handoverBound (elements : List F) (m radius L : ℕ) :=
  let lv := hiddenLevel0 m
  let Q := hiddenSlots m
  let K := hiddenAlpha m
  let q := elements.length
  let samples := sampleDraws elements (lv.cols + 1)
  let queries := draws elements (Q + K + 1)
  samplesBound m (fun _ => L) q 0 * queries.length +
    samples.length * (((q * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * q ^ K +
      q ^ Q * (K * q ^ (K - 1))) * q + (1 + L) * q ^ (Q + K))

private theorem handoverBound_mono (elements : List F) (m radius : ℕ) {a b : ℕ} (h : a ≤ b) :
    handoverBound elements m radius a ≤ handoverBound elements m radius b := by
  unfold handoverBound samplesBound
  dsimp only
  gcongr

variable [Field F] [CharP F 2] [Extension F] (packing : Packing F) (ω : ℕ → F)
  (low : F → ℕ) (padding : F) (S : Constraints) (rep : ℕ)

/-- Every continuation starts with an unexplained blinded claim. Count
the draws that can nevertheless put a nearby table on the next claim. -/
theorem handover_bound (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (h1 : 22 ≤ S.m) (h2 : S.m ≤ 35) (elements : List F) (nodup : elements.Nodup)
    (rad L : ℕ → ℕ) (lists : ListSize packing ω S rad L)
    (uniform : ∀ t ≤ (hiddenLevel0 S.m).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (b : Batched F F S) (word : ℕ → ℕ → List Word)
    (c : ι → HiddenCoins F) (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest)
    (fit : ∀ x, (c x).opening.FitAt (hiddenSchedule S.m) S)
    (shape : ∀ x, (r x).Shaped S.m)
    (same : ∀ x y, sameCapPrefix 0 (c x) (c y))
    (order : ∀ x y, (hiddenOpeningPhase coin bits digest width S.m).Follows (c x) (c y) (r x) (r y))
    (rows : ∀ x, let lv := hiddenLevel0 S.m
      let pos := positions low lv (foldCoinsAt (c x).opening 0).query.queries
      ((o x).getD 0 ⟨[], [], []⟩).rows = pos.map (word 0) ∧
        ∀ p ∈ pos, (word 0 p).length = 2 ^ lv.lanes + extraLanes)
    (off : ∀ x, ¬ HandoverMatches packing ω low padding S rep rad word b (r x) (c x)) :
    hits (handoverDraws elements S.m) (fun t => ∃ x,
      (foldCoinsAt (c x).opening 0).samples = t.1 ∧
      (foldCoinsAt (c x).opening 0).query = toQueryCoins (hiddenSlots S.m) (hiddenAlpha S.m) t.2 ∧
      ¬ HiddenDoomed packing ω low padding S rep rad word b (r x) (c x) (o x) 1) ≤
        handoverBound elements S.m (rad 0) (L 1) := by
  refine hits_of_some _ _ _ ?_
  rintro _ _ ⟨ref, _⟩
  let lv := hiddenLevel0 S.m
  let rs := (foldCoinsAt (c ref).opening 0).rounds
  let W := weightAt ω low S b (c ref).opening 0 (fun j => (hiddenSchedule S.m).getD j noLevel)
  let V := (W.rounds true rs).1
  have n := levelsAt_ge S.m
  have hl : 1 ≤ lastIndex S.m := by rw [lastIndex, length_schedule]; omega
  have len : rs.length = lanesAt S.m 0 := (hidden_first_fit S (c ref) (fit ref)).2.1
  have ne : rs ≠ [] := List.ne_nil_of_length_pos (by rw [len]; exact lanesAt_pos _ _)
  have dim : V.size = 2 ^ (lv.cols + 1) := by
    have size : W.size = 2 ^ (lv.lanes + lv.cols) := by
      have h := hidden_weight_size ω low S b _ h1 h2 (fit ref) 0 (by omega)
      rw [levelOf, schedule_getD _ _ (by omega)] at h
      rw [show lv = _ from hiddenSchedule_zero S.m]
      exact h
    have count : rs.length = lv.lanes := by rw [len, show lv = _ from hiddenSchedule_zero S.m]; rfl
    unfold V
    rw [(rounds_halves _ _).2 ne]
    simp only [Front.split, halveAll_size, count, size, pow_add, Nat.mul_div_cancel_left _ (Nat.two_pow_pos _)]
    exact (pow_succ' 2 lv.cols).symm
  obtain ⟨cols, lanes⟩ := hidden_columns S.m h1 h2
  rw [← schedule_getD S.m 1 (by omega)] at cols
  have N : V.size = 2 ^ ((levelOf S.m 1).cols + (levelOf S.m 1).lanes) := by
    rw [dim, lanes, cols]; rfl
  obtain ⟨Y₀, Y₁, step⟩ := handover_order packing ω low padding S rep ref coin bits digest width h1 h2
    c r o fit shape same order
  obtain ⟨G, small, _, cover⟩ := near_list packing ω _ _ (word 1) _ _ (lists 1 hl (word 1))
  have main := hidden_samples_queries packing ω padding lv rep (c ref).pair (r ref).handOver.padding
    low elements nodup (rad 0) (word 0) rs V dim (r ref).handOver.blinded G Y₀ Y₁
    (fun g _ eq => Nat.lt_of_not_ge fun h => off ref ⟨g, eq.symm, h⟩) uniform _ (hidden_slots_le S.m)
  refine (hits.mono _ ?_).trans (main.trans ?_)
  · rintro ⟨s, t⟩ ⟨x, sa, qt, good⟩
    unfold HiddenDoomed Doomed at good
    simp only [not_forall, ne_eq, not_not] at good
    obtain ⟨g, near, eq⟩ := good
    obtain ⟨u, mem, agree⟩ := cover g near
    have init : weightAt ω low S b (c x).opening 0 (fun j => (hiddenSchedule S.m).getD j noLevel) = W :=
      weightAt_congr ω low _ _ _ _ _ (same x ref).1 (same x ref).2.1 0 rfl
    have hr := (rows x).2
    rw [qt] at hr
    rw [step x, (rows x).1, weightAt, init, Front.close, (same x ref).2.2.2.2, sa, qt] at eq
    refine ⟨fun j hj => hr _ ?_, u, mem, eq.trans (withTable_inner _ g u ?_)⟩
    · let pos := positions low lv (toQueryCoins (hiddenSlots S.m) (hiddenAlpha S.m) t).queries
      have plen : pos.length = hiddenSlots S.m :=
        positions_length low lv fun i : Fin (hiddenSlots S.m) => t ⟨i.val, by omega⟩
      change pos.getD j 0 ∈ pos
      rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show j < pos.length by rw [plen]; exact hj),
        Option.getD_some]
      exact List.getElem_mem _
    · change ∀ i < (V.sampled s).size, g i = u i
      rw [sampled_size, N]
      exact agree
  · refine le_trans ?_ (handoverBound_mono elements S.m (rad 0) small)
    unfold handoverBound samplesBound
    dsimp only
    rw [show (levelOf S.m 1).cols + 4 = lv.cols + 1 from cols.symm]

end Constructions.FlockTyped
