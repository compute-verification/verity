module

public import Proofs.Constructions.FlockTyped.ZkTableAt

/-! The pads by their slots: every slot is listed (`Slot.mem_allSlots`), so the slot at a slot's pad is itself and the
covered numbers read back by position (`MaskedMessages.at_index`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

variable {S : Constraints}

theorem Slot.mem_allSlots (s : Slot S) : s ∈ allSlots S := by
  cases s <;> simp [allSlots]
  · rename_i j t
    exact ⟨j, by fin_cases t <;> simp⟩
  · rename_i j t
    exact ⟨j, by fin_cases t <;> simp⟩
  · rename_i i t
    fin_cases i <;> fin_cases t <;> simp

theorem padSlotAt_index (s : Slot S) : padSlotAt S s.index.val = some s := by
  unfold padSlotAt
  cases h : (allSlots S).find? fun t => t.index.val == s.index.val with
  | none =>
    rw [List.find?_eq_none] at h
    simp at h
    exact absurd (Slot.mem_allSlots s) (fun m => h s m rfl)
  | some t =>
    have := List.find?_some h
    simp only [beq_iff_eq] at this
    rw [Slot.index_injective (Fin.ext this)]

variable {Digest E : Type} [OfNat E 0]

theorem MaskedMessages.at_index (m : MaskedMessages Digest E E S) (c' : E) (s : Slot S) :
    m.at c' s.index.val = m.get c' s := by
  simp only [MaskedMessages.at, padSlotAt_index]

/-- **A repetition's messages slot by slot, from their numbers**: two messages that agree on every number sent in the
    clear, with level 0's lane messages all covered, give the same messages through f₁ and f₂ wherever f₁ and f₂ agree
    on their numbers at every exposed slot. -/
theorem MaskedMessages.over_eq_of {B : Type} (m₁ m₂ : MaskedMessages Digest E E S) (c₁ c₂ : E) (f₁ f₂ : Slot S → E → B)
    (g : E → B) (hf : ∀ s : Slot S, s.index.val < exposedCount S → f₁ s (m₁.get c₁ s) = f₂ s (m₂.get c₂ s))
    (hr : m₁.ringSwitch = m₂.ringSwitch) (hb : m₁.opening.handOver.blinded = m₂.opening.handOver.blinded)
    (hp : m₁.opening.handOver.padding = m₂.opening.handOver.padding) (ha : m₁.opening.after = m₂.opening.after)
    (hfo : m₁.opening.folds = m₂.opening.folds) (hl : m₁.opening.last = m₂.opening.last)
    (hw : m₁.opening.word = m₂.opening.word) (h₁ : m₁.opening.lanes.length = firstLanes S.m - 1)
    (h₂ : m₂.opening.lanes.length = firstLanes S.m - 1) :
    m₁.over f₁ g = m₂.over f₂ g := by
  obtain ⟨⟨ab₁, cc₁, r₁, a₁, b₁⟩, ⟨lr₁, row₁⟩, rs₁, ⟨v₁, fi₁, ls₁, ⟨e0₁, e1₁, bl₁, pd₁⟩, af₁, fo₁, la₁, w₁⟩⟩ := m₁
  obtain ⟨⟨ab₂, cc₂, r₂, a₂, b₂⟩, ⟨lr₂, row₂⟩, rs₂, ⟨v₂, fi₂, ls₂, ⟨e0₂, e1₂, bl₂, pd₂⟩, af₂, fo₂, la₂, w₂⟩⟩ := m₂
  simp only at hr hb hp ha hfo hl hw h₁ h₂
  subst hr hb hp ha hfo hl hw
  have fl : 4 ≤ firstLanes S.m := by unfold firstLanes; split_ifs <;> omega
  have L : ∀ (j : Fin (firstLanes S.m)) (t : Fin 4), (Slot.lane j t : Slot S).index.val < exposedCount S := fun j t => by
    have := j.isLt; have := t.isLt; simp only [Slot.index, exposedCount, padCount]; omega
  have H : ∀ (i t : Fin 2), (Slot.hiding i t : Slot S).index.val < exposedCount S := fun i t => by
    have := i.isLt; have := t.isLt; simp only [Slot.index, exposedCount, padCount]; omega
  simp only [MaskedMessages.over, HiddenResponse.over, laneOver]
  congr 1
  · congr 1
    · funext i; have := i.isLt
      exact hf (.rowAB i) (by simp only [Slot.index, exposedCount, padCount]; omega)
    · funext i; have := i.isLt
      exact hf (.rowC i) (by simp only [Slot.index, exposedCount, padCount]; omega)
    · funext j; have := j.isLt
      have e0 := hf (.round j 0) (by simp only [Slot.index, exposedCount, padCount]; omega)
      have e1 := hf (.round j 1) (by simp only [Slot.index, exposedCount, padCount]; omega)
      simp only [MaskedMessages.get] at e0 e1
      simp at e0 e1
      exact Prod.ext e0 e1
    · exact hf .a (by simp only [Slot.index, exposedCount, padCount]; omega)
    · exact hf .b (by simp only [Slot.index, exposedCount, padCount]; omega)
  · congr 1
    · funext j; have := j.isLt
      have e0 := hf (.lincheckRound j 0) (by simp only [Slot.index, exposedCount, padCount]; omega)
      have e1 := hf (.lincheckRound j 1) (by simp only [Slot.index, exposedCount, padCount]; omega)
      simp only [MaskedMessages.get] at e0 e1
      simp at e0 e1
      exact Prod.ext e0 e1
    · funext i; have := i.isLt
      exact hf (.row i) (by simp only [Slot.index, exposedCount, padCount]; omega)
  · have LF : ∀ (j : Fin (firstLanes S.m)) (t : Fin 4), _ := fun j t => hf (.lane j t) (L j t)
    have HF : ∀ (i t : Fin 2), _ := fun i t => hf (.hiding i t) (H i t)
    simp only [MaskedMessages.get] at LF HF
    congr 1
    · exact hf .value (by simp only [Slot.index, exposedCount, padCount]; omega)
    · have a0 := LF ⟨0, by omega⟩ 0
      have a1 := LF ⟨0, by omega⟩ 1
      have a2 := LF ⟨0, by omega⟩ 2
      have a3 := LF ⟨0, by omega⟩ 3
      simp at a0 a1 a2 a3
      simp only [show 0 < firstLanes S.m by omega, ↓reduceDIte]
      simp only [a0, a1, a2, a3]
    · apply List.ext_getElem (by simp [h₁, h₂])
      intro n hn1 hn2
      simp only [List.getElem_mapIdx]
      have hn : n + 1 < firstLanes S.m := by simp at hn1; omega
      have n1 : n < ls₁.length := by simpa using hn1
      have n2 : n < ls₂.length := by simpa using hn2
      have a0 := LF ⟨n + 1, hn⟩ 0
      have a1 := LF ⟨n + 1, hn⟩ 1
      have a2 := LF ⟨n + 1, hn⟩ 2
      have a3 := LF ⟨n + 1, hn⟩ 3
      simp [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem n1, List.getElem?_eq_getElem n2] at a0 a1 a2 a3
      simp only [hn, ↓reduceDIte]
      simp only [a0, a1, a2, a3]
    · have b00 := HF 0 0
      have b01 := HF 0 1
      have b10 := HF 1 0
      have b11 := HF 1 1
      simp at b00 b01 b10 b11
      simp only [b00, b01, b10, b11]

end Constructions.FlockTyped
