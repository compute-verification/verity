module

public import Proofs.Constructions.FlockTyped.LinkPhase
public import Proofs.Constructions.FlockTyped.LincheckPhase
public import constructions.FlockTyped.Hidden

/-! Masked Flock's commitment: filling a slot the constraints do not read keeps a table satisfying and its regions
(`fill_correct`, the library's `FillCorrect`), and the hidden row is the plain row plus each lane's padding, four more
lanes after it (`hiddenRow_correct`, `HiddenRowCorrect`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped

/-- A bit of M·x reads x only where row i of M is set. -/
theorem apply_congr {k : ℕ} (M : Fin (2 ^ k) → Fin (2 ^ k) → Bool) (x y : Fin (2 ^ k) → Bool) (i : Fin (2 ^ k))
    (h : ∀ j, M i j = true → x j = y j) : apply M x i = apply M y i := by
  unfold apply
  congr 1
  funext acc j
  cases hm : M i j
  · rfl
  · rw [h j hm]

/-- A row that is the unit vector at c reads x at c. -/
theorem apply_unit {k : ℕ} (M : Fin (2 ^ k) → Fin (2 ^ k) → Bool) (x : Fin (2 ^ k) → Bool) (i c : Fin (2 ^ k))
    (h : ∀ j, M i j = decide (j = c)) : apply M x i = x c := by
  have go : ∀ (l : List (Fin (2 ^ k))) (b : Bool), l.Nodup →
      l.foldl (fun acc j => acc ^^ (M i j && x j)) b = (b ^^ (decide (c ∈ l) && x c)) := by
    intro l
    induction l with
    | nil => intro b _; simp
    | cons j l ih =>
      intro b hn
      rw [List.foldl_cons, ih _ (List.nodup_cons.mp hn).2, h j]
      by_cases hj : j = c
      · subst hj
        simp [(List.nodup_cons.mp hn).1]
      · simp [hj, Ne.symm hj]
  unfold apply
  rw [go _ _ (List.nodup_finRange _)]
  simp

/-- **The slot's law** (`FillCorrect`). -/
theorem fill_correct : FillCorrect := by
  intro S sl bits z ⟨rows, cols, pin, regions⟩ ⟨hz, hpin, hreg⟩
  set z' := fillSlot sl bits z
  have off : ∀ o c, sl.has c.val = false → z' o c = z o c := fun o c h => by simp [z', fillSlot, h]
  have hpin' : ∀ o, z' o S.pin = true := fun o => by rw [off o _ pin]; exact hpin o
  -- a row outside the slot reads no slot position
  have outside : ∀ (M : Fin (2 ^ S.kLog) → Fin (2 ^ S.kLog) → Bool), (∀ i c, sl.has c.val → sl.has i.val = false →
      M i c = false) → ∀ o i, sl.has i.val = false → apply M (z' o) i = apply M (z o) i := fun M hM o i hi =>
    apply_congr M _ _ i fun j hj => by
      cases hs : sl.has j.val
      · exact off o j hs
      · rw [hM i j hs hi] at hj; exact absurd hj Bool.false_ne_true
  refine ⟨⟨fun o i => ?_, hpin', fun R hR o c i hc => ?_⟩, fun R hR o c i hc => off o c (regions R hR c i hc)⟩
  · cases hi : sl.has i.val
    · rw [outside S.A (fun i c h h' => (cols i c h h').1) o i hi, outside S.B (fun i c h h' => (cols i c h h').2) o i hi,
        off o i hi]
      exact hz o i
    · rw [apply_unit S.A _ i i (rows i hi).1, apply_unit S.B _ i S.pin (rows i hi).2, hpin', Bool.and_true]
  · rw [off o c (regions R hR c i hc)]; exact hreg R hR o c i hc

/-- The filled table's link claims hold, at any link points. -/
theorem fill_links {F : Type} [Field F] [CharP F 2] (S : Constraints) (sl : MaskSlot) (bits : ℕ → Bool) (z : Table S)
    (points : LinkPoints F S) (hs : sl.Unread S) (hz : Satisfies S z) (i : Fin (2 * S.regions.length)) :
    (link S points i).Holds (fillSlot sl bits z) :=
  link_correct S _ points i (fill_correct S sl bits z hs hz).1

section row
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] (ω : ℕ → E) (c : E) (pack : Word → E)
  (unpack : E → Word)

theorem codeRow_length {α : Type} (u : E → α) (lv : Level) (g : ℕ → E) (p : ℕ) :
    (codeRow ω u lv g p).length = 2 ^ lv.lanes := by simp [codeRow_eq]

/-- **The hidden row's law** (`HiddenRowCorrect`). -/
theorem hiddenRow_correct : HiddenRowCorrect ω c pack unpack := by
  intro lv bl g p hpack
  refine ⟨by simp [hiddenRow_eq, codeRow_length ω, extraLanes], fun l hl => ?_⟩
  have hl' : l < (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).length := by
    simp [codeRow_length ω]; omega
  have hA := List.getElem_append_left (bs := codeRow ω id { lv with lanes := 2 } bl.table p)
    (show l < (codeRow ω id lv g p).length by rw [codeRow_length ω id]; exact hl) (h' := hl')
  simp only [hiddenRow_eq, List.getD_eq_getElem?_getD, List.getElem?_map, List.getElem?_zipIdx, List.getElem?_eq_getElem hl',
    Option.map_some, Option.getD_some, hpack, hA]
  simp [codeRow_eq, hl, hpack]

end row

/-- With no padding, the hidden row's first 2^lanes entries are the plain row's. -/
theorem hiddenRow_unpadded {F : Type} [Field F] (ω : ℕ → F) (c : F) (unpack : F → Word) (lv : Level) (bl : Blinds F)
    (g : ℕ → F) (p : ℕ) (hpad : ∀ l i, bl.pad l i = 0) :
    (hiddenRow ω c unpack lv bl g p).take (2 ^ lv.lanes) = codeRow ω unpack lv g p := by
  apply List.ext_getElem (by simp [hiddenRow_eq, codeRow_length ω])
  intro l h₁ h₂
  rw [codeRow_length ω] at h₂
  have hz : ∀ (mu : List F), (∀ v ∈ mu, v = 0) → ∀ acc : F,
      mu.zipIdx.foldl (fun acc (x : F × ℕ) => acc + x.1 * xhatFrom (whats ω (svTable ω (lv.cols + 1)) p (lv.cols + 1)) (lv.cols + 1) x.2) acc = acc := by
    intro mu hmu
    induction mu using List.reverseRecOn with
    | nil => intro acc; rfl
    | append_singleton mu v ih =>
      intro acc
      rw [List.zipIdx_append, List.foldl_append, ih (fun x hx => hmu x (by simp [hx]))]
      simp [hmu v (by simp)]
  have hpad0 : padAt ω (0 : F) c lv.cols (bl.lane lv l) p = 0 := by
    simp only [padAt]
    rw [hz _ (fun v hv => by simp only [Blinds.lane, List.mem_map] at hv; obtain ⟨i, -, rfl⟩ := hv; exact hpad l i), zero_mul]
  have hl' : l < (codeRow ω id lv g p ++ codeRow ω id { lv with lanes := 2 } bl.table p).length := by
    simp [codeRow_length]; omega
  have hA := List.getElem_append_left (bs := codeRow ω id { lv with lanes := 2 } bl.table p)
    (show l < (codeRow ω id lv g p).length by rw [codeRow_length ω id]; exact h₂) (h' := hl')
  simp only [List.getElem_take, hiddenRow_eq, List.getElem_map, List.getElem_zipIdx, hA, zero_add, hpad0, add_zero]
  simp [codeRow_eq]


end Constructions.FlockTyped
