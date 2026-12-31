module

public import Proofs.Constructions.FlockTyped.OpeningQueriesRun

/-! The final query test shared by plain and masked openings. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity

/-- A count is at most b where it is at most b at each draw of the event. -/
theorem hits_of_some {α : Type} (xs : List α) (P : α → Prop) (b : ℕ) (h : ∀ x ∈ xs, P x → hits xs P ≤ b) :
    hits xs P ≤ b := by
  by_cases ex : ∃ x ∈ xs, P x
  · obtain ⟨x, hx, e⟩ := ex
    exact h x hx e
  · exact (Nat.le_of_eq (hits.zero _ fun x hx e => ex ⟨x, hx, e⟩)).trans (Nat.zero_le _)

variable {F : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (low : F → ℕ)

/-- Once the lanes have been folded, only the query block varies. -/
def Terminal (lv : Level) (word : ℕ → List Word) (W : Front F) (rounds : List (Wide F))
    (A : Wide F) (u : ℕ → F) (q : QueryCoins F) : Prop :=
  let pos := positions low lv q.queries
  (∀ p ∈ pos, (word p).length = 2 ^ lv.lanes) ∧
    A + Wide.lift (A := F) (enforced packing.pack rounds q.alpha (pos.map word)) * q.batch =
      (⟨2 ^ lv.cols, unsplit u, fun y => (W.rounds false rounds).1.weight y +
        consistency ω lv pos q.alpha (2 * y) * q.batch⟩ : Front F).inner

/-- All continuations with this prefix face the same final query test. -/
theorem terminal_count (elements : List F) (nodup : elements.Nodup) (S : Constraints) (rad : ℕ → ℕ)
    (word : ℕ → List Word) (W : Front F) (rounds : List (Wide F)) (A : Wide F) (u : ℕ → F)
    (hfold : Folds packing ω S rad word (lastIndex S.m) W rounds)
    (hoff : ∀ g, Near packing ω (levelOf S.m (lastIndex S.m)) (rad (lastIndex S.m)) word g →
      A ≠ (foldedAt W rounds g).inner)
    (hfolded : ∀ g, (foldedAt W rounds g).size = 2 ^ (levelOf S.m (lastIndex S.m)).cols ∧
      (foldedAt W rounds g).weight = ((W.rounds false rounds).1).weight)
    (uniform : ∀ t ≤ (levelOf S.m (lastIndex S.m)).d, ∀ v < 2 ^ t,
      hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length) :
    let R := lastIndex S.m
    let Q := slotCount S R
    let K := alphaCount S R
    hits (draws elements (Q + K + 1)) (fun r =>
      Terminal packing ω low (levelOf S.m R) word W rounds A u (toQueryCoins Q K r)) ≤
      queriesBound S rad elements.length 1 R := by
  intro R Q K
  refine (hits.mono _ ?_).trans (lastQueries_prefix packing ω low elements nodup S rad word W rounds A u
    hfold hoff hfolded uniform K (slots_le S R))
  rintro r ⟨width, eq⟩
  refine ⟨fun j hj => width _ ?_, eq⟩
  let pos := positions low (levelOf S.m R) (toQueryCoins Q K r).queries
  have len : pos.length = Q := positions_length low (levelOf S.m R) fun i : Fin Q => r ⟨i.val, by omega⟩
  change pos.getD j 0 ∈ pos
  rw [List.getD_eq_getElem?_getD, List.getElem?_eq_getElem (show j < pos.length by rw [len]; exact hj),
    Option.getD_some]
  exact List.getElem_mem _

end Constructions.FlockTyped
