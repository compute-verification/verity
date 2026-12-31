module

public import Proofs.Constructions.FlockTyped.OpeningLaneTables
public import Proofs.Constructions.FlockTyped.OpeningFoldSplit
public import Mathlib.Logic.Function.Basic

/-! The lane bound across arbitrary continuations of a fixed prefix. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

variable {X F : Type} [Field F] [CharP F 2] [Extension F] [IsDomain (Wide F)]

omit [CharP F 2] [IsDomain (Wide F)] in
/-- Reached histories suffice. Complete the answer at each missing
prefix arbitrarily, preserving every actual lane claim. -/
theorem lane_answers (n : ℕ) (start : Wide F × Said F)
    (rs : X → List (Wide F)) (ms : X → List (Said F))
    (order : ∀ x y j, j + 1 < n → (rs x).take (j + 1) = (rs y).take (j + 1) →
      (ms x).getD j (0, 0) = (ms y).getD j (0, 0)) :
    ∃ M : (Fin n → Wide F) → ℕ → Said F,
      (∀ k r r', (∀ j : Fin n, j.val < k → r j = r' j) → M r k = M r' k) ∧
      ∀ x r, rs x = List.ofFn r → n ≤ (ms x).length →
        (lanes (A := F) start (ms x) (rs x)).1 = lanesAfter start.1 (M r) (List.ofFn r) n := by
  let key := fun k x => (rs x).take k
  let sent := fun (k : ℕ) x => if k = 0 then start.2 else (ms x).getD (k - 1) (0, 0)
  let M := fun (r : Fin n → Wide F) k =>
    Function.extend (key k) (sent k) (fun _ => (0, 0)) ((List.ofFn r).take k)
  refine ⟨M, ?_, ?_⟩
  · intro k r r' agree
    have eq : (List.ofFn r).take k = (List.ofFn r').take k := by
      apply List.ext_getElem (by simp)
      intro j h h'
      simp only [List.length_take, List.length_ofFn] at h
      simp only [List.getElem_take, List.getElem_ofFn]
      exact agree ⟨j, by omega⟩ (by simp only; omega)
    simp only [M, eq]
  · intro x r eq len
    rw [eq, lanes_eq_after _ _ _ (by simpa using len), List.length_ofFn]
    refine lanesAfter_congr _ _ _ _ _ ?_
    intro k hk
    have fact : Function.FactorsThrough (sent k) (key k) := by
      intro a b same
      cases k with
      | zero => rfl
      | succ j => exact order a b j hk same
    have h := fact.extend_apply (fun _ => (0, 0)) x
    unfold key at h
    rw [eq] at h
    exact h.symm

/-- With the word and initial state fixed, count lane challenges for
which any continuation can fail proximity or put a nearby fold on the
claim. A short message list cannot pass the verifier's length check. -/
theorem lanes_prefix (packing : Packing F) (ω : ℕ → F) (S : Constraints) (rad L : ℕ → ℕ)
    (l : ℕ) (hl : l ≤ lastIndex S.m) (word : ℕ → List Word) (W : Front F)
    (hw : W.size = 2 ^ ((levelOf S.m l).lanes + (levelOf S.m l).cols))
    (size : ListSize packing ω S rad L) (elements : List (Wide F)) (nodup : elements.Nodup)
    (loss : ℕ → ℕ) (fold : LanesFold packing ω S rad
      (fun j => seqs elements (levelOf S.m j).lanes) loss)
    (start : Wide F × Said F) (rs : X → List (Wide F)) (ms : X → List (Said F))
    (order : ∀ x y j, j + 1 < (levelOf S.m l).lanes → (rs x).take (j + 1) = (rs y).take (j + 1) →
      (ms x).getD j (0, 0) = (ms y).getD j (0, 0)) :
    let lv := levelOf S.m l
    hits (seqs elements lv.lanes) (fun r =>
      Doomed packing ω S rad word l start.1 W ∧
      ∃ x, rs x = r ∧ lv.lanes ≤ (ms x).length ∧
        (¬ Folds packing ω S rad word l W r ∨
        ∃ g, Near packing ω lv (rad l) word g ∧
          (lanes (A := F) start (ms x) r).1 = (foldedAt W r g).inner)) ≤
      loss l + L l * (lv.lanes * (2 * elements.length ^ (lv.lanes - 1))) := by
  intro lv
  obtain ⟨M, causal, claim⟩ := lane_answers lv.lanes start rs ms order
  let other := fun r => Doomed packing ω S rad word l start.1 W ∧
    ∃ x, rs x = r ∧ lv.lanes ≤ (ms x).length ∧
      ∃ g, Near packing ω lv (rad l) word g ∧
        (lanes (A := F) start (ms x) r).1 = (foldedAt W r g).inner
  refine (hits.split _ (b := fun r => ¬ Folds packing ω S rad word l W r) (c := other) ?_).trans
    (Nat.add_le_add (fold l hl word W) ?_)
  · rintro r ⟨off, x, eq, len, bad | near⟩
    · exact .inl bad
    · exact .inr ⟨off, x, eq, len, near⟩
  · rw [seqs_draws, hits_map]
    refine (hits.mono _ ?_).trans (lanes_near_count packing ω S rad L l hl word W hw size elements nodup
      lv.lanes rfl start.1 M causal)
    rintro r ⟨off, x, eq, len, g, near, same⟩
    refine ⟨off, g, near, ?_⟩
    rw [← claim x r eq len, eq, same]

end Constructions.FlockTyped
