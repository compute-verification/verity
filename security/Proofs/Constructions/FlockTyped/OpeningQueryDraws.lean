module

public import Proofs.Constructions.FlockTyped.Counts.Products
public import Proofs.Constructions.FlockTyped.OpeningQueriesRun
public import Proofs.Constructions.FlockTyped.Completeness

/-! The three parts of a query are a single uniform challenge block. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Common

private theorem sequences_add {F : Type} (xs : List F) (m n : ℕ) :
    seqs xs (m + n) = (seqs xs m).flatMap fun a => (seqs xs n).map (a ++ ·) := by
  rw [seqs, List.replicate_add, vectors_append]
  rfl

/-- Query positions, consistency challenges and the final batch in
their original enumeration order, with all multiplicities preserved. -/
theorem everyQuery_draws {F : Type} [OfNat F 0] (elements : List F) (lv : Level) (Q K : ℕ)
    (hq : Q = lv.queries) (hk : K = Nat.log2 (lv.queries - 1) + 1) :
    everyQuery elements lv = (draws elements (Q + K + 1)).map (toQueryCoins Q K) := by
  let read := fun s : List F => (⟨s.take Q, (s.drop Q).take K, s.getD (Q + K) 0⟩ : QueryCoins F)
  have back (q a : List F) (b : F) (ql : q.length = Q) (al : a.length = K) :
      read (q ++ a ++ [b]) = ⟨q, a, b⟩ := by
    clear hq hk
    subst Q K
    simp [read, List.getD_eq_getElem?_getD]
  have packed (t : Fin (Q + K + 1) → F) : read (List.ofFn t) = toQueryCoins Q K t := by
    rw [List.ofFn_succ_last, List.ofFn_add]
    exact back _ _ _ (List.length_ofFn) (List.length_ofFn)
  rw [show toQueryCoins Q K = read ∘ List.ofFn from funext fun t => (packed t).symm,
    ← List.map_map, ← seqs_draws, sequences_add, sequences_add, everyQuery, ← hk, ← hq]
  simp only [List.flatMap_assoc, List.map_flatMap, List.flatMap_map, List.map_map, Function.comp_def]
  refine List.flatMap_congr fun q hq' => ?_
  refine List.flatMap_congr fun a ha' => ?_
  have one : seqs elements 1 = elements.map (fun b => [b]) := by
    change (elements.flatMap fun a => [[a]]) = _
    clear * - elements
    induction elements <;> simp_all
  rw [one, List.map_map]
  exact List.map_congr_left fun b _ =>
    (back q a b ((mem_seqs elements).mp hq').1 ((mem_seqs elements).mp ha').1).symm

end Constructions.FlockTyped
