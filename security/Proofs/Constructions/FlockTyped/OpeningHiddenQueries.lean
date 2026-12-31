module

public import Proofs.Constructions.FlockTyped.OpeningQueryCount
public import constructions.FlockTyped.OpeningHidden

/-! The masked first level uses the ordinary query count on a different
value at each position. No assumption that the rows encode a table. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Finset

variable {F : Type} [Field F] [CharP F 2] [Extension F]
  (packing : Packing F) (ω : ℕ → F) (padding : F) (lv : Level) (rep : ℕ)
  (pair : Wide F × Wide F) (ybar : List (Wide F))

/-- Contribution of the extra lanes and the padding to one query. -/
def blindAt (row : List Word) (p : ℕ) : Wide F :=
  let entry := fun i => packing.pack (row.getD (2 ^ lv.lanes + i) fun _ => false)
  pair.1 * entry (2 * rep) + pair.2 * entry (2 * rep + 1) + padAt ω 0 padding lv.cols ybar p

/-- What the verifier reads at position p, fixed before it samples. -/
def hiddenFold (rounds : List (Wide F)) (word : ℕ → List Word) (p : ℕ) : Wide F :=
  rowFold packing rounds ((word p).take (2 ^ lv.lanes)) + blindAt packing ω padding lv rep pair ybar (word p) p

theorem hidden_enforced_positions (rounds : List (Wide F)) (alpha : List F)
    (pos : List ℕ) (word : ℕ → List Word) :
    Wide.lift (A := F) (enforced packing.pack rounds alpha ((pos.map word).map (·.take (2 ^ lv.lanes)))) +
      blindSum ω packing.pack padding lv rep pair ybar pos alpha (pos.map word) =
    ∑ j ∈ range pos.length, hiddenFold packing ω padding lv rep pair ybar rounds word (pos.getD j 0) *
      Wide.ofE (eqList alpha j) := by
  have extra := zipIdx_sum 0 pos (fun p j => blindAt packing ω padding lv rep pair ybar (word p) p * eqList alpha j)
  rw [List.map_map, enforced_positions, blindSum, zip_map_self, List.zipIdx_map, List.foldl_map]
  simp only [Prod.map, id]
  erw [extra]
  rw [← sum_add_distrib]
  refine sum_congr rfl fun j _ => ?_
  rw [hiddenFold, add_mul, smul_ofE]
  rfl

/-- With the pair and the claimed padding fixed, a far word survives
the masked query test at the ordinary sampling and batching rates.
The test includes the four extra words in the length check. -/
theorem hidden_kept_few (low : F → ℕ) (elements : List F) (nodup : elements.Nodup)
    (radius : ℕ) (word : ℕ → List Word) (rounds : List (Wide F)) (g : ℕ → F)
    (far : radius < hits (List.range (2 ^ lv.d)) fun p =>
      (word p).length ≠ 2 ^ lv.lanes + extraLanes ∨
        hiddenFold packing ω padding lv rep pair ybar rounds word p ≠ encodeAt ω lv g p)
    (uniform : ∀ t ≤ lv.d, ∀ v < 2 ^ t, hits elements (fun x => low x % 2 ^ t = v) * 2 ^ t = elements.length)
    (K : ℕ) (hK : (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length ≤ 2 ^ K)
    (f : Front F) (size : f.size = 2 ^ (lv.cols + 1)) :
    let Q := (lv.strata.flatMap fun c => (List.range (2 ^ c)).map fun s => (c, s)).length
    hits (draws elements (Q + K)) (fun r =>
      let pos := positions low lv (List.ofFn fun i : Fin Q => r ⟨i.val, by omega⟩)
      let alpha := List.ofFn fun j : Fin K => r ⟨Q + j.val, by omega⟩
      let rows := pos.map word
      (∀ j < Q, (word (pos.getD j 0)).length = 2 ^ lv.lanes + extraLanes) ∧
      Wide.lift (A := F) (enforced packing.pack rounds alpha (rows.map (·.take (2 ^ lv.lanes)))) +
        blindSum ω packing.pack padding lv rep pair ybar pos alpha rows =
          ({ f.withTable g with weight := consistency ω lv pos alpha } : Front F).inner) ≤
      (elements.length * (2 ^ lv.d - (radius + 1))) ^ Q / (2 ^ lv.d) ^ Q * elements.length ^ K +
        elements.length ^ Q * (K * elements.length ^ (K - 1)) := by
  intro Q
  let pos := fun x : Fin Q → F => positions low lv (List.ofFn x)
  let read := fun (x : Fin Q → F) (a : Fin K → F) =>
    let rows := (pos x).map word
    Wide.lift (A := F) (enforced packing.pack rounds (List.ofFn a) (rows.map (·.take (2 ^ lv.lanes)))) +
      blindSum ω packing.pack padding lv rep pair ybar (pos x) (List.ofFn a) rows
  let C := fun (x : Fin Q → F) (a : Fin K → F) =>
    ({ f.withTable g with weight := consistency ω lv (pos x) (List.ofFn a) } : Front F).inner
  refine kept_sum ω low elements nodup lv radius (2 ^ lv.lanes + extraLanes) word
    (hiddenFold packing ω padding lv rep pair ybar rounds word) g far uniform K hK read ?_ C ?_
  · intro x a
    have eq := hidden_enforced_positions packing ω padding lv rep pair ybar rounds (List.ofFn a) (pos x) word
    rw [show (pos x).length = Q from positions_length low lv x] at eq
    exact eq
  · intro x a
    have eq := consistency_inner ω lv (pos x) (List.ofFn a) f g size
    rw [show (pos x).length = Q from positions_length low lv x] at eq
    exact eq

end Constructions.FlockTyped
