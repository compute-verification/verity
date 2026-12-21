import security.Proofs.Examples.History
import security.Proofs.Accounting.Compute.Bound
import security.Definitions.Goals
import security.Proofs.Finite

namespace Verity.Example
open Party PoUW
namespace Chain

variable {Run : Type} {r k n : Nat}
    (commit : Commit r k) (child : ProductProof (Obs k) r k) (links : List (Fin 4))
    (reg : Run → Option (Bits k))
    (t : Run → Nat → Transcript commit child) (τ : Run → Nat → Bits 19)

/-- Support for the declarations actually reconstructed from the records.
    The supplied early bits need no correctness assumption. -/
def explained (w : Run) :=
  ∀ i, i ≤ links.length → ∀ d,
    (system commit child 2).result verifier
      (incoming commit child (reg w) (t w) links i,()) (t w i) = some d →
    supports commit child d (t w i) (τ w i)

variable {commit child links reg t τ} in
/-- An explanation of a whole history restricts to every prefix. Links
    are stored newest first. All earlier input commitments stay the same. -/
theorem explained.restrict {past : List (Fin 4)} (sub : past <:+ links)
    {w : Run} (h : explained commit child links reg t τ w) :
    explained commit child past reg t τ w := by
  intro i hi d read
  apply h i (Nat.le_trans hi sub.length_le) d
  cases i with
  | zero => exact read
  | succ i =>
    obtain ⟨later,e⟩ := sub.reverse
    rw [incoming,← e,List.getElem?_append_left (by rw [List.length_reverse]; exact hi)]
    exact read

abbrev Block (links : List (Fin 4)) := Fin (links.length + 1) × Fin 4

def errors (links : List (Fin 4)) (w : Run) (b : Block links) := M (τ w b.1.val) b.2

/-- The early assignment can be inconsistent outside the sample. -/
def possible (w : Run) := ∀ i, i ≤ links.length → ¬ M (τ w i) (picked commit child (t w i))

def missed (ds : List (Block links → Bool)) (w : Run) :=
  possible commit child links t τ w ∧ ¬ ∃ D ∈ ds, covers D (errors τ links w)

variable (group : (diagram links).Gate → Fin n) (c limit : Nat)
local notation "passed" => (fun w => verify commit child (reg w) (t w) links group c limit = true)
local notation "good" => explained commit child links reg t τ
local notation "usable" => (fun w => passed w ∧ good w)
local notation "faults" => errors τ links

/-- The same explanation rules out local errors at the samples and
    identifies every shared bit, even at a missed product. -/
theorem sampled (w : Run) (ok : evidence commit child (reg w) (t w) links = true) (support : good w) :
    possible commit child links t τ w ∧
      ∀ i j, links.reverse[i]? = some j → τ w (i+1) 0 = τ w i (Salted.resultGate j) := by
  obtain ⟨d,h,_,joint⟩ := account commit child (reg w) (t w) links ok
  obtain ⟨ρ,joint,_,correct⟩ := joint (τ w) fun i => support i.val (by omega) (d i) (h i).1
  constructor
  · intro i hi
    let j : Fin (links.length+1) := ⟨i,by omega⟩
    exact (complete_correct ..).mp ((product_iff _ links ρ joint j _).mp (correct j))
  · intro i j hit
    simpa only [complete_left,complete_result] using sharedValue _ links ρ joint i j hit

/-- Aggregate any task bound on each covered family. An unsupported
    history costs one outcome, however many periods lack support. -/
theorem protection (runs : List Run) (ds : List (Block links → Bool))
    (goal : Run → Prop) (η : (Block links → Bool) → Nat)
    (small : ∀ D ∈ ds, hits runs (fun w => (usable w ∧ covers D (faults w)) ∧ goal w) ≤ η D) :
    hits runs (fun w => passed w ∧ goal w) ≤
      hits runs (fun w => passed w ∧ ¬good w) +
        (hits runs (missed commit child links t τ ds) + (ds.map η).sum) := by
  let wins := fun D w => (usable w ∧ covers D (faults w)) ∧ goal w
  refine Nat.le_trans (hits.split runs (c := fun w => usable w ∧ goal w) ?_)
    (Nat.add_le_add (Nat.le_refl _) (Nat.le_trans (hits.split runs ?_)
      (Nat.add_le_add (Nat.le_refl _) (hits.union runs ds wins η small))))
  · rintro w ⟨ok,win⟩
    by_cases h : good w
    · exact .inr ⟨⟨ok,h⟩,win⟩
    · exact .inl ⟨ok,h⟩
  · rintro w ⟨ok,win⟩
    by_cases hit : ∃ D ∈ ds, covers D (faults w)
    · obtain ⟨D,mem,covered⟩ := hit
      exact .inr ⟨D,mem,⟨ok,covered⟩,win⟩
    · exact .inl ⟨(sampled commit child links reg t τ w (Bool.and_eq_true_iff.mp ok.1).2 ok.2).1,hit⟩

end Chain

/-- Transfer a task bound to a fixed prohibited set. A prohibited actual
    computation must achieve the specified task on that same run. -/
theorem sound {C Run : Type} {one task : Run → Prop} {runs : List Run} {limit : Nat}
    (actual : Run → C) (prohibited : C → Prop)
    (implies : ∀ w, prohibited (actual w) → task w)
    (bound : hits runs (fun w => one w ∧ task w) ≤ limit) :
    Security.Sound one actual prohibited (fun event => hits runs event ≤ limit) :=
  Nat.le_trans (hits.mono runs fun w h => ⟨h.1,implies w h.2⟩) bound

end Verity.Example
