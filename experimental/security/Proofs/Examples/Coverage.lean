import security.Proofs.Examples.Audits
import security.Proofs.Examples.Protection

namespace Verity.Example.Chain
open PoUW

/-- After fixing all other randomness, each new assignment of early
    bits may depend on the samples of all earlier periods. -/
def before (early : List (Fin 4) → Bits 19) (xs : List (Fin 4)) (i : Nat) :=
  early (xs.take i)

variable {r k : Nat} (commit : Commit r k) (child : ProductProof (Obs k) r k)
    (links : List (Fin 4)) (t : List (Fin 4) → Nat → Transcript commit child)
    (early : List (Fin 4) → Bits 19)

local notation "runs" => Audits.sequences (links.length + 1)
local notation "affected" => Audits.affected (M ∘ early) []

/-- A prefix with d affected periods and clean samples suffices.
    The prefix may differ between paths. -/
theorem sample_bound (d : Nat) (event : List (Fin 4) → Prop)
    (issued : ∀ xs ∈ runs, ∀ i j, xs[i]? = some j → picked commit child (t xs i) = j)
    (sub : ∀ xs ∈ runs, event xs →
      ∃ past, past <:+ links ∧ d ≤ affected (xs.take (past.length+1)) ∧
        possible commit child past t (before early) xs) :
    hits runs event * 4^d ≤ 3^d * 4^(links.length+1) := by
  refine Nat.le_trans ?_ (Audits.bound (M ∘ early) [] _ d)
  apply Nat.mul_le_mul_right
  apply List.countP_mono_left
  simp only [decide_eq_true_eq]
  intro xs mem e
  obtain ⟨past,_,many,miss⟩ := sub xs mem e
  refine ⟨_,List.take_prefix _ _,many,(Audits.avoids_iff ..).mpr ?_⟩
  intro i j h
  have idx := (List.getElem?_eq_some_iff.mp h).choose
  rw [List.length_take] at idx
  rw [List.getElem?_take_of_lt (by omega)] at h
  rw [List.take_take,Nat.min_eq_left (by omega)]
  rw [← issued xs mem i j h,List.nil_append]
  exact miss i (by omega)

/-- Bound the sampling term of protection when the exclusions cover
    every history with fewer than d periods containing a local error. -/
theorem coverage (ds : List (Block links → Bool)) (d : Nat)
    (issued : ∀ xs ∈ runs, ∀ i j, xs[i]? = some j → picked commit child (t xs i) = j)
    (small : ∀ xs ∈ runs, affected xs < d → ∃ D ∈ ds, covers D (errors (before early) links xs)) :
    hits runs (missed commit child links t (before early) ds) * 4^d ≤ 3^d * 4^(links.length+1) :=
  sample_bound commit child links t early d _ issued fun xs mem h => by
    refine ⟨links,List.suffix_refl _,?_,h.1⟩
    rw [← Audits.length mem,List.take_length]
    exact Nat.le_of_not_gt fun few => h.2 (small xs mem few)

/-- Bound the chance that evidence through some period passes with
    at least d affected periods. Fix the send functions and salt before
    each sample. It suffices to justify early commitments at sample zero
    for the same prior records. Proof coins and observations can vary. -/
theorem verified (reg : Option (Bits k))
    (send : List (Fin 4) → ∀ p, (system commit child 2).order.Sends (Obs k) p)
    (salt : List (Fin 4) → Bool)
    (later : List (Fin 4) → Fin 4 →
      Bits (Schedule.challengeBits child.order) × Bits (13*k) × Memory.Clocks)
    (proof : ∀ claim h, establishes child.verify (hasWitness (relation commit)) claim h) :
    let record := fun h j => sample commit child (send h) (salt h) j (later h j)
    (∀ xs ∈ runs, ∀ i j, xs[i]? = some j → t xs i = record (xs.take i) j) →
    (∀ xs ∈ runs, ∀ i, i ≤ links.length → ∀ a,
      (system commit child 2).result .verifier
        (incoming commit child reg (t xs) links i,()) (record (xs.take i) 0) = some a →
      fixed commit a (early (xs.take i))) →
    (∀ xs ∈ runs,
      (∀ i j, xs[i]? = some j → picked commit child (t xs i) = j) ∧
      explained commit child links (fun _ => reg) t (before early) xs) ∧
    ∀ d, hits runs (fun xs => ∃ past, past <:+ links ∧
      d ≤ affected (xs.take (past.length+1)) ∧
      (compose commit child past).verify reg (seen commit child (t xs) past) = true)
      * 4^d ≤ 3^d * 4^(links.length+1) := by
  intro record seen pinned
  have issued (xs : List (Fin 4)) (mem : xs ∈ runs) (i : Nat) (j : Fin 4) (h : xs[i]? = some j) : picked commit child (t xs i) = j := by
    rw [seen xs mem i j h]
    exact picked_play ..
  have support xs (mem : xs ∈ runs) : explained commit child links (fun _ => reg) t (before early) xs := by
    intro i hi a ha
    have lt : i < xs.length := by rw [Audits.length mem]; omega
    rw [seen xs mem i _ (List.getElem?_eq_getElem lt)] at ha
    let h := xs.take i
    let input := incoming commit child reg (t xs) links i
    let read := (start (O := Obs k) commit).result .verifier
    have eq := (before_sample commit child (send h) (salt h) 0 xs[i] (later h 0) (later h xs[i])).1
    exact ⟨pinned xs mem i hi a ((congrArg (read input) eq).trans ha), proof _ _⟩
  refine ⟨fun xs mem => ⟨issued xs mem,support xs mem⟩, fun d =>
    sample_bound commit child links t early d _ issued ?_⟩
  rintro xs mem ⟨past,sub,many,yes⟩
  rw [compose_eq] at yes
  exact ⟨past,sub,many,(sampled commit child past (fun _ => reg) t (before early)
    xs yes ((support xs mem).restrict sub)).1⟩

end Verity.Example.Chain
