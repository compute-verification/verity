module

public import Definitions.ResourceAccounting.Guarantees.RegisteredHardware
public import Definitions.ResourceAccounting.RecordsToy
public import Proofs.Core.HardwareDescription
public import Proofs.Core.HardwareSubtree
import Mathlib.Algebra.Order.BigOperators.Group.Finset
import Mathlib.Data.Fintype.Card
import Mathlib.Data.Set.Card

/-!
# `LeakPartsRegistered`'s premises hold somewhere, and its limit is not true of every strategy

* `Records.Toy.recordsWithin`: over the toy's four runs a device's record takes at most two values, the size of its
  one-bit format (`encard_range_bool_le`).
* `LeakPartsRegistered_honest`: at the example onsite log, which is valid, and the subtree at its host `node0` with no
  memory challenger a trusted device, the toy's strategy, its gates at the host and at the certifier's place, is
  placed at the places a link may end at and has each trusted device's record within one bit, and the subtree has a
  trusted device.
  So the guarantee's three scope premises, `Registration.Valid`, `AtLinkEnds` and `RecordsWithin`, hold together at
  an instance. It does not state the limit there: the instance is not shown to meet the guarantee's four physical
  premises.
* `Records.Toy.acts_injective`, `uncertifiedLinkCapacity_le_sum`, `Records.Toy.outside_exceeds`: a strategy whose one gate
  is at the outside and one bit wider than the links' whole capacity a tick does more there, over one tick, than
  `2 ^ β°` values.
* `LeakPartsRegistered_nontrivial`: that at the example onsite log's hardware description and the same subtree, every record limit
  `0`: the limit's inequality fails. The strategy varies the outside's own input, so it does not meet `Secrets`.
-/

@[expose] public section

namespace ResourceAccounting

/-- The capacity of the uncertified links across a boundary is at most the links' whole capacity. -/
theorem uncertifiedLinkCapacity_le_sum {L E : Type*} [Fintype E] (ends : E → L × L) (β : E → ℕ) (cert X : Finset L) :
    uncertifiedLinkCapacity ends β cert X ≤ ∑ e, β e := by
  unfold uncertifiedLinkCapacity
  exact Finset.sum_le_sum_of_subset (Finset.subset_univ _)

end ResourceAccounting

namespace ResourceAccounting.Records.Toy

open Verity

/-- A function of one bit takes at most two values. -/
theorem encard_range_bool_le {α : Type*} (F : Bool → α) : (Set.range F).encard ≤ ((2 ^ 1 : ℕ) : ℕ∞) := by
  have h : (Set.univ : Set Bool).encard = ((2 ^ 1 : ℕ) : ℕ∞) := by
    rw [Set.encard_univ, ENat.card_eq_coe_fintype_card, Fintype.card_bool, pow_one]
  rw [← Set.image_univ, ← h]
  exact Set.encard_image_le F Set.univ

/-- **The toy's records are within one bit**: over the four runs, what any leaf places in its record cells during
`[0, 1)` is a function of the first secret bit, so it takes at most `2 ^ 1` values. -/
theorem recordsWithin {L : Type*} [DecidableEq L] {n : ℕ} (x : Fin n → L) (cert : Finset L) :
    RecordsWithin (strategy x) cert cells 0 1 (fun _ => 1) := by
  intro z _
  refine le_trans (Set.encard_le_encard ?_) (encard_range_bool_le fun b : Bool =>
    (run x (BitVec.ofBool b)).seen '' ↑(((run x (BitVec.ofBool b)).record {z} cells).filter fun g =>
      0 ≤ (run x (BitVec.ofBool b)).A.t g ∧ (run x (BitVec.ofBool b)).A.t g < 1))
  rintro _ ⟨r, rfl⟩
  exact ⟨r.1, rfl⟩

/-- **Runs whose gate holds different values do different things at the gate's leaf**: over the `2 ^ w` values of
one `w`-bit gate, what a location that holds the gate's leaf does during `[0, 1)` tells the value. -/
theorem acts_injective {L : Type*} [DecidableEq L] (x : Fin 1 → L) (X : Finset L) (hx : x 0 ∈ X) (w : ℕ) :
    Function.Injective fun r : Fin (2 ^ w) => (run x (BitVec.ofFin r)).acts X (Set.Ico 0 1) := by
  intro r r' h
  have h1 : ((run x (BitVec.ofFin r)).acts X (Set.Ico 0 1)).1 = ((run x (BitVec.ofFin r')).acts X (Set.Ico 0 1)).1 :=
    congrArg Prod.fst h
  have hm : (run x (BitVec.ofFin r)).seen (0 : Fin 1) ∈ ((run x (BitVec.ofFin r)).acts X (Set.Ico 0 1)).1 :=
    ⟨(0 : Fin 1), hx, ⟨Nat.le_refl 0, Nat.zero_lt_one⟩, rfl⟩
  rw [h1] at hm
  obtain ⟨g, -, -, hg⟩ := hm
  exact Fin.ext (congrArg (fun p : ℕ × L × ℕ × ℕ × ℕ => p.2.2.2.2) hg)

/-- **A strategy at the outside does more than the limit**: at a hardware description none of whose locations has the outside's id,
and a subtree at a place other than the outside, with no pinned challenger, every record limit `0` and no jitter, the
strategy whose one gate is at the outside and holds one bit more than the links' whole capacity a tick has the
outside do more over `[0, 1)` than the limit's `2 ^ β°` values, at any rates `β` of the links. -/
theorem outside_exceeds (S : HardwareDescription) (hno : ∀ x ∈ S.locs, x.id ≠ HardwareDescription.outside)
    (hk : S.kind? HardwareDescription.outside ≠ some .certifier) {i : String} (hi : i ≠ HardwareDescription.outside) (β : Fin S.links.length → ℕ) :
    ¬ ((Set.range fun r : Fin (2 ^ ((∑ e, β e) + 1)) =>
        (run (fun _ : Fin 1 => S.place HardwareDescription.outside) (BitVec.ofFin r)).acts
          (S.placesIn (S.proverUnder i ∪ (S.challengersOf ∅ i \ ∅)) ∪ S.placesIn (S.certifiersOf i ∪ ∅))ᶜ
          (Set.Ico 0 1)).encard ≤
      ((2 ^ ((∑ _y ∈ S.placesIn (S.certifiersOf i ∪ ∅), 0) +
        0 * ((Finset.Ico (0 : ℕ) 1).image id).card * (S.placesIn (S.certifiersOf i ∪ ∅)).card +
        uncertifiedLinkCapacity S.placeEnds β (S.placesIn (S.auditorsOf ∅ i)) (S.placesIn (S.proverUnder i)) *
          (1 - 0)) : ℕ) : ℕ∞)) := by
  intro h
  rw [← Set.image_univ,
    (acts_injective (fun _ : Fin 1 => S.place HardwareDescription.outside) _ (S.outside_mem_compl hno hk hi) _).encard_image,
    Set.encard_univ, ENat.card_eq_coe_fintype_card, Fintype.card_fin] at h
  have h2 := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).1 (ENat.natCast_le_natCast.1 h)
  simp only [Finset.sum_const_zero, Nat.zero_mul, Nat.zero_add, Nat.sub_zero, Nat.mul_one] at h2
  exact Nat.not_add_one_le_self _ (h2.trans (uncertifiedLinkCapacity_le_sum _ _ _ _))

end ResourceAccounting.Records.Toy

namespace ResourceAccounting.SecurityProofs

open Verity ResourceAccounting.Records

/-- **`LeakPartsRegistered`'s honest lemma**: the example onsite log is valid; at its hardware description and the subtree at `node0`,
with no memory challenger a trusted device, the toy's strategy is placed at the places a link may end at, its gates
at a host and at the certifier's place, none at a device or a memory leaf; each trusted device's record over
`[0, 1)` is within one bit; and the subtree has a trusted device, its certifier. -/
theorem LeakPartsRegistered_honest :
    Registration.Valid Registration.Example.digests Registration.Example.auditor .onsite
        [Registration.Example.onsite] ∧
      AtLinkEnds (HardwareDescription.ofLog [Registration.Example.onsite])
        (Toy.strategy fun g : Fin 2 =>
          (HardwareDescription.ofLog [Registration.Example.onsite]).place (if g = 0 then "cert0" else "node0")) ∧
      RecordsWithin
        (Toy.strategy fun g : Fin 2 =>
          (HardwareDescription.ofLog [Registration.Example.onsite]).place (if g = 0 then "cert0" else "node0"))
        ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
          ((HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" ∪ ∅)) Toy.cells 0 1 (fun _ => 1) ∧
      ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
        ((HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" ∪ ∅)).Nonempty := by
  have hend : ∀ g : Fin 2, (HardwareDescription.ofLog [Registration.Example.onsite]).linkPlace
      ((HardwareDescription.ofLog [Registration.Example.onsite]).place (if g = 0 then "cert0" else "node0")) =
        (HardwareDescription.ofLog [Registration.Example.onsite]).place (if g = 0 then "cert0" else "node0") := by
    decide +kernel
  refine ⟨Registration.Example.onsite_valid, fun _ g => hend g, Toy.recordsWithin _ _, ?_⟩
  have hplace : "cert0" ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).places := by decide +kernel
  have hkind : (HardwareDescription.ofLog [Registration.Example.onsite]).kind? "cert0" = some .certifier := by decide +kernel
  have hfar : "cert0" ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).far "node0" := by decide +kernel
  have hroot : "node0" ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).places := by decide +kernel
  have hhost : (HardwareDescription.ofLog [Registration.Example.onsite]).kind? "node0" = some .host := by decide +kernel
  have hnode : "node0" ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).proverUnder "node0" := by
    classical
    unfold HardwareDescription.proverUnder HardwareDescription.under
    refine Finset.mem_filter.2 ⟨Finset.mem_filter.2 ⟨hroot, Relation.ReflTransGen.refl⟩, ?_⟩
    intro k hk
    rw [hhost, Option.mem_def, Option.some.injEq] at hk
    subst hk
    rfl
  have hcert : "cert0" ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" := by
    classical
    unfold HardwareDescription.certifiersOf
    exact Finset.mem_filter.2 ⟨hplace, hkind, "node0", hnode, hfar⟩
  exact ⟨⟨"cert0", hplace⟩, Finset.mem_filter.2 ⟨Finset.mem_univ _, Finset.mem_union_left _ hcert⟩⟩

/-- **`LeakPartsRegistered`'s nontrivial lemma**: the limit is not true of every strategy. At the example onsite
log's hardware description and the subtree at `node0`, with no pinned challenger, every record limit `0` and no jitter, the strategy
whose one gate is at the outside and holds one bit more than the registered links' whole capacity a tick has the
outside do more over `[0, 1)` than the limit's `2 ^ β°` values, at any rates `β` of the links, the registered ones
among them. The strategy varies the outside's own input, so the coins do not reach the window only through the
subtree's secrets (`Secrets`). -/
theorem LeakPartsRegistered_nontrivial (β : Fin (HardwareDescription.ofLog [Registration.Example.onsite]).links.length → ℕ) :
    ¬ ((Set.range fun r : Fin (2 ^ ((∑ e, β e) + 1)) =>
        (Toy.run (fun _ : Fin 1 => (HardwareDescription.ofLog [Registration.Example.onsite]).place HardwareDescription.outside)
            (BitVec.ofFin r)).acts
          ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
              ((HardwareDescription.ofLog [Registration.Example.onsite]).proverUnder "node0" ∪
                ((HardwareDescription.ofLog [Registration.Example.onsite]).challengersOf ∅ "node0" \ ∅)) ∪
            (HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
              ((HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" ∪ ∅))ᶜ
          (Set.Ico 0 1)).encard ≤
      ((2 ^ ((∑ _y ∈ (HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
            ((HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" ∪ ∅), 0) +
        0 * ((Finset.Ico (0 : ℕ) 1).image id).card * ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
          ((HardwareDescription.ofLog [Registration.Example.onsite]).certifiersOf "node0" ∪ ∅)).card +
        uncertifiedLinkCapacity (HardwareDescription.ofLog [Registration.Example.onsite]).placeEnds β
          ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
            ((HardwareDescription.ofLog [Registration.Example.onsite]).auditorsOf ∅ "node0"))
          ((HardwareDescription.ofLog [Registration.Example.onsite]).placesIn
            ((HardwareDescription.ofLog [Registration.Example.onsite]).proverUnder "node0")) * (1 - 0)) : ℕ) : ℕ∞)) :=
  Toy.outside_exceeds (HardwareDescription.ofLog [Registration.Example.onsite]) (by decide +kernel) (by decide +kernel)
    (by decide +kernel) β

end ResourceAccounting.SecurityProofs
