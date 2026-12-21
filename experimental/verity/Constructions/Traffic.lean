import verity.Semantics.Devices

namespace Verity.Traffic
open Party

/-- The public schedule for one period assigns a distinct slot to every
    frame on a directed link. Lanes distinguish simultaneous releases. -/
structure Slot where
  link : Nat
  tick : Nat
  lane : Nat
  deriving DecidableEq

/-- The schedule fixes one frame per slot in order. Each side supplies
    the payload alone. Equal frames in distinct slots remain distinct. -/
def check (slots : List Slot) (width : Nat) (declared report : Bits (slots.length * width)) : Bool :=
  decide (0 < width ∧ slots.Nodup ∧ ∀ i, declared i = report i)

variable {X O : Inputs} (slots : List Slot) (width : Nat)
  (record : X (attester 1) → O (attester 1) → Message (slots.length * width))
  (declared : X verifier → Bits (slots.length * width))

/-- Only the attester obtains the measurement. The verifier computes
    the expected payload from its own local input. -/
def protocol : Protocol O X Done :=
  Network.protocol _ record fun x => check slots width (declared x)

theorem accounted (a b : Bits (slots.length * width)) :
    check slots width a b = true ↔ 0 < width ∧ slots.Nodup ∧ a = b := by
  simp only [check,decide_eq_true_eq,funext_iff]

variable (n : Nat) (slots : List Slot) (width : Nat)
  (claims reports : Fin n → Bits (slots.length * width))

/-- The pair of period and slot names a release. Equal payloads across
    periods still occupy separate positions in the accounting. -/
def accounting : Prop :=
  ((List.finRange n).flatMap fun i => slots.map (i, ·)).Nodup ∧
    claims = reports ∧
    ((List.finRange n).flatMap fun i => List.ofFn (reports i)).length = n * (slots.length * width)

theorem periods (ok : ∀ i, check slots width (claims i) (reports i) = true) :
    accounting n slots width claims reports := by
  have checked (i : Fin n) := (accounted ..).mp (ok i)
  refine ⟨List.pairwise_flatMap.mpr ⟨?_,?_⟩, funext fun i => (checked i).2.2, ?_⟩
  · intro i _
    simpa [List.Nodup,List.pairwise_map] using (checked i).2.1
  · apply (List.nodup_finRange n).imp
    intro i j ne x hx y hy
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hx
    obtain ⟨_,_,rfl⟩ := List.mem_map.mp hy
    exact fun eq => ne (congrArg Prod.fst eq)
  · simp [List.length_flatMap,List.map_const',List.sum_replicate_nat]

end Verity.Traffic
