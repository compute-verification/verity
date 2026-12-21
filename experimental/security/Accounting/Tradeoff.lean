import security.Accounting.Compute.Block
import security.Accounting.Compute.Trace
import security.Accounting.Coverage

/-! The receiver can use every arriving bit from the start and can
    reuse wires freely. This relaxation gives a lower bound even when
    the actual computation has deadlines within the window. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {W I J : Type} {eval : ∀ {n}, Op n → Bits n → Bool}
  {E : W → Prop} {A : W → I → Bool} {Z : W → J → Bool}

namespace PoUB

/-- L r is a lower bound on the work to produce Z from local bits A
    and r incoming bits. Allow any encoding, even one chosen with
    knowledge of the answer. The receiver circuit is fixed across E. -/
def Tradeoff (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (A : W → I → Bool) (Z : W → J → Bool) (L : Nat → Nat) :=
  ∀ r (R : W → Bits r) k, fits eval E (fun w => Sum.elim (A w) (R w)) Z k → L r ≤ k

/-- The bandwidth and training bounds constrain the same feasible pairs.
    On finite tuples K gives the minimum imported bits at each work budget. -/
theorem tradeoff_iff {n : Nat} {Y : W → Fin n → Bool} {L : Nat → Nat} :
    Tradeoff eval E A Y L ↔ ∀ r k, Complexity.K eval E A Y k ≤ r → L r ≤ k := by
  constructor
  · intro h r k le
    obtain ⟨msg,fit⟩ := (Complexity.K_le eval E).mp le
    exact h r msg k fit
  · intro h r msg k fit
    exact h r k ((Complexity.K_le eval E).mpr ⟨msg,fit⟩)

/-- Every distinct bit function missing locally needs a delivery or
    a computed gate. No independence or per-output cost assumption. -/
theorem distinct (positions : List J) (different : PoUW.DistinctOn E Z positions)
    (missing : ∀ j ∈ positions, ¬∃ i, ∀ w, E w → A w i = Z w j) :
    Tradeoff eval E A Z (fun r => positions.length - r) := by
  intro r R k small
  have bound := small.lower_except positions different
    ((List.finRange r).map (Sum.inr : Fin r → I ⊕ Fin r)) (by
      intro j hj i eq
      cases i with
      | inl a => exact (missing j hj ⟨a,eq⟩).elim
      | inr b => exact List.mem_map_of_mem (List.mem_finRange b))
  exact Nat.sub_le_iff_le_add.mpr
    (by simpa using bound : positions.length ≤ k + r)

end PoUB

/-- Local state and new local inputs must be available by fixed wires.
    Merely being determined by A would give away the cost of decoding.
    The budget counts each delivery and each local operation once. -/
theorem Pebbling.receiver {Device : Type} {C : CircuitDescription Op}
    {p : Placement C Device} (q : Pebbling p) (devices : Device → Prop)
    (ticks : Std.Rco Nat) (legal : q.Legal) (x : W → C.Trace) [Nonempty I]
    (localWire : ∀ g, g ∈ q.resident devices ticks.lower ∨ p.supplied devices ticks g →
      ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g)
    (located : PoUW.Matches E (fun w => C.evaluate eval (x w)) Z
      (fun g => p.block devices ticks g ∨ C.enters (p.block devices ticks) g) (fun _ => True)) :
    fits eval E (fun w => Sum.elim (A w)
        (Pebbling.contents (q.delivered devices ticks) (q.received devices ticks)
          (C.evaluate eval (x w)))) Z
      (C.work (p.block devices ticks) (fun g => if C.computed g then 1 else 0)) := by
  classical
  let R := fun w => contents (q.delivered devices ticks) (q.received devices ticks)
    (C.evaluate eval (x w))
  have input (g : C.Gate) : ∃ i, C.enters (p.block devices ticks) g →
      ∀ w, E w → Sum.elim (A w) (R w) i = C.evaluate eval (x w) g := by
    by_cases cross : C.enters (p.block devices ticks) g
    · by_cases moved : q.enters devices ticks g
      · obtain ⟨j,h,rfl⟩ := List.getElem_of_mem (q.received_of_enters devices ticks moved)
        exact ⟨.inr ⟨j,h⟩,fun _ _ _ => by simp [R,contents,List.getElem?_eq_getElem h]⟩
      · obtain ⟨i,eq⟩ := localWire g (by
          rcases q.boundary devices ticks legal g cross with a | b | c
          · exact .inl a
          · contradiction
          · exact .inr c)
        exact ⟨.inl i,fun _ => eq⟩
    · exact ⟨.inl (Classical.choice (inferInstance : Nonempty I)),fun h => (cross h).elim⟩
  exact Accounting.producers C _ eval x E (fun w => Sum.elim (A w) (R w))
    (fun g => (input g).choose) (fun g => (input g).choose_spec) Z located

end Verity
