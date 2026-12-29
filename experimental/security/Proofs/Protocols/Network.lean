module

public import security.Definitions.Protocols.Network
public import security.Proofs.Models.Hardware

@[expose] public section

set_option autoImplicit false

namespace Verity
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}

namespace Pebbling
variable (q : Pebbling p) (devices : L → Prop) {space : L → Nat} {rate : L → L → Nat}

/-- At a mediated cut the observed directed link contains every incoming
    copy, in order, including unused copies and repeated values. -/
theorem all_incoming (fits : q.Fits space rate) {a b : L} (cut : Mediated devices rate a b)
    (t : Nat) : q.incoming devices t = (q.link a b t).map Delivery.gate := by
  classical
  unfold incoming link
  apply congrArg (List.map Delivery.gate)
  apply List.filter_congr
  intro d mem
  apply Bool.eq_iff_iff.mpr
  simp only [decide_eq_true_eq]
  have pos : 0 < rate d.src d.dst := Nat.lt_of_lt_of_le
    (List.length_pos_of_mem (List.mem_filter.mpr ⟨mem,decide_eq_true ⟨rfl,rfl⟩⟩))
    (fits.2 t d.src d.dst)
  exact ⟨fun h => cut.2.2 _ _ h.1 h.2 pos,
    fun h => ⟨h.1.symm ▸ cut.1,h.2.symm ▸ cut.2.1⟩⟩

/-- An authentic measurement fixes ingress at that tick if every route is
    covered. Repeated bits, order and empty ticks survive the projection. -/
theorem ingress {a b : L} {t : Nat} (τ : C.Trace) {report : List Bool}
    (fits : q.Fits space rate) (cut : Mediated devices rate a b)
    (seen : (q.link a b t).map (fun d => τ d.gate) = report) :
    (q.incoming devices t).map τ = report := by
  rw [q.all_incoming devices fits cut,List.map_map]
  exact seen

end Pebbling
end Verity
