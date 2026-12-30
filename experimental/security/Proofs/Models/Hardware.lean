module

public import security.Definitions.Models.Hardware
public import verity.circuits.Query

@[expose] public section
namespace Verity.Pebbling
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
    {p : Placement C L} (q : Pebbling p)
theorem resident_bound {space : L → Nat} {rate : L → L → Nat}
    (fits : q.Fits space rate) (x : L) (a : Nat) :
    (q.resident (· = x) a).length ≤ space x := by
  unfold resident
  rw [List.length_map]
  exact fits.1 a x

end Verity.Pebbling
