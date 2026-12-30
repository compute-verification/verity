module

public import security.Proofs.Transfer.Density
public import security.Proofs.Transfer.Sources
public import security.Proofs.Transfer.LimitedReuse

/-! Fix x for the gate lower bound. Fix r for the communication upper bound.
The prover has one circuit and one choice of output wires throughout. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Program InputComplexity Classical
variable {A R D I J : Type} [Nonempty I]
  {xs : List A} {rs : List R} {data : A → D → Bool}
  {X : A × R → I → Bool} {f : A → R → J → Bool}
  {L s num den : Nat} {b : Cost}

/-- At each fixed challenge reproduce the whole actual trace wherever
the chosen wires agree with f. A single successful row certifies how many
sources can be removed from the circuit on *all* its successful inputs.
The column implementation also supplies the inputs of the remaining gates. -/
theorem by_columns (C : CircuitDescription BitOp) (feed : C.Gate → I) (pin : J → C.Gate)
    (hard : ∀ x, ComputationalHardness rs (fun r => X (x,r)) (f x) L num den)
    (sources : ∀ x, SourceBound rs (fun r => X (x,r)) (f x) s num den)
    (simple : ∀ r, Within data (fun x => Sum.elim (X (x,r)) (f x r)) b)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (pos : 0 < den)
    (often : num * (pairs xs rs).length <
      den * hits (pairs xs rs) (fun w => trace C feed X w ∘ pin = f w.1 w.2)) :
    let B := C.computedGates.length - s
    L ≤ C.computedGates.length ∧
      ∀ r, Reproducible data ⟨b.cLoc,b.kLoc,b.cTot+B,b.kTot+2*B⟩
        (fun x => trace C feed X (x,r) ∘ pin = f x r) (fun x => trace C feed X (x,r)) := by
  let E (w : A × R) := trace C feed X w ∘ pin = f w.1 w.2
  obtain ⟨x,large⟩ := large_fiber (a := num) (E := E) pos (Nat.le_of_eq (Nat.mul_comm _ _)) often
  have row : num * rs.length < den * hits rs (fun r => E (x,r)) := by
    simpa [hits,List.countP_map,Function.comp_def] using large
  have enough := (sources x).actual (C := C) (feed := feed) (pin := pin)
    (E := fun r => E (x,r)) (fun _ h => h) row
  exact ⟨(hard x).lower row ⟨C, Nat.le_refl _, feed, pin, fun _ h => h⟩, by
    intro r
    obtain ⟨P,size,input,read,agree⟩ := splice C feed pin X (Function.uncurry f) E (fun _ h => h) id
    obtain ⟨g,k,w,c,low⟩ := simple r
    let out x := P.evaluate BitOp.eval (Sum.elim (X (x,r)) (f x r) ∘ input) ∘ read
    have rest : (fun x => Sum.elim (X (x,r)) (f x r)) ⟶[BitOp.eval,fun _ => True,
        C.computedGates.length - s] out := ⟨P,by omega,input,read,fun _ _ => rfl⟩
    exact ⟨out,⟨_,_,Nat.add_le_add_right w _,Nat.add_le_add_right c _,
      low.seq (Low.of_gates hc hk rest)⟩,fun x h => agree (x,r) h⟩⟩

end Verity.Transfer
