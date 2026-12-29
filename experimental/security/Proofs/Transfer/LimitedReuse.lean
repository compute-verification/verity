module

public import security.Proofs.Transfer.Simplicity
public import security.Proofs.Transfer.Splice

/-! From hardness of the declared values to bounds on the actual circuit. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity
variable {W I J A D : Type} {C : CircuitDescription BitOp}
  {ws : List W} {xs : List A} {X : W → I → Bool} {T : W → J → Bool}
  {task : W → A} {data : A → D → Bool} {E : W → Prop} {feed : C.Gate → I}
  {g K L h B α den : Nat} {b : Cost}

theorem ComputationalHardness.lower (hard : ComputationalHardness ws X T L α den)
    (large : α * ws.length < den * hits ws E) {a : Nat} (solves : X ⟶[BitOp.eval,E,a] T) :
    L ≤ a :=
  Nat.le_of_not_lt fun lt => Nat.not_le_of_gt large (hard E a solves lt)

/-- The actual circuit is one solver. This alone gives no subtraction rule. -/
theorem ComputationalHardness.actual (hard : ComputationalHardness ws X T L α den)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (large : α * ws.length < den * hits ws E) :
    L ≤ C.computedGates.length := by
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) agree
  exact hard.lower large ⟨C,Nat.le_refl _,feed,pin,ok⟩

/-- A bound on reproducing the actual trace given the declared values.
    The lower bound applies to the first circuit in the split. -/
theorem LimitedReuse.residual (reuse : LimitedReuse X T h)
    (hard : ComputationalHardness ws X T L α den)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (large : α * ws.length < den * hits ws E)
    (room : C.computedGates.length+h ≤ L+B) :
    Complexity.joint X T ⟶[BitOp.eval,E,B] trace C feed X := by
  obtain ⟨a,r,price,first,R,size,f,o,eq⟩ := reuse C feed E agree
  have lower := hard.lower large first
  exact ⟨R,by omega,f,o,eq⟩

theorem LimitedReuse.transfer (reuse : LimitedReuse X T h)
    (hard : ComputationalHardness ws X T L α den)
    (agree : Matches E (trace C feed X) T (fun _ => True) (fun _ => True))
    (large : α * ws.length < den * hits ws E)
    (simple : InformationalSimplicity ws task xs data ⟨b.cLoc,b.kLoc,g,K⟩
      (fun _ => True) (Complexity.joint X T))
    (room : C.computedGates.length+h ≤ L+B)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc) (work : g+B ≤ b.cTot) (bits : K+2*B ≤ b.kTot) :
    InformationalSimplicity ws task xs data b E (trace C feed X) :=
  simple.recover (fun _ _ => trivial)
    (reuse.residual (feed := feed) hard agree large room) hc hk work bits

end Verity.Transfer
