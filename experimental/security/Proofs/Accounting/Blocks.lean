module

public import security.Proofs.Models.Hardware
public import security.Proofs.Accounting.Cut

@[expose] public section

namespace Verity.Placement
variable {Op : Nat → Type} {L : Type}
variable {C : CircuitDescription Op} (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)

def reads (g : C.Gate) : Prop := ∃ h, p.block devices ticks h ∧ g ∈ C.sources h

/-- A local value from before the window used in the window. Includes a
    value still crossing between two selected devices. -/
def carried (g : C.Gate) := p.reads devices ticks g ∧ devices (p.device g) ∧ p.tick g < ticks.lower

/-- A dependency on another location. If an earlier transfer left a local
    copy, place that copy explicitly and read it at its local device. -/
def ingress (g : C.Gate) := p.reads devices ticks g ∧ ¬devices (p.device g)

/-- Local external inputs that first become available during the window. -/
def supplied (g : C.Gate) :=
  p.reads devices ticks g ∧ devices (p.device g) ∧ ticks.lower ≤ p.tick g ∧ C.computed g = false

theorem boundary_reads (g : C.Gate) :
    C.enters (p.block devices ticks) g ↔ ¬p.block devices ticks g ∧ p.reads devices ticks g := by
  refine ⟨?_, .inr⟩
  rintro (⟨op,input⟩ | read)
  · exact (Bool.eq_false_iff.mp input op.1).elim
  · exact read

theorem boundary_iff (g : C.Gate) :
    C.enters (p.block devices ticks) g ↔ p.carried devices ticks g ∨ p.ingress devices ticks g ∨ p.supplied devices ticks g := by
  have before (read : p.reads devices ticks g) : p.tick g < ticks.upper := by
    obtain ⟨h,within,wire⟩ := read
    exact Nat.lt_of_le_of_lt (p.forward wire) within.2.2.2
  rw [boundary_reads]
  constructor
  · rintro ⟨out,read⟩
    have last := before read
    by_cases localDevice : devices (p.device g)
    · by_cases early : p.tick g < ticks.lower
      · exact .inl ⟨read,localDevice,early⟩
      have start := Nat.le_of_not_lt early
      exact .inr (.inr ⟨read,localDevice,start,Bool.eq_false_iff.mpr
        (fun op => out ⟨op,localDevice,start,last⟩)⟩)
    · exact .inr (.inl ⟨read,localDevice⟩)
  · rintro (⟨read,_,early⟩ | ⟨read,away⟩ | ⟨read,_,_,input⟩)
    · exact ⟨fun h => Nat.not_lt_of_le h.2.2.1 early,read⟩
    · exact ⟨fun h => away h.2.1,read⟩
    · exact ⟨fun h => Bool.eq_false_iff.mp input h.1,read⟩

theorem exclusive (g : C.Gate) :
    ¬(p.carried devices ticks g ∧ p.ingress devices ticks g) ∧ ¬(p.carried devices ticks g ∧ p.supplied devices ticks g) ∧
    ¬(p.ingress devices ticks g ∧ p.supplied devices ticks g) :=
  ⟨fun ⟨c,i⟩ => i.2 c.2.1, fun ⟨c,s⟩ => Nat.not_lt_of_le s.2.2.1 c.2.2,
   fun ⟨i,s⟩ => i.2 s.2.1⟩

theorem split_devices (X Y : L → Prop) (union : ∀ l, devices l ↔ X l ∨ Y l) (g : C.Gate) :
    p.block devices ticks g ↔ p.block X ticks g ∨ p.block Y ticks g := by
  simp only [block, union]
  grind

theorem split_time (t : Nat) (lo : ticks.lower ≤ t) (hi : t ≤ ticks.upper) (g : C.Gate) :
    p.block devices ticks g ↔ p.block devices ⟨ticks.lower,t⟩ g ∨ p.block devices ⟨t,ticks.upper⟩ g := by
  simp only [block]
  grind

theorem work_time (price : C.Gate → Nat) (t : Nat) (lo : ticks.lower ≤ t) (hi : t ≤ ticks.upper) :
    C.work (p.block devices ticks) price =
      C.work (p.block devices ⟨ticks.lower,t⟩) price + C.work (p.block devices ⟨t,ticks.upper⟩) price :=
  C.work_union (p.block devices ticks) _ _ price (p.split_time devices ticks t lo hi)
    (fun _ a b => Nat.not_lt_of_le b.2.2.1 a.2.2.2)

end Verity.Placement
