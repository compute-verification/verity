module

public import security.Proofs.Accounting.Hardware

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

namespace Verity.Pebbling
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type}
  {p : Placement C L} (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat)

def enters (g : C.Gate) := ∃ t, ticks.lower ≤ t ∧ t < ticks.upper ∧ g ∈ q.incoming devices t

theorem received_of_enters {g : C.Gate} (h : q.enters devices ticks g) : g ∈ q.received devices ticks := by
  obtain ⟨t,lo,hi,mem⟩ := h
  refine List.mem_flatten.mpr ⟨q.incoming devices t, List.mem_ofFn.mpr ⟨⟨t-ticks.lower,by omega⟩,?_⟩,mem⟩
  exact congrArg (q.incoming devices) (Nat.add_sub_of_le lo)

/-- A stored value has already been produced, including when it arrived
    via other devices. This is needed to reuse state across fresh probes. -/
theorem resident_before (atTick : Nat) (legal : q.Legal) {g : C.Gate} (mem : g ∈ q.resident devices atTick) :
    p.tick g < atTick := by
  have before (t : Nat) (x : L) (h : (x,g) ∈ q.held t) : p.tick g < t := by
    induction t generalizing x with
    | zero => rw [legal.initial] at h; contradiction
    | succ t ih =>
      have src (y) (here : q.localAt t y g) : p.tick g < t+1 := by
        rcases here with old | ⟨_,now⟩
        · exact Nat.lt_succ_of_lt (ih y old)
        · omega
      rcases legal.keep t x g h with here | ⟨d,m,_,eq⟩
      · exact src _ here
      · exact src d.src (eq ▸ (legal.send t d m).2)
  obtain ⟨⟨x,y⟩,slot,eq⟩ := List.mem_map.mp mem
  change y = g at eq
  subst y
  exact before _ x (List.mem_filter.mp slot).1

private def origin (g : C.Gate) :=
  g ∈ q.resident devices ticks.lower ∨ q.enters devices ticks g ∨
    (devices (p.device g) ∧ ticks.lower ≤ p.tick g ∧ p.tick g < ticks.upper)

/-- Trace a use backwards across internal moves and retained copies. -/
private theorem provenance (legal : q.Legal) (t : Nat) (lo : ticks.lower ≤ t) (hi : t < ticks.upper)
    (x : L) (onDevice : devices x) (g : C.Gate) (use : q.available t x g) : q.origin devices ticks g := by
  classical
  induction t using Nat.strongRecOn generalizing x with
  | ind t ih =>
    have localSource (y) (hy : devices y) (atY : q.localAt t y g) : q.origin devices ticks g := by
      rcases atY with kept | ⟨loc,when⟩
      · by_cases atCut : t = ticks.lower
        · subst t
          exact .inl (List.mem_map.mpr ⟨(y,g),List.mem_filter.mpr
            ⟨kept,decide_eq_true hy⟩,rfl⟩)
        cases t with
        | zero => omega
        | succ n =>
          exact ih n (by omega) (by omega) (by omega) y hy (legal.keep n y g kept)
      · exact .inr (.inr ⟨loc.symm ▸ hy,by omega,by omega⟩)
    rcases use with here | ⟨d,m,hd,hg⟩
    · exact localSource x onDevice here
    have dst : devices d.dst := hd.symm ▸ onDevice
    by_cases src : devices d.src
    · exact localSource d.src src (hg ▸ (legal.send _ d m).2)
    · exact .inr (.inl ⟨_,lo,hi,List.mem_map.mpr
        ⟨d,List.mem_filter.mpr ⟨m,decide_eq_true ⟨src,dst⟩⟩,hg⟩⟩)

/-- Every outside source used in the block must have been present at
    its start, copied in, or supplied locally as a new primary input. -/
theorem boundary (legal : q.Legal) (g : C.Gate) (cross : C.enters (p.block devices ticks) g) :
    g ∈ q.resident devices ticks.lower ∨ q.enters devices ticks g ∨ p.supplied devices ticks g := by
  obtain ⟨outside,h,inside,wire⟩ := (p.boundary_reads devices ticks g).mp cross
  have found := q.provenance devices ticks legal _ inside.2.2.1 inside.2.2.2 _ inside.2.1 g
    (legal.read h g wire)
  rcases found with held | moved | ⟨onDevice,lo,hi⟩
  · exact .inl held
  · exact .inr (.inl moved)
  · exact .inr (.inr ⟨⟨h,inside,wire⟩,onDevice,lo,Bool.eq_false_iff.mpr
      (fun op => outside ⟨op,onDevice,lo,hi⟩)⟩)

end Verity.Pebbling
