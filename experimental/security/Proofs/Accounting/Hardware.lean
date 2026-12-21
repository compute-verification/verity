import verity.circuits.Evaluation
import security.Proofs.Accounting.Blocks
import security.Proofs.Accounting.Count

namespace Verity
open Security

namespace CircuitDescription
variable {Op : Nat → Type} (C : CircuitDescription Op) {W K V : Type} (S : C.Gate → Prop)

/-- Restrict a gate assignment to the selected gates. -/
def values (τ : C.Gate → V) (g : {g // S g}) := τ g.val

/-- Hardware obligation on the runs E. The record must determine each
    outside value used inside. It may encode them jointly. -/
def covers (τ : W → C.Gate → V) (E : W → Prop) (record : W → K) :=
  ∀ g, C.enters S g → ∀ u v, E u → E v → record u = record v → τ u g = τ v g

/-- Equal boundary records force equal traces inside the block. -/
theorem determines (eval : ∀ {n}, Op n → (Fin n → V) → V) (x : W → C.Gate → V)
    {E : W → Prop} {record : W → K}
    (h : C.covers S (fun w => C.evaluate eval (x w)) E record) :
    ∀ u v, E u → E v → record u = record v →
      C.values S (C.evaluate eval (x u)) = C.values S (C.evaluate eval (x v)) := by
  intro u v a b eq
  funext g
  exact C.cut eval S (fun w : {w // E w} => x w.val) (fun w => record w.val)
    (fun i cross left right => h i cross _ _ left.property right.property)
    g.val g.property (u := ⟨u,a⟩) (v := ⟨v,b⟩) eq

end CircuitDescription

namespace Placement
variable {Op : Nat → Type} {C : CircuitDescription Op} {L W K V : Type}
  (p : Placement C L) (devices : L → Prop) (ticks : Std.Rco Nat)

/-- Discharge coverage separately at the time cut, at the spatial cut,
    and for fresh local inputs. Each can use the same joint record. -/
theorem covers_of_sources {τ : W → C.Gate → V} {E : W → Prop} {record : W → K}
    (memory : ∀ g, p.carried devices ticks g → ∀ u v, E u → E v → record u = record v → τ u g = τ v g)
    (link : ∀ g, p.ingress devices ticks g → ∀ u v, E u → E v → record u = record v → τ u g = τ v g)
    (input : ∀ g, p.supplied devices ticks g → ∀ u v, E u → E v → record u = record v → τ u g = τ v g) :
    C.covers (p.block devices ticks) τ E record := by
  intro g cross
  rcases (p.boundary_iff devices ticks g).mp cross with h | h | h
  · exact memory g h
  · exact link g h
  · exact input g h

/-- A message computed strictly before tick t cannot change with later
    inputs once the earlier inputs are fixed. All devices are included. -/
theorem before (eval : ∀ {n}, Op n → (Fin n → V) → V) (x : W → C.Gate → V)
    (t : Nat) (past : W → K)
    (delivered : ∀ g, C.computed g = false → p.tick g < t → past ⟶[∞,0] (fun w => x w g))
    (g : C.Gate) (early : p.tick g < t) :
    past ⟶[∞,0] (fun w => C.evaluate eval (x w) g) := by
  have input (i) (hi : C.computed i = false) (h : p.tick i < t) :
      past ⟶[∞,0] (fun w => C.evaluate eval (x w) i) := by
    intro u v same
    simp only [C.evaluate_input eval _ i hi]
    exact delivered i hi h same
  cases op : C.computed g with
  | false => exact input g op early
  | true =>
    apply C.cut eval (p.block (fun _ => True) ⟨0,t⟩) x past _ g ⟨op,trivial,Nat.zero_le _,early⟩
    intro i cross
    rcases (p.boundary_iff (fun _ => True) ⟨0,t⟩ i).mp cross with h | h | h
    · exact (Nat.not_lt_zero _ h.2.2).elim
    · exact (h.2 trivial).elim
    · obtain ⟨⟨j,inside,wire⟩,_,_,hi⟩ := h
      exact input i hi (Nat.lt_of_le_of_lt (p.forward wire) inside.2.2.2)

end Placement

namespace Accounting
variable {W K A V : Type} {s b c : Nat} {E : W → Prop}

/-- The incoming information at one cut. The same bound covers any
    choice of encoding. Memory and the link can hold redundant data. -/
theorem capacity (state : W → Bits s) (net : W → K) (side : W → Bits c)
    (link : possibilities E net (2^b)) :
    possibilities E (fun w => (state w,net w,side w)) (2^(s+b+c)) := by
  rw [Nat.pow_add,Nat.pow_add,Nat.mul_assoc]
  exact (bits E state).pair (link.pair (bits E side))

theorem possibilities.determines [Nonempty A] {seen : W → K} {out : W → A} {n : Nat}
    (h : possibilities E seen n)
    (fixed : ∀ u v, E u → E v → seen u = seen v → out u = out v) :
    possibilities E out n := by
  have localRule : (fun w : {w // E w} => seen w.val) ⟶[∞,0] (fun w => out w.val) :=
    fun u v => fixed _ _ u.property v.property
  obtain ⟨read,eq⟩ := localRule.factor
  exact h.map read (fun w ok => eq ⟨w,ok⟩)

/-- One joint bound on all gate values of this block, regardless of
    fanout, repeated use, recomputation or correlation among channels. -/
theorem block_bound {Op : Nat → Type} [Nonempty V] (C : CircuitDescription Op)
    (S : C.Gate → Prop) (eval : ∀ {n}, Op n → (Fin n → V) → V)
    (x : W → C.Gate → V) (state : W → Bits s) (net : W → K) (side : W → Bits c)
    (link : possibilities E net (2^b))
    (boundary : C.covers S (fun w => C.evaluate eval (x w)) E
      (fun w => (state w,net w,side w))) :
    possibilities E (fun w => C.values S (C.evaluate eval (x w))) (2^(s+b+c)) :=
  (capacity state net side link).determines (C.determines S eval x boundary)

/-- One record describing several blocks bounds their joint trace.
    A shared copy can serve any number of overlapping windows. -/
theorem together {Op : Nat → Type} {I : Type} (C : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (x : W → C.Trace) {K : Type} {N : Nat} {E : W → Prop}
    (blocks : I → C.Gate → Prop) (record : W → K) (cap : possibilities E record N)
    (coverage : ∀ i, C.covers (blocks i) (fun w => C.evaluate eval (x w)) E record) :
    possibilities E (fun w i => C.values (blocks i) (C.evaluate eval (x w))) N := by
  apply cap.determines
  intro u v hu hv eq
  funext i
  exact C.determines (blocks i) eval x (coverage i) u v hu hv eq

end Accounting
end Verity
