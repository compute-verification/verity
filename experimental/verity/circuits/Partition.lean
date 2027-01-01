module

public import verity.math.Determination

/-! A partition is a Setoid. Its relation says two gates belong to the same
    part. No ordering, names for parts, or choice of representatives is needed. -/
@[expose] public section
set_option autoImplicit false
namespace Verity
namespace Partition
variable {G D V : Type}

def byKey {K : Type} (f : G → K) : Setoid G where
  r a b := f a = f b
  iseqv := ⟨fun _ => rfl, Eq.symm, Eq.trans⟩

theorem refines_iff {K L : Type} (f : G → K) (g : G → L) :
    (∀ ⦃a b⦄, (byKey f).r a b → (byKey g).r a b) ↔ Determines f g := Iff.rfl

def restrict (π : Setoid G) (S : G → Prop) : Setoid {g // S g} where
  r a b := π.r a.val b.val
  iseqv := ⟨fun _ => π.iseqv.refl _, fun h => π.iseqv.symm h, fun h k => π.iseqv.trans h k⟩

/- A gate introduced after a prefix belongs to exactly the paths extending
   that prefix. Gates introduced together still have distinct identities.
   Only the restriction of each path's relation to its own gates matters. -/
variable (atGate : G → List V) (path : D → List V) (parts : D → Setoid G)

def ExtendsPaths (π : Setoid G) : Prop :=
  ∀ d a b, atGate a <+: path d → atGate b <+: path d → (π.r a b ↔ (parts d).r a b)

def Consistent : Prop :=
  ∀ d e a b, atGate a <+: path d → atGate b <+: path d →
    atGate a <+: path e → atGate b <+: path e → ((parts d).r a b ↔ (parts e).r a b)

/-- Path partitions extend precisely when they agree on common prefixes.
    The constructed extension refines every other extension. -/
theorem consistent_iff (covered : ∀ a, ∃ d, atGate a <+: path d) :
    Consistent atGate path parts ↔
      ∃ π, ExtendsPaths atGate path parts π ∧
        ∀ ρ, ExtendsPaths atGate path parts ρ → ∀ a b, π.r a b → ρ.r a b := by
  constructor
  · intro compatible
    -- Link each gate to its equivalent predecessors in the decision tree.
    let link (a b : G) := atGate a <+: atGate b ∧
      ∀ d, atGate b <+: path d → (parts d).r a b
    have refl (a) : link a a := ⟨List.prefix_refl _,fun d _ => (parts d).iseqv.refl a⟩
    have trans {a b c} (h : link a b) (k : link b c) : link a c :=
      ⟨h.1.trans k.1,fun d hc => (parts d).iseqv.trans (h.2 d (k.1.trans hc)) (k.2 d hc)⟩
    have extend {d a b} (le : atGate a <+: atGate b) (hb : atGate b <+: path d)
        (eq : (parts d).r a b) : link a b :=
      ⟨le,fun e h => (compatible d e a b (le.trans hb) hb (le.trans h) h).mp eq⟩
    have compare {a b c} (h : link a c) (k : link b c) : link a b ∨ link b a := by
      obtain ⟨d,hc⟩ := covered c
      have eq := (parts d).iseqv.trans (h.2 d hc) ((parts d).iseqv.symm (k.2 d hc))
      rcases List.prefix_or_prefix_of_prefix h.1 k.1 with le | le
      · exact .inl (extend le (k.1.trans hc) eq)
      · exact .inr (extend le (h.1.trans hc) ((parts d).iseqv.symm eq))
    let π : Setoid G := {
      r := fun a b => ∃ g, link g a ∧ link g b
      iseqv := by
        constructor
        · exact fun a => ⟨a,refl a,refl a⟩
        · rintro a b ⟨g,h,k⟩
          exact ⟨g,k,h⟩
        · rintro a b c ⟨g,h,k⟩ ⟨j,u,v⟩
          rcases compare k u with e | e
          · exact ⟨g,h,trans e v⟩
          · exact ⟨j,trans e h,v⟩ }
    refine ⟨π,?_,?_⟩
    · intro d a b ha hb
      constructor
      · rintro ⟨g,h,k⟩
        exact (parts d).iseqv.trans ((parts d).iseqv.symm (h.2 d ha)) (k.2 d hb)
      · intro eq
        rcases List.prefix_or_prefix_of_prefix ha hb with le | le
        · exact ⟨a,refl a,extend le hb eq⟩
        · exact ⟨b,extend le ha ((parts d).iseqv.symm eq),refl b⟩
    · intro ρ ext
      have forced {a b} (h : link a b) : ρ.r a b := by
        obtain ⟨d,hb⟩ := covered b
        exact (ext d a b (h.1.trans hb) hb).mpr (h.2 d hb)
      rintro a b ⟨g,h,k⟩
      exact ρ.iseqv.trans (ρ.iseqv.symm (forced h)) (forced k)
  · rintro ⟨π,ext,_⟩ d e a b ha hb ha' hb'
    exact (ext d a b ha hb).symm.trans (ext e a b ha' hb')

end Partition
end Verity

/- SPOT labels the selected gates with a parent and child. -/
namespace Verity.SPOT
namespace Partition

abbrev Child {B : Type} (children : B → Nat) := (b : B) × Fin (children b)

end Partition

structure Partition (G B : Type) where
  children : B → Nat
  assign : G → Option (Partition.Child children)

namespace Partition
variable {G B : Type} (p : Partition G B)

/-- Unselected gates are outside the partition. -/
def selected : Setoid {g // (p.assign g).isSome} :=
  Verity.Partition.byKey (fun g => p.assign g.val)

def child (b : B) (k : Fin (p.children b)) (g : G) := p.assign g = some ⟨b,k⟩
def parent (b : B) (g : G) := ∃ k, p.child b k g

theorem disjoint (b : B) (k l : Fin (p.children b)) (g : G)
    (left : p.child b k g) (right : p.child b l g) : k = l := by
  have eq := Option.some.inj (left.symm.trans right)
  cases eq
  rfl

/-- Group consecutive iterations of a map or scan. Both directions
    are arithmetic on indices, independent of the size of each body. -/
def uniform (count width : Nat) : Partition (Fin (count * width)) (Fin count) where
  children _ := width
  assign i :=
    have pos : 0 < width := Nat.pos_of_ne_zero fun h => by simpa [h] using i.isLt
    some ⟨⟨i.val / width, (Nat.div_lt_iff_lt_mul pos).mpr i.isLt⟩,
      ⟨i.val % width, Nat.mod_lt _ pos⟩⟩

def index {count width : Nat} (b : Fin count) (k : Fin width) : Fin (count * width) :=
  ⟨b.val * width + k.val, Nat.lt_of_lt_of_le
    (by rw [Nat.succ_mul]; omega : b.val * width + k.val < b.val.succ * width)
    (Nat.mul_le_mul_right width b.isLt)⟩

theorem assign_index {count width : Nat} (b : Fin count) (k : Fin width) :
    (uniform count width).child b k (index b k) := by
  have pos : 0 < width := Nat.zero_lt_of_lt k.isLt
  have div : (b.val * width + k.val) / width = b.val := by
    rw [Nat.mul_comm, Nat.mul_add_div pos, Nat.div_eq_of_lt k.isLt, Nat.add_zero]
  simp [child,uniform,index, div,
    Nat.mod_eq_of_lt k.isLt]

end Partition
end Verity.SPOT
