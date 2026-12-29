import security.Proofs.Transfer.Splice
import security.Definitions.Transfer
import security.Proofs.Communication

/-! When does checking the output of a NAND also determine one input?
All witnesses and all source choices refer to one common event. -/
set_option autoImplicit false
namespace Verity.Transfer.Parents
open Verity Program Classical

variable {W I J : Type} {X : W → I → Bool} {T : W → J → Bool} {E : W → Prop}
  {C : CircuitDescription BitOp} {feed : C.Gate → I} {pin : J → C.Gate}

/-- No output is a primary input. Any two outputs can vanish together.
Each output can be high while any two other outputs are low.
A primary zero cannot force a high output. -/
structure Tests (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop) : Prop where
  different : ∀ i a, ∃ w, E w ∧ T w i ≠ X w a
  off : ∀ i j, ∃ w, E w ∧ T w i = false ∧ T w j = false
  isolate : ∀ i j k, ∃ w, E w ∧ T w i = true ∧
    (j = i ∨ T w j = false) ∧ (k = i ∨ T w k = false)
  raw : ∀ i a, (∃ w, E w ∧ X w a = false) → ∃ w, E w ∧ X w a = false ∧ T w i = false

/-- A zero on this wire forces exactly one of the checked outputs high. -/
def Own (E : W → Prop) (T : W → J → Bool) (i : J) (v : W → Bool) :=
  (∀ w, E w → v w = false → T w i = true) ∧
  (∃ w, E w ∧ v w = false) ∧
  ∀ j, (∀ w, E w → v w = false → T w j = true) → j = i

private theorem highBit {v : Bool} (h : v ≠ false) : v = true := by cases v <;> simp_all

private theorem one_parent (tests : Tests X T E) (i : J) (a b : W → Bool)
    (ok : ∀ w, E w → T w i = !(a w && b w)) : Own E T i a ∨ Own E T i b := by
  have other (v : W → Bool) (force : ∀ w, E w → v w = false → T w i = true)
      (no : ¬ Own E T i v) :
      ∃ j, ∀ w, E w → v w = false → j ≠ i ∧ T w j = true := by
    by_cases live : ∃ w, E w ∧ v w = false
    · have alt : ∃ j, (∀ w, E w → v w = false → T w j = true) ∧ j ≠ i :=
        byContradiction fun fail => no ⟨force,live,fun j hj => byContradiction fun ne =>
          fail ⟨j,hj,ne⟩⟩
      obtain ⟨j,h,ne⟩ := alt
      exact ⟨j,fun w hw e => ⟨ne,h w hw e⟩⟩
    · exact ⟨i,fun w hw e => False.elim (live ⟨w,hw,e⟩)⟩
  apply byContradiction
  intro bad
  obtain ⟨j,ha⟩ := other a (fun w hw e => by simp [ok w hw,e]) (fun h => bad (.inl h))
  obtain ⟨k,hb⟩ := other b (fun w hw e => by simp [ok w hw,e]) (fun h => bad (.inr h))
  obtain ⟨w,hw,high,left,right⟩ := tests.isolate i j k
  have va : a w = true := highBit fun e =>
    (Bool.noConfusion ((left.resolve_left (ha w hw e).1).symm.trans (ha w hw e).2))
  have vb : b w = true := highBit fun e =>
    (Bool.noConfusion ((right.resolve_left (hb w hw e).1).symm.trans (hb w hw e).2))
  simp [ok w hw,va,vb] at high

abbrev valAt (X : W → I → Bool) (feed : C.Gate → I) (p : C.Gate) :=
  fun w => trace C feed X w p

structure Allocation (X : W → I → Bool) (T : W → J → Bool) (E : W → Prop)
    (C : CircuitDescription BitOp) (feed : C.Gate → I) (pin : J → C.Gate) where
  parent : J → C.Gate
  mate : J → C.Gate
  precedes : ∀ i, (parent i).val < (pin i).val
  equation : ∀ i w, E w → T w i = !(trace C feed X w (parent i) && trace C feed X w (mate i))
  gate : ∀ i w, trace C feed X w (pin i) = !(trace C feed X w (parent i) && trace C feed X w (mate i))
  own : ∀ i, Own E T i (valAt (C := C) X feed (parent i))
  outputs : ∀ i, C.computed (pin i) = true
  parents : ∀ i, C.computed (parent i) = true
  distinct : Function.Injective pin
  unique : Function.Injective parent
  separate : ∀ i j, pin i ≠ parent j
  /-- Every second input is either the chosen parent, always high on E,
  or a gate outside both allocated sets. -/
  extra : ∀ i, mate i = parent i ∨ (∀ w, E w → trace C feed X w (mate i) = true) ∨
    (C.computed (mate i) = true ∧ (∀ j, mate i ≠ pin j) ∧ (∀ j, mate i ≠ parent j))

private theorem inputs (tests : Tests X T E)
    (match' : ∀ w, E w → trace C feed X w ∘ pin = T w) (i : J) :
    C.computed (pin i) = true ∧ ∃ a b : C.Gate,
      (∀ w, trace C feed X w (pin i) = !(trace C feed X w a && trace C feed X w b)) ∧
      Own E T i (valAt (C := C) X feed a) ∧ a.val < (pin i).val := by
  have yes : C.computed (pin i) = true := by
    apply highBit
    intro h
    obtain ⟨w,hw,ne⟩ := tests.different i (feed (pin i))
    exact ne ((congrFun (match' w hw) i).symm.trans (C.evaluate_input _ _ _ h))
  refine ⟨yes,?_⟩
  cases e : C.gate (pin i) with
  | input => simp [CircuitDescription.computed,e] at yes
  | apply op src =>
    cases op
    let p (j : Fin 2) : C.Gate := (src j).castLE (Nat.le_of_lt (pin i).isLt)
    have eq (w : W) :
        trace C feed X w (pin i) = !(trace C feed X w (p 0) && trace C feed X w (p 1)) := by
      have h := C.evaluate_correct BitOp.eval (X w ∘ feed) (pin i)
      simp only [CircuitDescription.correctAt,e,BitOp.eval] at h
      exact h
    rcases one_parent tests i (valAt (C := C) X feed (p 0))
        (valAt (C := C) X feed (p 1)) (fun w hw =>
          (congrFun (match' w hw) i).symm.trans (eq w)) with l|r
    · exact ⟨p 0,p 1,eq,l,(src 0).isLt⟩
    · exact ⟨p 1,p 0,fun w => (eq w).trans (by rw [Bool.and_comm]),r,(src 1).isLt⟩

theorem allocate (tests : Tests X T E)
    (match' : ∀ w, E w → trace C feed X w ∘ pin = T w) :
    Nonempty (Allocation X T E C feed pin) := by
  have h := inputs (C := C) (pin := pin) (feed := feed) tests match'
  let a := fun i => (h i).2.choose
  let b := fun i => (h i).2.choose_spec.choose
  have gate (i) := (h i).2.choose_spec.choose_spec.1
  have eq i w hw := (congrFun (match' w hw) i).symm.trans (gate i w)
  have own (i) := (h i).2.choose_spec.choose_spec.2.1
  have earlier (i) := (h i).2.choose_spec.choose_spec.2.2
  have fresh (i : J) (v : C.Gate)
      (forces : ∀ w, E w → trace C feed X w v = false → T w i = true) :
      (∀ j, v ≠ pin j) ∧ ((∀ w, E w → trace C feed X w v = true) ∨ C.computed v = true) := by
    constructor
    · intro j same
      obtain ⟨w,hw,lo,z⟩ := tests.off i j
      have zero : trace C feed X w v = false := same.symm ▸ (congrFun (match' w hw) j).trans z
      exact Bool.noConfusion (lo.symm.trans (forces w hw zero))
    · apply or_iff_not_imp_right.mpr
      intro raw w hw
      have input (z) : trace C feed X z v = X z (feed v) :=
        C.evaluate_input _ _ _ (Bool.eq_false_iff.mpr raw)
      apply highBit
      intro fail
      obtain ⟨s,hs,zero,lo⟩ := tests.raw i (feed v) ⟨w,hw,(input w).symm.trans fail⟩
      exact Bool.noConfusion (lo.symm.trans (forces s hs ((input s).trans zero)))
  have computed (i) : C.computed (a i) = true := by
    refine (fresh i (a i) (own i).1).2.resolve_left ?_
    obtain ⟨w,hw,low⟩ := (own i).2.1
    exact fun high => Bool.noConfusion (low.symm.trans (high w hw))
  refine ⟨a,b,earlier,eq,gate,own,fun i => (h i).1,computed,?_,?_,?_,?_⟩
  · intro i j same
    obtain ⟨w,hw,hi,o,_⟩ := tests.isolate i j j
    apply Eq.symm
    apply o.resolve_right
    intro lo
    have v := congrFun (match' w hw) i
    simp only [Function.comp_apply,same] at v
    exact Bool.noConfusion (lo.symm.trans (((congrFun (match' w hw) j).symm.trans v).trans hi))
  · intro i j same
    apply (own j).2.2 i
    change ∀ w, E w → trace C feed X w (a j) = false → T w i = true
    rw [← same]
    exact (own i).1
  · exact fun i j => Ne.symm ((fresh j (a j) (own j).1).1 i)
  · intro i
    have force : ∀ w, E w → trace C feed X w (b i) = false → T w i = true := by
      intro w hw e
      rw [eq i w hw]
      change trace C feed X w (b i) = false at e
      change (!(trace C feed X w (a i) && trace C feed X w (b i))) = true
      simp [e]
    have clean := fresh i (b i) force
    by_cases same : b i = a i
    · exact .inl same
    refine .inr (clean.2.imp_right (fun yes => ⟨yes,clean.1,?_⟩))
    intro j eq'
    have ij := (own j).2.2 i (by rw [eq'] at force; exact force)
    exact same (ij ▸ eq')

end Verity.Transfer.Parents
