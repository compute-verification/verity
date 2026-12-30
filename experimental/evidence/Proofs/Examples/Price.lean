module

public import verity.circuits.Evaluation
public import evidence.Proofs.Training.Transfer
public import evidence.Proofs.Training.Joint
public import security.Proofs.Examples.Boolean

/-! Solve the relaxed compute problem for a 64-bit linear prediction task.
    One ordinary unit buys one XOR. Under the illustrative policy a 16-unit
    block can supply two useful bits. No method of realizing those blocks
    on a particular machine is assumed or inferred. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Example.Price
open Learning Binary Accounting

/-- Whole blocks, five percent unrestricted, with integer rounding. -/
def free (budget : Nat) := budget / 20
def blocks (budget : Nat) := (budget - free budget) / 16

private theorem price {budget : Nat} (required : 64 ≤ free budget + 2 * blocks budget) :
    387 ≤ budget := by
  unfold blocks free at required
  apply Nat.le_of_not_gt
  intro small
  have : (budget - budget / 20) / 16 ≤ 22 := by omega
  omega

theorem lower {budget : Nat} {E : Trial 64 → Prop} {y : Trial 64 → Bits 64}
    (h : reconstructible eval E y (free budget) (2 * blocks budget))
    (often : (trials 64).length <
      2 * hits (trials 64) (fun w => E w ∧ learned w.2 (predict (y w)))) :
    387 ≤ budget := price (h.necessary often)

/-- With no supplied answers, even arbitrary preprocessing within
    each side of the dataset leaves 64 gates necessary. -/
theorem ordinary_lower {g : Nat} {E : Trial 64 → Prop} {y : Trial 64 → Bits 64}
    (h : reconstructible eval E y g 0)
    (often : (trials 64).length <
      2 * hits (trials 64) (fun w => E w ∧ learned w.2 (predict (y w)))) :
    64 ≤ g := h.necessary often

/-- The first b answers are inputs and the rest are XORs. -/
private def learner (b : Nat) : CircuitDescription Op where
  size := 192
  gate g := if h : g.val < 128 + b then .input else
    .apply .add (fun j => ⟨g.val - 128 + 64*j.val,by omega⟩)
  outputCount := 64
  output i := ⟨128+i.val,by omega⟩

private def raw (w : Data 64) (j : Fin 128) : Bool :=
  if h : j.val < 64 then w.1 ⟨j.val,h⟩ else w.2 ⟨j.val-64,by omega⟩

private def useful (b : Nat) (w : Data 64) : Bits 64 :=
  fun i => if i.val < b then weights w i else false

private def feed (b : Nat) (g : (learner b).Gate) : Fin 128 ⊕ Fin 64 :=
  if h : g.val < 128 then .inl ⟨g.val,h⟩ else
    .inr ⟨g.val-128,by have : g.val < 192 := g.isLt; omega⟩

private theorem evaluate (b : Nat) (w : Data 64) :
    (learner b).evaluate eval (Sum.elim (raw w) (useful b w) ∘ feed b) ∘
      (learner b).output = weights w := by
  let x := Sum.elim (raw w) (useful b w) ∘ feed b
  let τ := (learner b).evaluate eval x
  apply funext
  intro (i : Fin 64)
  change τ ((learner b).output i) = weights w i
  by_cases paid : i.val < b
  · have input : (learner b).computed ((learner b).output i) = false := by
      simp [CircuitDescription.computed,learner,paid]
    change (learner b).evaluate eval x _ = _
    rw [CircuitDescription.evaluate_input _ _ _ _ input]
    change Sum.elim (raw w) (useful b w) (feed b ⟨128+i.val,_⟩) = _
    simp [feed,useful,paid,show ¬128+i.val < 128 by omega]
  · let left : (learner b).Gate := ⟨i.val,by change i.val < 192; omega⟩
    let right : (learner b).Gate := ⟨i.val+64,by change i.val+64 < 192; omega⟩
    have l : τ left = w.1 i := by
      have source : (learner b).computed left = false := by
        simp [CircuitDescription.computed,left,learner,show i.val < 128+b by omega]
      unfold τ
      rw [CircuitDescription.evaluate_input _ _ _ _ source]
      simp [x,Function.comp_apply,left,feed,raw,i.isLt,show i.val < 128 by omega]
    have r : τ right = w.2 i := by
      have source : (learner b).computed right = false := by
        simp [CircuitDescription.computed,right,learner,show i.val+64 < 128+b by omega]
      unfold τ
      rw [CircuitDescription.evaluate_input _ _ _ _ source]
      simp [x,Function.comp_apply,right,feed,raw,show ¬ i.val+64 < 64 by omega,show i.val+64 < 128 by omega]
    have h := (learner b).evaluate_correct eval x ((learner b).output i)
    change (learner b).correctAt eval τ ((learner b).output i) at h
    simp only [CircuitDescription.correctAt,learner,Nat.add_lt_add_iff_left,paid,
      dite_false,eval,Nat.add_sub_cancel_left] at h
    rw [show weights w i = (w.1 i ^^ w.2 i) from rfl,← l,← r]
    exact h

private theorem construct (k n g : Nat)
    (count : ((learner (k*n)).computedGates).length ≤ g) :
    reconstructible eval (fun _ => True) (fun w : Trial 64 => weights w.2) g (k*n) := by
  have release : possibilities (fun _ => True) (useful (k*n)) (2^(k*n)) := by
    let firstBits (w : Data 64) (j : Fin (k*n)) :=
      if h : j.val < 64 then weights w ⟨j.val,h⟩ else false
    apply (bits (fun _ => True) firstBits).map
      (fun z (i : Fin 64) => if h : i.val < k*n then z ⟨i.val,h⟩ else false)
    intro w _
    funext i
    by_cases h : i.val < k*n <;> simp [useful,firstBits,h,i.isLt]
  have split : separate (fun _ => True) raw := by
    refine ⟨fun j => decide (j.val < 64),?_⟩
    intro j u v _ _ eq
    by_cases h : j.val < 64 <;> simp [side,h] at eq <;> simp [raw,h,eq]
  have small : (fun x => Sum.elim (raw x) (useful (k*n) x)) ⟶[eval, (fun _ => True), g] weights :=
    ⟨learner (k*n),count,feed (k*n),(learner (k*n)).output,fun w _ => evaluate (k*n) w⟩
  simpa only [Nat.zero_add,Nat.add_zero] using from_work
    (Op := Op) (eval := @eval) (E := fun _ => True) (y := fun w : Trial 64 => weights w.2)
    (u := g) (h := 0) (r := 0) (k := k) (n := n)
    (fun w => raw w.2) (fun w => useful (k*n) w.2) (fun _ => ())
    (fun _ (_ : Unit) => False) (fun _ => 0)
    (fun _ => split) (fun _ => ⟨[()],by decide,fun _ _ => by simp⟩)
    (fun _ _ => release.restrict (fun _ _ => trivial))
    (fun _ _ => Nat.le_refl _) (fun _ _ => small)

set_option maxRecDepth 4096 in
/-- The comparison problem permits the first 46 target bits as a
    declared answer. The remaining 18 gates fit the allowance of 19. -/
theorem attainable :
    let y := fun w : Trial 64 => weights w.2
    reconstructible eval (fun _ => True) y 64 0 ∧
    reconstructible eval (fun _ => True) y (free 387) (2 * blocks 387) ∧
    ∀ w, learned w.2 (predict (y w)) :=
  ⟨construct 0 0 64 (by decide),construct 2 23 19 (by decide),fun w => exact_fit w.2⟩

/-- By the last reply, the same record has to support the store and
    the model. The shared byte is counted once. -/
theorem joint_lower {budget m δw δi : Nat} {one E F : Trial 64 → Prop}
    {y : Trial 64 → Bits 64}
    (work : reconstructible eval E y (free budget) (2 * blocks budget))
    (link : commonRecord F (fun w => predict (y w)) (2^m) (2^24))
    (missWork : hits (trials 64) (fun w => one w ∧ ¬E w) ≤ δw)
    (missLink : hits (trials 64) (fun w => one w ∧ ¬F w) ≤ δi)
    (often : (trials 64).length + 2 * max δw δi <
      2 * hits (trials 64) (fun w => one w ∧ learned w.2 (predict (y w)))) :
    387 ≤ budget ∧ 104 ≤ m := by
  obtain ⟨compute,information⟩ := requirements work link missWork missLink often
  exact ⟨price compute,by omega⟩

/-- The same successful learner witnesses both limits of the relaxation.
    This is an information budget, with no claim that a particular protocol
    can deliver these values in time. -/
theorem joint_attainable :
    ∃ y : Trial 64 → Bits 64,
      reconstructible eval (fun _ => True) y (free 387) (2 * blocks 387) ∧
      commonRecord (fun _ => True) (fun w => predict (y w)) (2^104) (2^24) ∧
      ∀ w, learned w.2 (predict (y w)) := by
  let y := fun w : Trial 64 => weights w.2
  let answers := fun w : Trial 64 => Store.selected w.1
  let record := fun w => (answers w,y w)
  have first : possibilities (fun _ => True) answers (2^40) :=
    patterns _ _ (2^8) (fun _ => bits _ _)
  have cap : possibilities (fun _ => True) record (2^104) := first.pair (bits _ y)
  refine ⟨y,attainable.2.1,final_record record cap _ ?_ ?_ ?_,attainable.2.2⟩
  · intro u v _ _ eq
    have h := (Prod.mk.inj eq).1
    exact Prod.ext (congrFun h 0) (congrFun h 3)
  · exact fun _ _ _ _ e j => congrFun (Prod.mk.inj e).1 j.succ
  · exact fun _ _ _ _ e _ => congrArg predict (Prod.mk.inj e).2

end Verity.Example.Price
