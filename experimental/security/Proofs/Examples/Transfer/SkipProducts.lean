module

public import security.Proofs.Examples.Transfer.RowErrors

/-! A concrete upper bound with Hamming error. Skip a part of the
    private output, predict one there, and count its expected errors.
    All checked values and the ordinary product remain exact. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
open FullHash (raw parallel select width Listed)
variable {J : Type} {h s f : Nat} {xs : List (Bits h)}

noncomputable def skipped (keep : List J) (Y : Bits h → J → Bool) (x : Bits h) (i : J) :=
  if i ∈ keep then Y x i else true

theorem partial_products (keep : List J) (left right : J → Fin h) :
    raw ⟶[BitOp.eval,fun _ => True,keep.length]
      skipped keep (PairTask.values left right) := by
  let a := Sum.inl (β := Bool) ∘ left ∘ keep.get
  let b := Sum.inl (β := Bool) ∘ right ∘ keep.get
  let pin (i : J) : Fin keep.length ⊕ (Fin h ⊕ Bool) :=
    if h : i ∈ keep then .inl (List.get_of_mem h).choose else .inr (.inr true)
  have eq : (fun x => FullHash.appendNand raw a b x ∘ pin) =
      skipped keep (PairTask.values left right) := by
    funext x i
    by_cases mem : i ∈ keep
    · have hi := (List.get_of_mem mem).choose_spec
      rw [List.get_eq_getElem] at hi
      simp [pin,skipped,mem,FullHash.appendNand,a,b,hi,raw,FullHash.nand,PairTask.values]
    · simp [pin,skipped,mem,FullHash.appendNand,raw]
  have part := select (parallel raw a b) pin
  rw [eq,show width (Fin keep.length) = keep.length from List.length_finRange] at part
  exact part

/-- Flip the two operand banks independently. Across the four
    variants each omitted product is wrong exactly once. The operand
    bits may be reused by arbitrarily many products. -/
theorem skip_success (data : Uniform xs) (left right : J → Fin h)
    (apart : ∀ i j, left i ≠ right j) (ids : List J) (size : s ≤ 4*f) :
    xs.length ≤ 4 * hits xs (fun x => mismatches ids (PairTask.values left right x)
      (skipped (ids.drop s) (PairTask.values left right) x) ≤ f) := by
  let T := PairTask.values left right
  let pred := skipped (ids.drop s) T
  let good x := mismatches ids (T x) (pred x) ≤ f
  let flips (p : Bool × Bool) (x : Bits h) (v : Fin h) :=
    x v ^^ (if ∃ i, left i = v then p.1 else p.2)
  let choices := [(false,false),(false,true),(true,false),(true,true)]
  have perm p : (xs.map (flips p)).Perm xs :=
    data.perm _ (fun x => by funext v; simp [flips])
  have yes (x : Bits h) : ∃ p ∈ choices, good (flips p x) := by
    let err i a b := decide ((x (left i) ^^ a) && (x (right i) ^^ b) = true)
    let count (l : List J) a b := l.countP (fun i => err i a b)
    have four (l : List J) : count l false false + count l false true +
        count l true false + count l true true = l.length := by
      induction l with
      | nil => rfl
      | cons i l ih =>
        simp only [count,List.countP_cons,List.length_cons] at ih ⊢
        cases a : x (left i) <;> cases b : x (right i) <;> simp [err,a,b] at ih ⊢ <;> omega
    have bound (p) : mismatches ids (T (flips p x)) (pred (flips p x)) ≤
        count (ids.take s) p.1 p.2 := by
      let fail i := decide (pred (flips p x) i ≠ T (flips p x) i)
      have empty : (ids.drop s).countP fail = 0 := by
        rw [List.countP_eq_zero]
        intro i hi
        simp [fail,pred,skipped,hi]
      change ids.countP fail ≤ _
      have eq := List.countP_append (p := fail) (l₁ := ids.take s) (l₂ := ids.drop s)
      rw [List.take_append_drop,empty,Nat.add_zero] at eq
      rw [eq,List.countP_eq_length_filter]
      unfold count
      rw [List.countP_eq_length_filter]
      apply List.Sublist.length_le
      suffices (ids.take s).filter fail =
          ((ids.take s).filter (fun i => err i p.1 p.2)).filter fail by
        rw [this]
        exact List.filter_sublist
      rw [List.filter_filter]
      apply List.filter_congr
      intro i _
      have no : ¬∃ j, left j = right i := fun ⟨j,e⟩ => apart _ _ e
      by_cases h : i ∈ ids.drop s <;> simp [fail,pred,skipped,h,T,PairTask.values,flips,no,err]
    have h := four (ids.take s)
    rw [List.length_take] at h
    by_cases a : good (flips (false,false) x)
    · exact ⟨_,List.mem_cons_self ..,a⟩
    by_cases b : good (flips (false,true) x)
    · exact ⟨(false,true),by simp [choices],b⟩
    by_cases c : good (flips (true,false) x)
    · exact ⟨(true,false),by simp [choices],c⟩
    refine ⟨(true,true),by simp [choices],?_⟩
    unfold good at *
    have h₁ := bound (false,false)
    have h₂ := bound (false,true)
    have h₃ := bound (true,false)
    have h₄ := bound (true,true)
    dsimp only at h₁ h₂ h₃ h₄
    omega
  have h := hits.union xs choices (fun p x => good (flips p x)) (fun _ => hits xs good)
    (fun p _ => Nat.le_of_eq (permute (perm p) good))
  rw [show hits xs (fun x => ∃ p ∈ choices, good (flips p x)) = xs.length from
    List.countP_eq_length.mpr (fun x _ => @decide_eq_true _ (Classical.propDecidable _) (yes x))] at h
  change xs.length ≤ 4 * hits xs good
  simp only [choices,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil] at h
  omega

namespace Shared.Example
open EdgeProducts (X)
open FullHash (wires)

/-- The same circuit supplies the checked report and the ordinary
    product on every draw. Its private answer can ignore all 4f
    selected gates and attain the requested accuracy with probability
    at least 1/4 over x, independently of masks and inspection. -/
theorem tradeoff (key : Key) (inj : Function.Injective key) (tol : Nat) :
    ∃ Y : Bits inputBits → Products → Bool,
      ((@X V inputBits) ⟶[BitOp.eval,fun _ => True,cap+(extra-4*tol)]
        Complexity.joint (answer (label grid) (Raw.port key)) (fun w => Y w.1)) ∧
      ∀ inputs : List (Bits inputBits), Uniform inputs →
        inputs.length ≤ 4 * hits inputs (fun x =>
          mismatches (Raw.terms tiles side terms) (Raw.target key x) (Y x) ≤ tol) := by
  let js := Raw.terms tiles side terms
  let keep := js.drop (4*tol)
  let Y := skipped keep (Raw.target key)
  have apart i j : Raw.A key i ≠ Raw.B key j := by
    intro eq
    have e : Raw.pos false i = Raw.pos true j := inj eq
    simp [Raw.pos] at e
  refine ⟨Y,?_,fun inputs data =>
    skip_success data (Raw.A key) (Raw.B key) apart js (Nat.le_refl _)⟩
  have plain := partial_products keep (Raw.A key) (Raw.B key)
  obtain ⟨C,le,f,r,ok⟩ := plain
  have copy : (fun w : EdgeProducts.Draw V inputBits => raw w.1)
      ⟶[BitOp.eval,fun _ => True,extra-4*tol] (fun w => Y w.1) := by
    have len : keep.length = extra-4*tol := by
      unfold keep js
      rw [List.length_drop,Raw.length_terms]
    exact ⟨C,Nat.le_trans le (Nat.le_of_eq len),f,r,fun w _ => ok w.1 trivial⟩
  have start : (@X V inputBits) ⟶[BitOp.eval,fun _ => True,0] (fun w => raw w.1) :=
    wires _ Sum.inl
  have recover := Complexity.compose_direct BitOp.eval _ start copy
  rw [Nat.zero_add] at recover
  exact Complexity.together BitOp.eval _ (honest _ _) recover

theorem budgets :
    (cap+(extra-4*(extra/100)))*100 ≤ cap*119 ∧
    (cap+(extra-4*(extra/50)))*100 ≤ cap*118 ∧
    (cap+(extra-4*(extra/32)))*100 ≤ cap*118 ∧
    (cap+(extra-4*(extra/26)))*100 ≤ cap*117 ∧
    cap+(extra-4*(extra/4)) = cap := by decide

end Shared.Example

end Verity.Transfer.LongDot
