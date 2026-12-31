module

public import security.Proofs.Task
public import security.Proofs.Training.Task
public import security.Proofs.Causality
public import security.Proofs.Complexity.Subtract
public import verity.circuits.Program

/-! A receiver sees n challenge bits and both constants. Its sender can
    see everything, including a private payload. The verifier asks for
    the n complemented bits. How often can the same receiver also recover
    the payload? All gate types are allowed in the upper bound. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Example.Forced
open Complexity

abbrev Draw (n m : Nat) := Bits n × Bits m
variable {n m : Nat}

def X := withConstants (Prod.fst : Draw n m → Bits n)
def Y (w : Draw n m) : Bits n := fun i => !w.1 i

/-- Keep a coordinate whenever the retained ones do not determine it on E.
    Retained bits vary and no two are equal or opposite throughout E. -/
private theorem coordinates (E : Draw n m → Prop) (js : List (Fin n)) :
    ∃ s : List (Fin n), DistinctOn E Y s ∧
      (∀ i ∈ s, ∀ b, ¬∀ w, E w → b = Y w i) ∧
      (∀ i ∈ s, ∀ j ∈ s, ¬∀ w, E w → w.1 j = Y w i) ∧
      ∀ u v, E u → E v → (∀ i ∈ s, u.1 i = v.1 i) → ∀ j ∈ js, u.1 j = v.1 j := by
  classical
  induction js with
  | nil => exact ⟨[],by simp [DistinctOn],by simp,by simp,by simp⟩
  | cons i js ih =>
    obtain ⟨s,diff,varies,apart,read⟩ := ih
    by_cases h : ∃ u v, E u ∧ E v ∧ (∀ j ∈ s, u.1 j = v.1 j) ∧ u.1 i ≠ v.1 i
    · obtain ⟨u,v,a,b,same,ne⟩ := h
      have change : Y u i ≠ Y v i := by simpa [Y] using ne
      refine ⟨i::s,List.pairwise_cons.mpr ⟨?_,diff⟩,?_,?_,?_⟩
      · intro j hj
        by_cases e : Y u i = Y u j
        · exact ⟨v,b,fun eq => change (e.trans ((congrArg Bool.not (same j hj)).trans eq.symm))⟩
        exact ⟨u,a,e⟩
      · intro j hj t eq
        rcases List.mem_cons.mp hj with rfl|hj
        · exact change ((eq u a).symm.trans (eq v b))
        exact varies _ hj t eq
      · intro j hj l hl eq
        have e := eq u a
        rcases List.mem_cons.mp hj with rfl|jm <;> rcases List.mem_cons.mp hl with rfl|lm
        · simp [Y] at e
        · exact change (e.symm.trans ((same _ lm).trans (eq v b)))
        · exact ne (e.trans ((congrArg Bool.not (same _ jm)).trans (eq v b).symm))
        exact apart _ jm _ lm eq
      · intro x y hx hy eq j hj
        rcases List.mem_cons.mp hj with rfl|hj
        · exact eq _ (by simp)
        exact read x y hx hy (fun _ k => eq _ (List.mem_cons_of_mem _ k)) _ hj
    · refine ⟨s,diff,varies,apart,?_⟩
      intro u v a b same j hj
      rcases List.mem_cons.mp hj with rfl|hj
      · exact Classical.byContradiction fun ne => h ⟨_,_,a,b,same,ne⟩
      exact read u v a b same _ hj

/-- If the list above retains d coordinates, at least 2d−n complements
    are still distinct and unavailable. Every free complement must use
    a different one of the n−d omitted coordinates. -/
private theorem support (E : Draw n m → Prop) :
    ∃ (d : Nat) (p : List (Fin n)), 2*d ≤ n+p.length ∧
      Accounting.possibilities E (joint X Y) (2^d) ∧ DistinctOn E Y p ∧
      ∀ j ∈ p, ¬∃ i, ∀ w, E w → X w i = Y w j := by
  classical
  obtain ⟨s,diff,varies,apart,read⟩ := coordinates E (List.finRange n)
  let localWire := fun j => decide (∃ i, ∀ w, E w → X w i = Y w j)
  let old := s.filter localWire
  let fresh := s.filter fun j => decide ¬localWire j = true
  have split : s.length = old.length + fresh.length := by
    simpa only [List.countP_eq_length_filter] using List.length_eq_countP_add_countP (l := s) localWire
  have supply : Matches E Prod.fst Y (· ∉ s) (· ∈ old) := by
    intro j hj
    obtain ⟨mem,ok⟩ := List.mem_filter.mp hj
    obtain ⟨i|i,eq⟩ := of_decide_eq_true ok
    · exact (varies j mem _ eq).elim
    exact ⟨i,fun h => apart j mem i h eq,eq⟩
  obtain ⟨r,used,unique,ok⟩ := supply.assign (List.Pairwise.filter _ diff)
  have once : (s ++ r.map Prod.fst).Nodup := by
    refine List.nodup_append.mpr ⟨List.Pairwise.imp ?_ diff,unique,?_⟩
    · rintro i j ⟨w,_,h⟩ rfl
      exact h rfl
    intro i hi j hj eq
    obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hj
    exact (ok p hp).1 (eq ▸ hi)
  have len := once.length_le_of_subset (l₂ := List.finRange n) (fun _ _ => List.mem_finRange _)
  rw [List.length_append,List.length_map,List.length_finRange] at len
  have count := congrArg List.length used
  rw [List.length_map] at count
  refine ⟨s.length,fresh,by omega,?_,List.Pairwise.filter _ diff,?_⟩
  · apply (Accounting.bits E (fun w => w.1 ∘ s.get)).determines
    rintro ⟨a,b⟩ ⟨c,e⟩ h l eq
    have same : a = c := by
      funext j
      apply read _ _ h l _ j (List.mem_finRange _)
      intro i hi
      obtain ⟨i,rfl⟩ := List.mem_iff_get.mp hi
      exact congrFun eq i
    subst c
    rfl
  · intro j hj eq
    exact of_decide_eq_true (List.mem_filter.mp hj).2 (decide_eq_true eq)

/-- E is where the verifier gets the correct answers. S is any subset
    where the observation and the local challenge identify the payload.
    Selective refusal can make a required output a free wire. The loss
    in possible challenges pays for it in the product bound. -/
theorem bound {Op : Nat → Type} {O : Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k : Nat} (runs : List (Draw n m)) (unique : runs.Nodup)
    {E S : Draw n m → Prop} {Z : Draw n m → O → Bool}
    (model : X ⟶[eval,E,g,k] Z)
    (tested : Matches E Z Y (fun _ => True) (fun _ => True))
    (sub : ∀ w, S w → E w)
    (recover : ∀ u v, S u → S v → u.1 = v.1 → Z u = Z v → u = v) :
    hits runs E * hits runs S ≤ 2^(n+m+g+k) ∧
    hits runs S ≤ 2^((n+g)/2+k) ∧
    (2^(n+m) < 2 * hits runs E → hits runs S ≤ 2^(g+k)) := by
  obtain ⟨d,p,size,inputs,diff,novel⟩ := support E
  obtain ⟨u,b,_,_,paid,remaining⟩ := subtract model p (fun j _ => tested j trivial) diff novel
  have cap := capacity remaining inputs
  have all := inputs.pair (Accounting.bits E Prod.snd)
  rw [← Nat.pow_add] at cap all
  have first : hits runs E ≤ 2^(d+m) := by
    apply all.count runs unique
    intro x y _ _ eq
    have snd := congrArg Prod.snd eq
    exact Prod.ext (funext fun i => congrFun (congrArg Prod.fst eq) (.inl (.inr i)))
      snd
  have second : hits runs S ≤ 2^(d+b) := by
    apply (cap.restrict sub).count runs unique
    intro x y a b eq
    apply recover x y a b _ eq
    funext j
    obtain ⟨i,_,same⟩ := tested j trivial
    have h := (same x (sub _ a)).symm.trans ((congrFun eq i).trans (same y (sub _ b)))
    simpa [Y] using h
  refine ⟨Nat.le_trans (Nat.mul_le_mul first second) ?_,Nat.le_trans second ?_,fun many =>
    Nat.le_trans second ?_⟩
  · rw [← Nat.pow_add]
    exact Nat.pow_le_pow_right (by decide) (by omega)
  · exact Nat.pow_le_pow_right (by decide) (by omega)
  · have high : n ≤ d := by
      apply Classical.byContradiction
      intro ne
      have lo := Nat.pow_le_pow_right (by decide : 0 < 2)
        (show d+m+1 ≤ n+m by omega)
      rw [Nat.pow_succ] at lo
      omega
    exact Nat.pow_le_pow_right (by decide) (by omega)

section
open Learning

/-- Learn the diagonal predictions from two halves of the labels.
    The receiver has the first half. It may predict using an arbitrary
    function of Z and that half, with unlimited work at prediction time. -/
theorem learning {Op : Nat → Type} {O : Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k : Nat} {E : Data n → Prop} {Z : Data n → O → Bool}
    (model : X ⟶[eval,E,g,k] Z)
    (tested : Matches E Z Y (fun _ => True) (fun _ => True))
    (read : Bits n → (O → Bool) → Bits n → Bool) :
    let S := fun w => E w ∧ learned w (read w.1 (Z w))
    hits (worlds n) E * hits (worlds n) S ≤ 2^(n+n+g+k) ∧
    hits (worlds n) S ≤ 2^((n+g)/2+k) ∧
    (2^(n+n) < 2 * hits (worlds n) E → hits (worlds n) S ≤ 2^(g+k)) := by
  apply bound _ (Learning.unique n) model tested (fun _ h => h.1)
  intro u v a b first same
  have left := a.2
  rw [first,same] at left
  exact recover (left := true) first (identifies left b.2)

/-- Allow the receiver circuit, readout and output positions to depend
    on the draw. Count their joint choice once. A false acceptance is
    charged separately to the supplied protocol error. -/
theorem sound {Op : Nat → Type} {I C : Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k L δ : Nat} {one : Data n → Prop} {actual : Data n → C} {ok : C → Prop}
    (account : Security.Sound one actual (fun c => ¬ok c)
      (fun e => hits (worlds n) e ≤ δ))
    (index : Data n → I) (produce : Data n → Bits n → Bool)
    (choices : Accounting.possibilities (fun w => one w ∧ ok (actual w)) index L)
    (receiver : ∀ i,
      let E := fun w => (one w ∧ ok (actual w)) ∧ index w = i
      (∃ w, E w) → ∃ (O : Type) (Z : Data n → O → Bool)
        (read : Bits n → (O → Bool) → Bits n → Bool),
        (X ⟶[eval,E,g,k] Z) ∧ Matches E Z Y (fun _ => True) (fun _ => True) ∧
        ∀ w, E w → produce w = read w.1 (Z w)) :
    Task.Joint (worlds n) id one produce learned
      (δ + L * 2^((n+g)/2+k)) (worlds n).length := by
  apply Task.joint_count.mpr
  simp only [id_eq]
  let E := fun w => one w ∧ ok (actual w)
  let quality := fun w i => (E w ∧ index w = i) ∧ learned w (produce w)
  have each (i : I) : hits (worlds n) (fun w => quality w i) ≤ 2^((n+g)/2+k) := by
    by_cases used : ∃ w, E w ∧ index w = i
    · obtain ⟨_,_,read,model,tested,eq⟩ := receiver i used
      refine Nat.le_trans (hits.mono _ ?_) (learning model tested read).2.1
      exact fun w h => ⟨h.1,eq w h.1 ▸ h.2⟩
    have never (w) : ¬quality w i := fun h => used ⟨w,h.1⟩
    simp [hits,never]
  refine Nat.le_trans (hits.split _ ?_) (Nat.add_le_add account
    (by_count _ quality id choices each))
  rintro w ⟨yes,solves⟩
  by_cases good : ok (actual w)
  · exact .inr ⟨⟨yes,good⟩,⟨⟨yes,good⟩,rfl⟩,solves⟩
  exact .inl ⟨yes,good⟩

/-- Two verifier demands have the same exact minimum g+k. The first
    gives the learning bound above. In the second, a receiver that imports
    just the required bits can predict every diagonal label perfectly. -/
theorem equal_cost (n : Nat) {Op : Nat → Type} (eval : ∀ {d}, Op d → Bits d → Bool) :
    let price := fun (A : Data n → Bits n) =>
      (X ⟶[eval,(fun _ => True),0,n] A) ∧
      ∀ g k, (X ⟶[eval,(fun _ => True),g,k] A) → n ≤ g+k
    price Y ∧ price weights ∧ ∀ w : Data n, learned w (predict (weights w)) := by
  have low (A : Data n → Bits n)
      (apart : DistinctOn (fun _ => True) A (List.finRange n))
      (novel : ∀ j ∈ List.finRange n, ¬∃ i, ∀ w, True → X w i = A w j)
      (g k : Nat) (run : X ⟶[eval,(fun _ => True),g,k] A) : n ≤ g+k := by
    simpa using Complexity.distinct _ apart novel run
  refine ⟨⟨raw ..,low _ ?_ ?_⟩,⟨raw ..,low _ ?_ ?_⟩,exact_fit⟩
  · refine List.Pairwise.imp ?_ (List.nodup_finRange n)
    intro i j ne
    exact ⟨(basis i,fun _ => false),trivial,by simp [Y,basis,Ne.symm ne]⟩
  · rintro j _ ⟨i|i,eq⟩
    · have e := (eq (fun _ => false,fun _ => false) trivial).symm.trans
        (eq (fun _ => true,fun _ => false) trivial)
      contradiction
    · have bad := eq (fun _ => false,fun _ => false) trivial
      contradiction
  · refine List.Pairwise.imp ?_ (List.nodup_finRange n)
    intro i j ne
    exact ⟨(fun _ => false,basis i),trivial,by simp [weights,basis,Ne.symm ne]⟩
  · rintro j _ ⟨i,eq⟩
    have e := (eq (fun _ => false,fun _ => false) trivial).symm.trans
      (eq (fun _ => false,fun _ => true) trivial)
    contradiction

/-- At n=2 the receiver can use both incoming bits for perfect learning.
    Swap the challenge wires for the verifier. Exactly half the draws
    pass. This attains both unconditional bounds and shows why the
    majority threshold is strict. -/
theorem swap {Op : Nat → Type} (eval : ∀ {d}, Op d → Bits d → Bool) :
    let Z := fun w : Data 2 => joint (fun u : Data 2 => fun i => u.1 (1-i)) weights w
    let E := fun w : Data 2 => w.1 0 ≠ w.1 1
    (X ⟶[eval,(fun _ => True),0,2] Z) ∧
    Matches E Z Y (fun _ => True) (fun _ => True) ∧
    hits (worlds 2) E = 8 ∧ ∀ w, learned w (predict (Z w ∘ Sum.inr)) := by
  intro Z E
  refine ⟨?_,?_,?_,exact_fit⟩
  · let q : CircuitDescription Op := ⟨4,fun _ => .input,0,Fin.elim0,.empty,[],[]⟩
    let wire : Fin 2 ⊕ Fin 2 → Fin 4 := Sum.elim (Fin.castAdd 2) (Fin.natAdd 2)
    let feed : Fin 4 → (Bool ⊕ Fin 2) ⊕ Fin 2 :=
      fun j => Fin.addCases (m := 2) (n := 2) (fun i => .inl (.inr (1-i))) (fun i => .inr i) j
    refine ⟨weights,q,?_,feed,wire,?_⟩
    · simp [q,CircuitDescription.computedGates,CircuitDescription.computed,List.finRange]
    intro w _
    funext i
    simp only [Function.comp_apply,q.evaluate_input eval _ _ (by rfl)]
    cases i <;> simp only [wire,feed,Sum.elim_inl,Sum.elim_inr,Fin.addCases_left,Fin.addCases_right] <;> rfl
  · intro j _
    refine ⟨.inl j,trivial,?_⟩
    intro w h
    change w.1 (1-j) = !w.1 j
    have e : j = 0 ∨ j = 1 := by omega
    have ne : w.1 0 ≠ w.1 1 := h
    rcases e with rfl|rfl <;> simp <;> cases h₀ : w.1 0 <;> cases h₁ : w.1 1 <;>
      simp_all
  · rw [hits.count _ (fun w => w.1 0 != w.1 1) (by simp [E])]
    decide

end

section
open Program
private abbrev W := Draw 1 1
private def runs := Learning.worlds 1

/-- The verifier sees the first bit. The second bit is the receiver's
    private answer. The sender may choose the bit to import after seeing
    both the challenge and the payload. -/
theorem half {Op : Nat → Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k : Nat} (price : g+k ≤ 1) (Z : W → Bool → Bool)
    (model : X ⟶[eval,(fun _ => True),g,k] Z) :
    Security.Sound (fun w => Z w false = Y w 0) (fun w => (Z w true, w.2 0))
      (fun a => a.1 = a.2) (fun event => hits runs event ≤ 2) := by
  let E := fun w => Z w false = Y w 0 ∧ Z w true = w.2 0
  have both : X ⟶[eval,E,g,k] Z := restrict eval _ (fun _ _ => trivial) model
  have tests : Matches E Z Y (fun _ => True) (fun _ => True) := by
    refine fun j _ => ⟨false,trivial,?_⟩
    have eq : j = 0 := Fin.ext (by omega)
    exact fun w h => eq.symm ▸ h.1
  have recovers (u v : W) (a : E u) (b : E v) (eq : Z u = Z v) : u.2 = v.2 := by
    funext j
    have h : j = 0 := Fin.ext (by omega)
    rw [h,← a.2,← b.2,eq]
  have h := bound runs (Learning.unique 1) both tests (S := E) (fun _ => id)
    (fun u v a b first same => Prod.ext first (recovers u v a b same))
  exact Nat.le_trans h.2.1 (Nat.pow_le_pow_right (by decide : 0 < 2)
    (show (1+g)/2+k ≤ 1 by omega))

/-- Copy the required answer onto the private wire. This always passes
    the test and recovers the payload on exactly two of the four draws. -/
theorem sharp :
    (X ⟶[BitOp.eval,(fun _ => True),0,1] (fun (w : W) (_ : Bool) => Y w 0)) ∧
    hits runs (fun w => Y w 0 = w.2 0) = 2 := by
  refine ⟨project BitOp.eval _ (raw _ _ X Y 0) (fun _ => 0),?_⟩
  rw [hits.count runs (fun w => Y w 0 == w.2 0) (by simp)]
  decide

private def nand : CircuitDescription BitOp where
  size := 3
  gate
    | ⟨0,_⟩ | ⟨1,_⟩ => .input
    | ⟨2,_⟩ => .apply .nand (fun _ => 0)
  outputCount := 0
  output := Fin.elim0

private def answer (w : W) (i : Bool) := if i then w.2 0 else Y w 0

/-- A single NAND and one incoming bit suffice together. The sender
    transmits the payload and the receiver complements its challenge. -/
theorem both : X ⟶[BitOp.eval,(fun _ => True),1,1] answer := by
  let feed : nand.Gate → (Bool ⊕ Fin 1) ⊕ Fin 1 :=
    fun i => if i.val = 0 then .inl (.inr 0) else .inr 0
  refine ⟨Prod.snd,nand,by decide,feed,
    (fun i => if i then ⟨1,by decide⟩ else ⟨2,by decide⟩),?_⟩
  intro w _
  let input := joint X Prod.snd w ∘ feed
  funext i
  cases i
  · have h := nand.evaluate_correct BitOp.eval input ⟨2,by decide⟩
    change nand.evaluate BitOp.eval input ⟨2,_⟩ =
      !(nand.evaluate BitOp.eval input ⟨0,by decide⟩ && nand.evaluate BitOp.eval input ⟨0,by decide⟩) at h
    rw [Bool.and_self,nand.evaluate_input _ _ ⟨0,by decide⟩ (by rfl)] at h
    exact h
  · exact nand.evaluate_input BitOp.eval input ⟨1,by decide⟩ (by rfl)

/-- With one unit either task alone is possible. They compete only
    because the required observation carries no payload. Changing the
    verifier to ask for the payload lets one wire solve both tasks. -/
theorem either_alone :
    (X ⟶[BitOp.eval,(fun _ => True),0,1] (Y (n := 1) (m := 1))) ∧
    (X ⟶[BitOp.eval,(fun _ => True),0,1] (Prod.snd : W → Bits 1)) ∧
    (X ⟶[BitOp.eval,(fun _ => True),0,1] (fun (w : W) (_ : Bool) => w.2 0)) := by
  have payload := raw BitOp.eval (fun _ => True) X (Prod.snd : W → Bits 1) 0
  exact ⟨raw _ _ _ _ _, payload, project _ _ payload (fun _ => 0)⟩
end

end Verity.Example.Forced
