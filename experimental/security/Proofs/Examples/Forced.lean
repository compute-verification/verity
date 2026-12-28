import security.Proofs.Training.Prediction
import security.Proofs.Causality
import security.Proofs.Complexity.Subtract
import verity.circuits.Program

/-! A receiver sees n challenge bits and both constants. Its sender can
    see everything, including a private payload. The verifier asks for
    the n complemented bits. How often can the same receiver also recover
    the payload? All gate types are allowed in the upper bound. -/
set_option autoImplicit false
namespace Verity.Example.Forced
open Complexity

private theorem paired {W : Type} (runs : List W) (unique : runs.Nodup)
    (flip : W → W) (undo : ∀ w, flip (flip w) = w)
    (closed : ∀ w ∈ runs, flip w ∈ runs)
    {E : W → Prop} (many : runs.length / 2 < hits runs E) :
    ∃ w, E w ∧ E (flip w) := by
  classical
  apply Classical.byContradiction
  intro never
  let good := runs.filter fun w => decide (E w)
  have wins {w} (hw : w ∈ good) := of_decide_eq_true (List.mem_filter.mp hw).2
  have sub : good ⊆ runs := fun _ h => (List.mem_filter.mp h).1
  have nd : good.Nodup := unique.sublist List.filter_sublist
  have once : (good ++ good.map flip).Nodup := by
    refine List.nodup_append.mpr ⟨nd,List.pairwise_map.mpr (nd.imp ?_),?_⟩
    · intro u v ne eq
      exact ne (by simpa [undo] using congrArg flip eq)
    · intro u hu v hv
      obtain ⟨w,hw,rfl⟩ := List.mem_map.mp hv
      rintro rfl
      exact never ⟨w,wins hw,wins hu⟩
  have subset : good ++ good.map flip ⊆ runs := by
    intro w hw
    rcases List.mem_append.mp hw with h | h
    · exact sub h
    obtain ⟨v,hv,rfl⟩ := List.mem_map.mp h
    exact closed v (sub hv)
  have count := once.length_le_of_subset subset
  rw [List.length_append,List.length_map] at count
  rw [hits,List.countP_eq_length_filter] at many
  change runs.length / 2 < good.length at many
  omega

abbrev Draw (n m : Nat) := Bits n × Bits m
variable {n m : Nat}

def flip (j : Fin n) (w : Draw n m) : Draw n m :=
  (fun i => if i = j then !w.1 i else w.1 i, w.2)

def X := withConstants (Prod.fst : Draw n m → Bits n)
def Y (w : Draw n m) : Bits n := fun i => !w.1 i

/-- On any majority of the draws, each required bit changes while every
    other challenge bit stays put. This discharges both separation tests
    on the actual successes, even with selective aborts. -/
private theorem separate {E : Draw n m → Prop}
    (pairs : ∀ j, ∃ w, E w ∧ E (flip j w)) :
    DistinctOn E Y (List.finRange n) ∧
    ∀ j ∈ List.finRange n, ¬∃ i, ∀ w, E w → X w i = Y w j := by
  have changes (j : Fin n) (w : Draw n m) : Y w j ≠ Y (flip j w) j := by simp [Y,flip]
  constructor
  · refine List.Pairwise.imp ?_ (List.nodup_finRange n)
    intro i j ne
    obtain ⟨w,h,h'⟩ := pairs i
    by_cases eq : Y w i = Y w j
    · refine ⟨_,h',fun same => changes i w (eq.trans ?_)⟩
      rw [same]
      simp [Y,flip,Ne.symm ne]
    exact ⟨w,h,eq⟩
  · rintro j _ ⟨i,e⟩
    obtain ⟨w,h,h'⟩ := pairs j
    apply changes j w
    rw [← e w h,← e _ h']
    cases i with
    | inl b => rfl
    | inr i =>
      by_cases eq : i = j
      · subst i
        have bad := e w h
        simp [X,withConstants,Y] at bad
      simp [X,withConstants,flip,eq]

/-- Even a private result is included in Z. The verifier needs fixed
    positions only for Y. On a majority E of correct responses, count
    the draws in any subset S on which Z and the challenge identify
    the payload. S itself can be rare. -/
theorem bound {Op : Nat → Type} {O : Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k : Nat} (runs : List (Draw n m)) (unique : runs.Nodup)
    (closed : ∀ j w, w ∈ runs → flip j w ∈ runs)
    {E S : Draw n m → Prop} {Z : Draw n m → O → Bool}
    (model : X ⟶[eval,E,g,k] Z)
    (tested : Matches E Z Y (fun _ => True) (fun _ => True))
    (many : runs.length / 2 < hits runs E) (sub : ∀ w, S w → E w)
    (recover : ∀ u v, S u → S v → u.1 = v.1 → Z u = Z v → u = v) :
    hits runs S ≤ 2^n * 2^(min k (g+k-n)) := by
  have undo (j : Fin n) (w : Draw n m) : flip j (flip j w) = w := by
    refine Prod.ext ?_ rfl
    funext i
    by_cases e : i = j <;> simp [flip,e]
  obtain ⟨diff,novel⟩ := separate (fun j => paired runs unique (flip j) (undo j) (closed j) many)
  have simple : Accounting.possibilities E (joint X Y) (2^n) := by
    apply (Accounting.bits E Prod.fst).determines
    rintro ⟨b,x⟩ ⟨c,y⟩ _ _ eq
    change b = c at eq
    subst c
    rfl
  have cap := residual model _ (fun j _ => tested j trivial) diff novel simple
  rw [List.length_finRange] at cap
  apply (cap.restrict sub).count runs unique
  intro u v a b eq
  apply recover u v a b _ eq
  funext j
  obtain ⟨i,_,same⟩ := tested j trivial
  have h := (same u (sub _ a)).symm.trans ((congrFun eq i).trans (same v (sub _ b)))
  simpa [Y] using h

section
open Learning

private theorem all_draws (w : Data n) : w ∈ worlds n :=
  List.mem_flatMap.mpr ⟨w.1,complete _,List.mem_map.mpr ⟨w.2,complete _,rfl⟩⟩

/-- The training example uses the two halves of the training labels.
    The receiver starts with the first half. Test on diagonal inputs.
    The learner may return any predictor that depends on Z and its local
    information. It may do unlimited computation at prediction time. -/
theorem learning {Op : Nat → Type} {O : Type} {eval : ∀ {d}, Op d → Bits d → Bool}
    {g k : Nat} {E : Data n → Prop} {Z : Data n → O → Bool}
    (model : X ⟶[eval,E,g,k] Z)
    (tested : Matches E Z Y (fun _ => True) (fun _ => True))
    (many : (worlds n).length / 2 < hits (worlds n) E)
    (read : Bits n → (O → Bool) → Bits n → Bool) :
    hits (worlds n) (fun w => E w ∧ learned w (read w.1 (Z w))) ≤
      2^n * 2^(min k (g+k-n)) := by
  apply bound _ (Learning.unique n) (fun _ _ _ => all_draws _) model tested many
    (fun _ h => h.1)
  intro u v a b first same
  have left := a.2
  rw [first,same] at left
  exact recover (left := true) first (identifies left b.2)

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
  obtain ⟨diff,novel⟩ := separate (n := n) (m := n) (E := fun _ => True)
    (fun _ => ⟨(fun _ => false,fun _ => false),trivial,trivial⟩)
  refine ⟨⟨raw ..,low _ diff novel⟩,⟨raw ..,low _ ?_ ?_⟩,exact_fit⟩
  · refine List.Pairwise.imp ?_ (List.nodup_finRange n)
    intro i j ne
    exact ⟨(fun _ => false,basis i),trivial,by simp [weights,basis,Ne.symm ne]⟩
  · rintro j _ ⟨i,eq⟩
    have e := (eq (fun _ => false,fun _ => false) trivial).symm.trans
      (eq (fun _ => false,fun _ => true) trivial)
    contradiction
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
  by_cases many : runs.length / 2 < hits runs E
  · have h := bound runs (Learning.unique 1) (fun _ _ _ => all_draws _) both tests many
      (S := E) (fun _ => id) (fun u v a b first same => Prod.ext first (recovers u v a b same))
    rw [Nat.sub_eq_zero_of_le price,Nat.min_zero] at h
    exact h
  exact Nat.le_of_not_gt many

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
