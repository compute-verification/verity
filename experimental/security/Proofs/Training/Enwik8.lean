import security.Proofs.Training.Frontier
import security.Proofs.Training.Cost

/-! The learner ranges over whole input families. Verifier trials have
    their own weights. The experiment supplies the hardness assumption. -/
set_option autoImplicit false
namespace Verity.Learning.Enwik8.Study
open Training Security
variable {Op : Nat → Type} {A W I : Type} {n : Nat} (s : Study Op A W I n)

/-- Check the baseline before crediting a policy. Replaying the learner
    recovers every operand at zero extra bits. A charged word must contain
    a bit, otherwise even a positive MAC count could price an empty tuple. -/
theorem replay (hard : s.conjecture) (a : A)
    (nonempty : ∀ g, [] ∉ s.ports a g) : ¬s.prohibited budget a := by
  rintro ⟨small,pass⟩
  obtain ⟨U,_,cover,joint⟩ := hard a pass
  have pos : 0 < floor := by decide
  obtain ⟨g,hg⟩ := List.length_pos_iff_exists_mem.mp (Nat.lt_of_lt_of_le pos cover)
  obtain ⟨word,port,used⟩ := List.any_eq_true.mp (List.mem_filter.mp hg).2
  obtain ⟨i,hi⟩ := List.exists_mem_of_ne_nil word (by rintro rfl; exact nonempty g port)
  have seen : i ∈ bits (s.code a) U :=
    List.mem_eraseDups.mpr (List.mem_flatten.mpr ⟨word,List.contains_iff_mem.mp used,hi⟩)
  have free : s.given ⟶[s.eval, (fun _ => True), budget] s.values a U :=
    ⟨s.code a,small,s.feed a,_,fun _ _ => rfl⟩
  have cheap := (s.cheap_iff a U).mp ⟨0,List.length_pos_iff_exists_mem.mpr ⟨i,seen⟩,
    (Complexity.no_message _ _).mpr free⟩
  have lower := joint U (fun _ h => h)
  rw [Nat.one_mul] at lower
  exact Nat.not_lt_of_ge lower cheap

variable {limit r L num den : Nat}

/-- Total distinct imports, summed across blocks. A fixed allowance k
    charges even partially occupied blocks up to k. -/
theorem fixed {m c k : Nat} (d : A) (block : (s.code d).Gate → Fin m)
    (reg : (s.code d).Gate → Bool) (ok : (s.code d).policy reg block c k = true) :
    ((List.finRange m).map fun j => ((s.code d).chargedSources reg block j).length).sum
      ≤ m * k := by
  have bound := ((s.code d).policy_iff ..).mp ok
  generalize h : List.finRange m = js
  have len : js.length = m := by rw [← h,List.length_finRange]
  have aux (l : List (Fin m)) :
      (l.map fun j => ((s.code d).chargedSources reg block j).length).sum ≤ l.length * k := by
    induction l with
    | nil => simp
    | cons j l ih =>
      simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.add_mul,Nat.one_mul]
      rw [Nat.add_comm _ k]
      exact Nat.add_le_add (bound j).2 ih
  simpa only [len] using aux js

/-- An occupied-gate cap u/den converts an actual gate budget to
    a total import bound. Charge the cost of transferring to d explicitly. -/
theorem rate {m u extra : Nat} (a d : A) (block : (s.code d).Gate → Fin m)
    (reg : (s.code d).Gate → Bool)
    (cheap : (s.code a).computedGates.length ≤ limit)
    (size : (s.code d).computedGates.length ≤ (s.code a).computedGates.length + extra)
    (cap : ∀ j, den * ((s.code d).chargedSources reg block j).length ≤
      u * ((s.code d).groupGates block j).length) :
    den * ((List.finRange m).map fun j =>
      ((s.code d).chargedSources reg block j).length).sum ≤ u * (limit + extra) :=
  Nat.le_trans (total_budget (s.code d) block
    (budget := fun j => ((s.code d).chargedSources reg block j).length) cap)
    (Nat.mul_le_mul_left u (Nat.le_trans size (Nat.add_le_add_right cheap extra)))

/-- A comparison learner has a total import allowance of num/den.
    Count the same external source once per block that reads it.
    The strict gap forces a positive denominator. -/
theorem excludes (hard : s.conjecture)
    (gap : den * L + r * 2 * num < den * floor)
    (d : A) {m : Nat} (block : (s.code d).Gate → Fin m) (reg : (s.code d).Gate → Bool)
    (small : ∀ j, ((s.code d).groupGates block j).length ≤ budget)
    (cap : den * ((List.finRange m).map fun j =>
      ((s.code d).chargedSources reg block j).length).sum ≤ num)
    (miss : Fin m → Nat) (loss : ((List.finRange m).map miss).sum ≤ L)
    (packing : ∀ U, Joint s.eval (fun _ => True) s.given (s.code d) (s.inputs d)
      budget 1 2 U → Packed (s.code d) block (s.ports d) U r miss) :
    ¬s.passes d := by
  intro pass
  have cost := Training.cost s.eval (fun _ => True) s.given (s.code d) (s.inputs d)
    block (budget := fun j => ((s.code d).chargedSources reg block j).length)
    (hard d) pass packing (fun j _ read seen =>
      local_cost_at s.eval (fun _ => True) s.given (s.code d) reg block j
        (s.inputs d) (s.feed d) (fun _ _ _ _ _ => rfl) (small j) (Nat.le_refl _) read seen)
  simp only [Nat.one_mul] at cost
  have h := Nat.mul_le_mul_left den cost
  rw [Nat.mul_add,Nat.mul_left_comm den (r*2)] at h
  exact Nat.not_lt_of_ge (Nat.le_trans h
    (Nat.add_le_add (Nat.mul_le_mul_left den loss) (Nat.mul_le_mul_left (r*2) cap))) gap

/-- The trial selects a whole learner. All component relations share one
    explanation. Accounting must supply a comparison learner on the same
    study, with one wiring over all starts. The trials may repeat. -/
theorem sound {Seed J D : Type} (hard : s.conjecture)
    (gap : den * L + r * 2 * num < den * floor)
    (trials : List Seed) (one : Seed → Prop) (actual : Seed → A)
    (explain : Seed → D) (checks : List J) (claim : J → A → D → Prop)
    (error : J → Nat) (feasible : A → Prop) (fits : ∀ w, feasible (actual w))
    (fail : ∀ j ∈ checks, hits trials (fun w => one w ∧
      ¬claim j (actual w) (explain w)) ≤ error j)
    (transfer : ∀ a, feasible a → enforced (fun x e => ∀ j ∈ checks, claim j x e) a →
      (s.code a).computedGates.length ≤ limit →
      ∃ (d : A) (m : Nat) (block : (s.code d).Gate → Fin m)
        (reg : (s.code d).Gate → Bool) (miss : Fin m → Nat),
        (∀ i, s.train d (s.starts i) = s.train a (s.starts i)) ∧
        (∀ j, ((s.code d).groupGates block j).length ≤ budget) ∧
        den * ((List.finRange m).map fun j =>
          ((s.code d).chargedSources reg block j).length).sum ≤ num ∧
        ((List.finRange m).map miss).sum ≤ L ∧
        ∀ U, Joint s.eval (fun _ => True) s.given (s.code d) (s.inputs d)
          budget 1 2 U → Packed (s.code d) block (s.ports d) U r miss) :
    Sound one actual (s.prohibited limit) (fun event => hits trials event ≤ (checks.map error).sum) := by
  apply composition trials one actual explain checks claim error feasible _ fits fail
  rintro a ha evidence ⟨cheap,pass⟩
  obtain ⟨d,_,block,reg,miss,preserve,small,cap,loss,packed⟩ := transfer a ha evidence cheap
  apply s.excludes hard gap d block reg small cap miss loss packed
  have same : s.train d ∘ s.starts = s.train a ∘ s.starts := funext preserve
  unfold passes reaches
  rw [same]
  exact pass

end Verity.Learning.Enwik8.Study
