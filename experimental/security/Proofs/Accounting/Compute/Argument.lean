import security.Proofs.Accounting.Compute.Sampling
import security.Proofs.Protocols.Circuit

/-! The circuit argument as the base of two-stage SPOT, counted over the
    joint experiment: both samples and whatever further randomness a run
    has, such as the argument's coins and an extractor's seed. -/
set_option autoImplicit false

namespace Verity
variable {A C I R : Type}

theorem sum_le (l : List I) {f g : I → Nat} (le : ∀ i ∈ l, f i ≤ g i) : (l.map f).sum ≤ (l.map g).sum := by
  induction l with
  | nil => simp
  | cons i is ih =>
    simp only [List.map_cons, List.sum_cons]
    exact Nat.add_le_add (le i List.mem_cons_self) (ih fun k hk => le k (List.mem_cons_of_mem _ hk))

theorem sum_add (l : List I) (f g : I → Nat) : (l.map fun i => f i + g i).sum = (l.map f).sum + (l.map g).sum := by
  induction l with
  | nil => rfl
  | cons i is ih => simp only [List.map_cons, List.sum_cons, ih]; omega

theorem sum_const (l : List I) (c : Nat) : (l.map fun _ => c).sum = l.length * c := by
  induction l with
  | nil => simp
  | cons i is ih => simp only [List.map_cons, List.sum_cons, List.length_cons, ih, Nat.succ_mul]; omega

namespace hits

theorem mono_mem (runs : List R) {a c : R → Prop} (sub : ∀ w ∈ runs, a w → c w) : hits runs a ≤ hits runs c := by
  apply List.countP_mono_left
  simpa only [decide_eq_true_eq] using sub

theorem flatMap (l : List I) (f : I → List R) (event : R → Prop) :
    hits (l.flatMap f) event = (l.map fun i => hits (f i) event).sum := by
  unfold hits
  rw [List.countP_flatMap]
  rfl

theorem cons (a : A) (l : List A) (event : A → Prop) : hits (a :: l) event = hits [a] event + hits l event :=
  List.countP_append (l₁ := [a])

/-- Count pairs by their first component. -/
theorem rows (l : List A) (m : List C) (event : A × C → Prop) :
    hits (l.flatMap fun a => m.map (Prod.mk a)) event = (l.map fun a => hits m fun c => event (a, c)).sum := by
  rw [flatMap]
  refine congrArg List.sum (List.map_congr_left fun a _ => ?_)
  unfold hits
  rw [List.countP_map]
  rfl

/-- Count the same pairs by their second component. -/
theorem columns (l : List A) (m : List C) (event : A × C → Prop) :
    hits (l.flatMap fun a => m.map (Prod.mk a)) event = (m.map fun c => hits l fun a => event (a, c)).sum := by
  rw [rows]
  induction l with
  | nil => simp [hits, sum_const]
  | cons a l ih =>
    have split : (m.map fun c => hits (a :: l) fun a => event (a, c)) =
        m.map fun c => hits [c] (fun c => event (a, c)) + hits l fun a => event (a, c) :=
      List.map_congr_left fun c _ => by rw [cons]; simp [hits]
    have single : hits m (fun c => event (a, c)) = (m.map fun c => hits [c] fun c => event (a, c)).sum := by
      clear split ih
      induction m with
      | nil => simp [hits]
      | cons c m ih => rw [cons, ih]; rfl
    rw [List.map_cons, List.sum_cons, ih, split, sum_add, single]

end hits
end Verity

namespace Verity.Compute
open Security PoUW
variable {Block Pos R : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}

/-- Every pair of samples under every outcome of the further randomness. -/
def Batch.joint (b : Batch Pos Block) (trials : List R) : List ((Pos × Fin b.children) × R) :=
  b.samples.flatMap fun w => trials.map (Prod.mk w)

open Classical in
/-- The reference for one refinement: the stage-one assignment on the
    parent's boundary and the stage-two assignment elsewhere. -/
noncomputable def refine (D : CircuitDescription Op) (parent : D.Gate → Prop) (first second : D.Trace) : D.Trace :=
  fun g => if D.boundary parent g then first g else second g

/-- For sample w and needed block j the verifier selects the statement
    whose claimed gates are exactly the sampled child and whose ports are
    `ports w j`. Some witness of it reads every port as the references do:
    `first`, fixed before the first challenge, on the parent's boundary,
    and `second`, fixed given the first sample, elsewhere. -/
def Explained {children : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width) (parent : Block → D.Gate → Prop)
    (child : Block → Fin children → D.Gate → Prop) (ports : Pos × Fin children → Block → Ports D.Gate width)
    (first : D.Trace) (second : Pos → D.Trace) (w : Pos × Fin children) (j : Block) : Prop :=
  ∃ a : (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness,
    CircuitStatement.Holds _ eval a ∧ CircuitStatement.Follows _ a (refine D (parent j) first (second w.1))

open Classical in
/-- Two-stage SPOT over the circuit argument. Either enough positions
    survive the blocks that are incorrect at the stage-one reference, or
    the accepted runs are at most the undetected sample pairs, once for
    each trial, and the runs accepted with a needed block unexplained.
    An unexplained block is one where the argument's extraction failed or
    a witness read a port differently from the references. -/
theorem two_stage_argument (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (commit : Commitment Blind width)
    (parent : Block → D.Gate → Prop) (child : Block → Fin b.children → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, child j k g)
    (apart : ∀ j k l g, child j k g → child j l g → k = l)
    (first : D.Trace) (second : Pos → D.Trace)
    (ports : Pos × Fin b.children → Block → Ports D.Gate width)
    (ported : ∀ w j g, D.boundary (child j w.2) g → ∃ p ∈ ports w j, g ∈ p.1.gates)
    (trials : List R) (one : (Pos × Fin b.children) × R → Prop) :
    t.minSurvivors ≤ (credited b.positions b.needs fun j =>
        decide (incorrect D eval (fun g => some (first g)) parent j)).length ∨
      hits (b.joint trials) one ≤ trials.length * t.maxUndetected +
        hits (b.joint trials) fun u => one u ∧ ∃ j ∈ b.needs u.1.1,
          ¬Explained D eval commit parent child ports first second u.1 j := by
  by_cases enough : t.minSurvivors ≤ (credited b.positions b.needs fun j =>
      decide (incorrect D eval (fun g => some (first g)) parent j)).length
  · exact .inl enough
  right
  have each (r : R) := (two_stage b t check D eval (fun g => some (first g)) parent child cover apart
    (fun i j g => some (refine D (parent j) first (second i) g)) (fun i j _ g edge => by simp [refine, edge])
    _ (fun _ => decide_eq_true_iff) (fun w => one (w, r))
    (fun w => one (w, r) ∧ ∃ j ∈ b.needs w.1, ¬Explained D eval commit parent child ports first second w j)
    fun w accepted fine j needed => by
      obtain ⟨a, holds, follows⟩ := Classical.not_not.mp fun none => fine ⟨accepted, j, needed, none⟩
      refine holds.locally_correct follows fun g edge => ?_
      obtain ⟨p, mem, inPort⟩ := ported w j g edge
      obtain ⟨i, rfl⟩ := List.get_of_mem mem
      exact ⟨i, inPort⟩).resolve_left enough
  unfold Batch.joint
  rw [hits.columns, hits.columns, ← sum_const, ← sum_add]
  exact sum_le _ fun r _ => each r

end Verity.Compute
