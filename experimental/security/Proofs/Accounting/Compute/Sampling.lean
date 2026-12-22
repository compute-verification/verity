import security.Properties.Compute
import security.Proofs.Protocols.SPOT
import security.Proofs.Accounting.Compute.Conditional

/-! Fix the common declaration and stage-one commitments before sampling.
    The SPOT experiment ranges over sample pairs. The family E used for
    complexity is separate and must be justified for each conclusion. -/
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
variable {Block Pos : Type}

open Rounds in
/-- A successfully constructed protocol has passed the exact check
consumed by the two-stage argument, even for an opaque PoUW child. -/
theorem sufficient_of_build {I : Inputs} [DecidableEq Pos]
    (v : Party) (pouw : List Pos → Protocol I)
    (recognise : Rounds.Message → Batch Pos Block → Bool)
    (b : Batch Pos Block) (t : Target) (p : Protocol I)
    (ok : computeAccounting v pouw recognise b t = .ok p) :
    sufficient b.positions.length b.children t = true := by
  cases h : sufficient b.positions.length b.children t
  · unfold computeAccounting at ok
    rw [h] at ok
    cases ok
  · rfl

theorem samples_length (b : Batch Pos Block) :
    b.samples.length = b.positions.length * b.children := by
  rcases b with ⟨positions,needs,d⟩
  induction positions with
  | nil => simp [Batch.samples]
  | cons i tail ih => simp [Batch.samples,Nat.succ_mul] at ih ⊢; omega

/-- At least one draw per lost candidate detects an incorrect child. -/
private theorem count_uniform (positions : List Pos) (needs : Pos → List Block)
    (d : Nat) (M : Block → Bool) (pick : Pos → Block → Fin d) :
    hits (Batch.mk positions needs d).samples (fun w => ∀ b ∈ needs w.1, M b = true →
        pick w.1 b ≠ w.2) + positions.length ≤
      positions.length * d + (credited positions needs M).length := by
  classical
  let ok (w : Pos × Fin d) := ∀ b ∈ needs w.1, M b = true → pick w.1 b ≠ w.2
  induction positions with
  | nil => simp [Batch.samples,hits]
  | cons i rest ih =>
    let row := (List.finRange d).map (Prod.mk i)
    have size : row.length = d := by simp [row]
    have bound : hits row ok ≤ d := by
      unfold hits
      exact Nat.le_trans List.countP_le_length (Nat.le_of_eq size)
    change hits (row ++ (Batch.mk rest needs d).samples) ok + _ ≤ _
    have split : hits (row ++ (Batch.mk rest needs d).samples) ok =
        hits row ok + hits (Batch.mk rest needs d).samples ok :=
      List.countP_append
    rw [split,List.length_cons,Nat.succ_mul]
    change hits ((Batch.mk rest needs d).samples) ok + _ ≤ _ at ih
    unfold credited at ih ⊢
    rw [List.filter_cons]
    split
    · rw [List.length_cons]
      omega
    · next lost =>
        have lt : hits row ok < d := by
          apply Nat.lt_of_le_of_ne bound
          intro h
          apply lost
          apply List.all_eq_true.mpr
          intro b hb
          have every := List.countP_eq_length.mp (show hits row ok = row.length by omega)
          have tested : ok (i,pick i b) := @of_decide_eq_true _ (Classical.propDecidable _) (every _ (List.mem_map.mpr
            ⟨pick i b,List.mem_finRange _,rfl⟩))
          have hbad : M b ≠ true := fun he => tested b hb he rfl
          simpa using hbad
        omega

theorem sufficient_sound (b : Batch Pos Block) (t : Target) : Sufficient b t := by
  intro check M lost pick
  have bound := (of_decide_eq_true check).2.2.2.2
  have count := count_uniform b.positions b.needs b.children M pick
  refine Nat.le_of_add_le_add_right (Nat.le_trans count ?_)
  omega

variable {Op : Nat → Type}

/-- A parent with incorrect I/O has an incorrect child in every
refinement reusing that I/O. The commitments for the refinement may
depend on the first sample. Abort never counts as a positive verdict. -/
theorem two_stage (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (io : D.PartialTrace) (parent : Block → D.Gate → Prop)
    (child : Block → Fin b.children → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, child j k g)
    (apart : ∀ j k l g, child j k g → child j l g → k = l)
    (next : Pos → Block → D.PartialTrace)
    (reuse : ∀ i j, j ∈ b.needs i → ∀ g, D.boundary (parent j) g → next i j g = io g)
    (M : Block → Bool) (bad : ∀ j, M j = true ↔ incorrect D eval io parent j)
    (one exception : Pos × Fin b.children → Prop)
    (checked : ∀ w, one w → ¬exception w → ∀ j ∈ b.needs w.1,
      LocallyCorrect D eval (next w.1 j) (child j w.2)) :
    t.budget ≤ (credited b.positions b.needs M).length + t.residual ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples exception := by
  classical
  by_cases ok : t.budget ≤ (credited b.positions b.needs M).length + t.residual
  · exact Or.inl ok
  have forced (i : Pos) (j : Block) : ∃ k, j ∈ b.needs i → M j = true →
      ¬LocallyCorrect D eval (next i j) (child j k) := by
    by_cases h : j ∈ b.needs i ∧ M j = true
    · apply Classical.byContradiction
      intro none
      apply (bad j).mp h.2
      apply (refinement_iff D eval io (parent j) (child j) (cover j) (apart j)).mpr
      exact ⟨next i j, reuse i j h.1, fun k =>
        Classical.byContradiction fun e => none ⟨k,fun _ _ => e⟩⟩
    · exact ⟨⟨0,(of_decide_eq_true check).1⟩,fun hj he => (h ⟨hj,he⟩).elim⟩
  have risk := sufficient_sound b t check M (Nat.lt_of_not_ge ok)
    (fun i j => (forced i j).choose)
  refine Or.inr (Nat.le_trans (hits.split b.samples ?_) (Nat.add_le_add risk (Nat.le_refl _)))
  intro w h
  by_cases he : exception w
  · exact .inr he
  · refine .inl fun j mem hj eq => (forced w.1 j).choose_spec mem hj ?_
    rw [eq]
    exact checked w h he j mem

/-- Combine the SPOT alternative with the black-box PoUW relation.
    C may depend on both samples. For each resulting claim the same
    actual sources must work throughout E. The joint separation premise
    is additional to the individual matches. No independence of errors
    is required. -/
theorem accounting {W : Type} (b : Batch Pos Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Pos × Fin b.children → Prop)
    (spot : t.budget ≤ (credited b.positions b.needs M).length + t.residual ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples spotError)
    (C : Pos × Fin b.children → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (x : ∀ w, W → (C w).Trace) (v : Pos × Fin b.children → W → Pos → Bool)
    (budget : ∀ w, (C w).computedGates.length ≤ t.budget)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (x w a) g)
    (pouw : ∀ w, one w → ¬workError w →
      Matches E (x w) (v w) (· ∈ (C w).computedGates) (· ∈ credited b.positions b.needs M))
    (separate : ∀ w, one w → ¬workError w →
      DistinctOn E (v w) (credited b.positions b.needs M)) :
    hits b.samples (fun w => one w ∧
      ¬((given (C w) (x w) (v w) (credited b.positions b.needs M)) ⟶[eval,E,t.residual] (x w))) ≤
      t.maxUndetected + hits b.samples spotError + hits b.samples workError := by
  rcases spot with enough | rare
  · refine Nat.le_trans (hits.mono b.samples ?_) (Nat.le_add_left _ _)
    intro w h
    apply Classical.byContradiction
    intro clean
    apply h.2
    obtain ⟨r,used,unique,inside,ok⟩ := joint (C w) eval E (x w) (v w) (valid w)
      (C w).computedGates _ (pouw w h.1 clean) (separate w h.1 clean)
    have cost := charge (C w) (C w).computedGates ((List.nodup_finRange _).filter _) r unique inside
    have length := congrArg List.length used
    rw [List.length_map] at length
    have cap := budget w
    exact rebuild_trace eval (C w) E (x w) (v w) _ r used (by omega) ok
  · exact Nat.le_trans (hits.mono b.samples (fun _ h => h.1)) (Nat.le_trans rare (Nat.le_add_right _ _))

end Verity.Compute
