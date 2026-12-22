import security.Properties.Compute
import security.Proofs.Protocols.SPOT
import security.Proofs.Accounting.Compute.Trace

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
    t.minSurvivors ≤ (credited b.positions b.needs M).length ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples exception := by
  classical
  by_cases ok : t.minSurvivors ≤ (credited b.positions b.needs M).length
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

/-- Supply only the surviving positions, even if the full tuple and the
    declared tuple disagree everywhere else. Each excluded bit adds at
    most one gate to the cost of recovering the whole trace. -/
theorem restrict_positions {W : Type} {c : Nat}
    (C : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (E : W → Prop) (τ : W → C.Trace) (z declared : W → Pos → Bool)
    (positions : List Pos) (keep : Pos → Bool)
    (valid : ∀ a, E a → ∀ g, C.correctAt eval (τ a) g)
    (full : (given C τ z positions) ⟶[eval,E,c] τ)
    (agree : ∀ i ∈ positions.filter keep, ∀ a, E a → declared a i = z a i) :
    (given C τ declared (positions.filter keep)) ⟶[eval,E,c + (positions.length - (positions.filter keep).length)] τ := by
  let lost := (positions.attach.filter fun i => ¬keep i.val).map (Sum.inr (α := C.Gate))
  have size : lost.length = positions.length - (positions.filter keep).length := by
    have total := List.length_eq_countP_add_countP keep (l := positions)
    unfold lost
    rw [List.length_map, ← List.countP_eq_length_filter, ← List.countP_eq_length_filter,
        List.countP_attach (p := fun i => ¬keep i)]
    omega
  rw [← size]
  refine drop_wires C E _ τ Sum.inl eval valid ?_ full lost ?_
  · exact fun g h => ⟨.inl g,fun w _ => by simp [given,inputs,h]⟩
  rintro (g|i) outside
  · exact ⟨.inl g,fun _ _ => rfl⟩
  have kept : i.val ∈ positions.filter keep := by
    apply List.mem_filter.mpr
    refine ⟨i.property,Classical.byContradiction fun h => outside ?_⟩
    exact List.mem_map_of_mem (List.mem_filter.mpr ⟨List.mem_attach _ i,decide_eq_true h⟩)
  exact ⟨.inr ⟨i.val,kept⟩,agree _ kept⟩

/-- Count failures on the original sample space including aborts. -/
private theorem combine (b : Batch Pos Block) (t : Target)
    {one spotError workError goal : Pos × Fin b.children → Prop} {enough : Prop}
    (spot : enough ∨ hits b.samples one ≤ t.maxUndetected + hits b.samples spotError)
    (work : enough → ∀ w, one w → ¬workError w → goal w) :
    hits b.samples (fun w => one w ∧ ¬goal w) ≤
      t.maxUndetected + hits b.samples spotError + hits b.samples workError := by
  rcases spot with ok | rare
  · refine Nat.le_trans (hits.mono b.samples ?_) (Nat.le_add_left _ _)
    intro w h
    exact Classical.byContradiction fun clean => h.2 (work ok w h.1 clean)
  · exact Nat.le_trans (hits.mono b.samples (fun _ h => h.1)) (Nat.le_trans rare (Nat.le_add_right _ _))

/-- PoUW links the surviving declared bits to the corresponding bits
    of z throughout E. A separate argument prices the full tuple z jointly.
    SPOT bounds what can be lost when only the surviving bits are supplied.
    C can depend on the sample pair but is fixed across E for each pair. -/
theorem accounting {W : Type} {c : Nat} (b : Batch Pos Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Pos × Fin b.children → Prop)
    (spot : t.minSurvivors ≤ (credited b.positions b.needs M).length ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples spotError)
    (C : Pos × Fin b.children → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (z declared : Pos × Fin b.children → W → Pos → Bool)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (full : ∀ w, one w → ¬workError w →
      (given (C w) (τ w) (z w) b.positions) ⟶[eval,E,c] (τ w))
    (pouw : ∀ w, one w → ¬workError w →
      ∀ i ∈ credited b.positions b.needs M, ∀ a, E a → declared w a i = z w a i) :
    hits b.samples (fun w => one w ∧
      ¬((given (C w) (τ w) (declared w) (credited b.positions b.needs M))
        ⟶[eval,E,c + (b.positions.length - t.minSurvivors)] (τ w))) ≤
      t.maxUndetected + hits b.samples spotError + hits b.samples workError := by
  apply combine b t spot
  intro enough w h clean
  obtain ⟨q,cost,ok⟩ := restrict_positions (C w) eval E (τ w) (z w) (declared w) b.positions
    (fun i => (b.needs i).all fun j => !M j) (valid w) (full w h clean) (pouw w h clean)
  unfold credited at enough
  exact ⟨q, Nat.le_trans cost (Nat.add_le_add_left (Nat.sub_le_sub_left enough _) _),ok⟩

/-- An alternative when we can locate distinct computed sources for
    surviving bits alone. The budget counts all actual computed gates.
    This proof needs no hypothesis about the excluded positions. -/
theorem accounting_of_matches {W : Type} {u : Nat} (b : Batch Pos Block) (t : Target) (M : Block → Bool)
    (one spotError workError : Pos × Fin b.children → Prop)
    (spot : t.minSurvivors ≤ (credited b.positions b.needs M).length ∨
      hits b.samples one ≤ t.maxUndetected + hits b.samples spotError)
    (C : Pos × Fin b.children → CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool) (E : W → Prop)
    (τ : ∀ w, W → (C w).Trace) (declared : Pos × Fin b.children → W → Pos → Bool)
    (budget : ∀ w, (C w).computedGates.length ≤ u + t.minSurvivors)
    (valid : ∀ w a, E a → ∀ g, (C w).correctAt eval (τ w a) g)
    (pouw : ∀ w, one w → ¬workError w →
      Matches E (τ w) (declared w) (· ∈ (C w).computedGates) (· ∈ credited b.positions b.needs M))
    (separate : ∀ w, one w → ¬workError w →
      DistinctOn E (declared w) (credited b.positions b.needs M)) :
    hits b.samples (fun w => one w ∧
      ¬((given (C w) (τ w) (declared w) (credited b.positions b.needs M)) ⟶[eval,E,u] (τ w))) ≤
      t.maxUndetected + hits b.samples spotError + hits b.samples workError := by
  apply combine b t spot
  intro enough w h clean
  obtain ⟨r,used,unique,inside,ok⟩ := joint (C w) eval E (τ w) (declared w) (valid w)
    (C w).computedGates _ (pouw w h clean) (separate w h clean)
  have cost := charge (C w) (C w).computedGates ((List.nodup_finRange _).filter _) r unique inside
  have length := congrArg List.length used
  rw [List.length_map] at length
  have cap := budget w
  exact rebuild_trace eval (C w) E (τ w) (declared w) _ r used (by omega) ok

end Verity.Compute
