import verity.circuits.Evaluation
import security.Definitions.Protocols.SPOT
import security.Proofs.Causality
import security.Proofs.Protocols.Commitment
import security.Properties.SPOT

set_option autoImplicit false
namespace Verity.Security

section
variable {Op : Nat → Type} {B I : Type} (D : CircuitDescription Op)
    (eval : ∀ {n}, Op n → Bits n → Bool)

/-- Given the same block inputs, computing a gate or copying its correct
    value yields the same assignment. This also verifies the copied gates. -/
private theorem agree_inside (inside : D.Gate → Prop) (a w : D.Trace)
    (inputs : ∀ g, D.enters inside g → a g = w g)
    (step : ∀ g, inside g → D.correctAt eval a g ∨ a g = w g)
    (valid : ∀ g, inside g → D.correctAt eval w g)
    (g : D.Gate) (hg : inside g) : a g = w g ∧ D.correctAt eval a g := by
  induction g using (measure (fun i : D.Gate => i.val)).wf.induction with
  | h g ih =>
    have eq := valid g hg
    have choice := step g hg
    unfold CircuitDescription.correctAt at eq choice ⊢
    cases gate : D.gate g with
    | input => exact ⟨inputs g (.inl ⟨hg,by simp [CircuitDescription.computed,gate]⟩),trivial⟩
    | apply op src =>
      rw [gate] at eq choice
      have rhs : w g = eval op (fun i => a ((src i).castLE (Nat.le_of_lt g.isLt))) := by
        rw [eq]
        apply congrArg (eval op)
        funext i
        let s := (src i).castLE (Nat.le_of_lt g.isLt)
        by_cases hs : inside s
        · exact (ih s (src i).isLt hs).1.symm
        · exact (inputs s (.inr ⟨hs,g,hg,by
            simp only [CircuitDescription.sources,gate,List.mem_ofFn]
            exact ⟨i,rfl⟩⟩)).symm
      have e : a g = w g := choice.elim (fun h => Eq.trans h rhs.symm) id
      exact ⟨e,e.trans rhs⟩

/-- Fix keys before the corresponding challenge. The same interpretation
    works for every block and every other protocol reading these values.
    Only the inputs and outputs of the selected block need openings. -/
theorem committed_io {Key : Type} {opens : Key → Bool → Prop}
    (binding : Commitment.Binding opens) :
    ∃ read : Key → Option Bool, (∀ k x, read k = some x ↔ opens k x) ∧
      ∀ (key : D.Gate → Key) (inside : D.Gate → Prop),
        LocallyCorrect D eval (read ∘ key) inside ↔
          ∃ t, (∀ g, D.boundary inside g → opens (key g) (t g)) ∧
               ∀ g, inside g → D.correctAt eval t g := by
  obtain ⟨read,h⟩ := binding.assignment
  refine ⟨read,h,fun key inside => ?_⟩
  simp only [LocallyCorrect,Function.comp_apply,h]

variable (io : D.PartialTrace)

open Classical in
/-- Local correctness is exactly evaluation on the given inputs and
    agreement on the outputs. The default is never used for a missing
    input of a correct block, since the right side also checks presence. -/
theorem block_iff (inside : D.Gate → Prop) :
    let part : CircuitDescription Op :=
      { D with gate := fun g => if inside g then D.gate g else .input, parts := .empty }
    LocallyCorrect D eval io inside ↔
      ∀ g, D.boundary inside g → io g = some (part.evaluate eval (fun i => (io i).getD false) g) := by
  intro part
  let x := fun g => (io g).getD false
  let a : D.Trace := part.evaluate eval x
  have evals (g) (h : inside g) : D.correctAt eval a g := by
    have eq := part.evaluate_correct eval x g
    unfold CircuitDescription.correctAt at eq ⊢
    rw [show part.gate g = D.gate g from ite_eq_left h] at eq
    cases gate : D.gate g <;> rw [gate] at eq <;> exact eq
  constructor
  · rintro ⟨w,edge,valid⟩
    have inputs (g) (h : D.enters inside g) : a g = w g := by
      apply (part.evaluate_input eval x g ?_).trans
      · simp [x,edge g (.inl h)]
      · rcases h with ⟨hg,raw⟩ | ⟨outside,_⟩
        · cases gate : D.gate g <;> simp [CircuitDescription.computed,part,hg,gate] at raw ⊢
        · simp [CircuitDescription.computed,part,outside]
    have same := agree_inside D eval inside a w inputs (fun g h => .inl (evals g h)) valid
    intro g h
    change io g = some (a g)
    rw [edge g h,h.elim (inputs g) (fun out => (same g out.1).1)]
  · exact fun edge => ⟨a,edge,evals⟩

variable (block : B → D.Gate → Prop)
  (disjoint : ∀ i j g, block i g → block j g → i = j)

include disjoint in
/-- In a partition, an input of another block is an output of its producer. -/
private theorem shared (i j : B) (g : D.Gate) (inside : block j g)
    (edge : D.boundary (block i) g) : D.boundary (block j) g := by
  by_cases eq : i = j
  · exact eq ▸ edge
  have outside : ¬block i g := fun h => eq (disjoint i j g h inside)
  rcases edge with (⟨h,_⟩ | ⟨_,k,hk,src⟩) | ⟨h,_⟩
  · contradiction
  · exact .inr ⟨inside,.inr ⟨k,fun h => eq (disjoint i j k hk h),src⟩⟩
  · contradiction

include disjoint in
/-- One assignment works for all locally correct blocks in a partition.
    An unrelated commitment to an internal gate cannot change the result. -/
theorem common_completion :
    ∃ t, ∀ b, LocallyCorrect D eval io (block b) →
      (∀ g, D.boundary (block b) g → io g = some (t g)) ∧
      ∀ g, block b g → D.correctAt eval t g := by
  classical
  let cut := fun g => ∃ b, D.boundary (block b) g
  let part : CircuitDescription Op :=
    { D with gate := fun g => if cut g then .input else D.gate g, parts := .empty }
  let x := fun g => (io g).getD false
  let t : D.Trace := part.evaluate eval x
  refine ⟨t,?_⟩
  rintro b ⟨w,edge,valid⟩
  have same (g) (h : D.boundary (block b) g) : t g = w g := by
    have hc : cut g := ⟨b,h⟩
    exact (part.evaluate_input eval x g (by simp [CircuitDescription.computed,part,hc])).trans
      (by simp [x,edge g h])
  refine ⟨fun g h => by rw [same g h]; exact edge g h,?_⟩
  have step (g) (inside : block b g) : D.correctAt eval t g ∨ t g = w g := by
    by_cases h : cut g
    · obtain ⟨j,hj⟩ := h
      exact .inr (same g (shared D block disjoint j b g inside hj))
    · have eq := part.evaluate_correct eval x g
      unfold CircuitDescription.correctAt at eq ⊢
      rw [show part.gate g = D.gate g by simp [part,h]] at eq
      left
      cases gate : D.gate g <;> rw [gate] at eq <;> exact eq
  exact fun g h => (agree_inside D eval _ t w (fun i hi => same i (.inl hi)) step valid g h).2

include disjoint in
theorem sampled_iff (ids : I → B) :
    Sampled ids (fun b t => ∀ g, D.boundary (block b) g → io g = some (t g))
      (fun b t => ∀ g, block b g → D.correctAt eval t g) ↔
    ∀ i, ¬incorrect D eval io block (ids i) := by
  constructor
  · rintro ⟨t,h⟩ i bad
    exact bad ⟨t,h i⟩
  · intro h
    obtain ⟨t,valid⟩ := common_completion D eval io block disjoint
    exact ⟨t,fun i => valid _ (Classical.byContradiction (h i))⟩

/-- Stage two must reuse the stage-one inputs and outputs. The other
    values can be chosen after the first challenge. -/
theorem refinement_iff (inside : D.Gate → Prop) (child : B → D.Gate → Prop)
    (cover : ∀ g, inside g ↔ ∃ j, child j g)
    (apart : ∀ i j g, child i g → child j g → i = j) :
    LocallyCorrect D eval io inside ↔
      ∃ next : D.PartialTrace, (∀ g, D.boundary inside g → next g = io g) ∧
        ∀ j, LocallyCorrect D eval next (child j) := by
  constructor
  · rintro ⟨w,edge,valid⟩
    exact ⟨fun g => some (w g), fun g h => (edge g h).symm,
      fun j => ⟨w,fun _ _ => rfl,fun g h => valid g ((cover g).mpr ⟨j,h⟩)⟩⟩
  · rintro ⟨next,reuse,good⟩
    obtain ⟨t,valid⟩ := common_completion D eval next child apart
    refine ⟨t,?_,?_⟩
    · intro g h
      rw [← reuse g h]
      rcases h with (⟨hg,raw⟩ | ⟨outside,k,hk,src⟩) | ⟨hg,out⟩
      · obtain ⟨j,hj⟩ := (cover g).mp hg
        exact (valid j (good j)).1 g (.inl (.inl ⟨hj,raw⟩))
      · obtain ⟨j,hj⟩ := (cover k).mp hk
        exact (valid j (good j)).1 g (.inl (.inr
          ⟨fun hj' => outside ((cover g).mpr ⟨j,hj'⟩),k,hj,src⟩))
      · obtain ⟨j,hj⟩ := (cover g).mp hg
        apply (valid j (good j)).1 g
        refine .inr ⟨hj,?_⟩
        rcases out with h | ⟨k,hk,src⟩
        · exact .inl h
        · exact .inr ⟨k,fun h => hk ((cover k).mpr ⟨j,h⟩),src⟩
    · intro g h
      obtain ⟨j,hj⟩ := (cover g).mp h
      exact (valid j (good j)).2 g hj

end

variable {H : Type}

/-- Count independent continuations at each history. Repetition encodes
    weights. The sample, later messages and verdict may all depend on h.
    Use the original list of runs, including refusals and aborts. -/
theorem sampling {R B I : Type} (histories : List H) (coins : List R)
    (M : H × R → B → Prop) (one : H × R → Prop)
    (sample : H × R → I → B) (k : Nat) : Sampling histories coins M one sample k := by
  intro early detected rate
  obtain ⟨bad,eq⟩ := early.factor
  refine hits.sequential histories coins (fun h => ∃ b, bad h b) _
    List.countP_le_length ?_ ?_
  · intro w ok
    exact (eq w) ▸ ok.2
  · intro h has
    refine Nat.le_trans (hits.mono coins ?_) (rate h (bad h) has)
    intro r ok
    have e := detected (h,r) ok.1
    rw [eq (h,r)] at e
    exact e

end Verity.Security

namespace Verity.Properties
open Rounds

theorem spot_order {I : Inputs} {X : Type} (p v : Party) (witness : I p X)
    (first second : I v Rounds.Message × Nat) (commit : X → Rounds.Message → Option Rounds.Message)
    (base : Nat → List Nat → List Nat → Rounds.Protocol I) :
    SPOT p v (spot p v witness first second commit base) base := ⟨rfl,rfl⟩

end Verity.Properties

namespace Verity.Security
variable {A R B : Type} {s : SPOT.SamplingDesign A R B}
    {harmful : (B → Bool) → Prop} {ε : ErrorRate}

/-- The inventory of incorrect children can depend on a, never on r.
    Charge failures of the local argument separately, on the same pairs. -/
theorem Coverage.bound (coverage : Coverage s harmful ε) (M : B → Bool)
    (bad : A → (b : B) → Fin (s.children b) → Prop)
    (forced : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k)
    (one exception : A × R → Prop)
    (checked : ∀ w, one w → ¬exception w → ∀ b ∈ s.stageOne w.1,
      ∀ k ∈ s.stageTwo w.1 w.2 b, ¬bad w.1 b k) :
    ¬harmful M ∨ hits s.pairs one ≤ ε.allowance s.pairs.length + hits s.pairs exception := by
  by_cases h : harmful M
  · refine Or.inr (Nat.le_trans (hits.split s.pairs ?_)
      (Nat.add_le_add (coverage.2.2 M h bad forced) (Nat.le_refl _)))
    intro w yes
    by_cases err : exception w
    · exact .inr err
    · exact .inl (checked w yes err)
  · exact Or.inl h

/-- For a fixed declaration, bind the intermediate reply separately
    under each first challenge. The argument may reveal its witness
    only after the second challenge. -/
theorem Coverage.openings {Y : Type} (coverage : Coverage s harmful ε)
    (M : B → Bool) (lost : harmful M) {opens : A → Y → Prop}
    (binding : Commitment.Binding opens)
    (correct : A → Y → (b : B) → Fin (s.children b) → Prop)
    (forced : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∀ y, ∃ k, ¬correct a y b k) :
    hits s.pairs (fun w => ∃ y, opens w.1 y ∧ Selected s correct w y) ≤
      ε.allowance s.pairs.length := by
  apply binding.count s.pairs Prod.fst (Selected s correct)
  intro read
  refine Nat.le_trans (hits.mono _ ?_) (coverage.2.2 M lost
    (fun a b k => ¬correct a (read a) b k) (fun a ha b hb h => forced a ha b hb h (read a)))
  exact fun _ checks b hb k hk ne => ne (checks b hb k hk)

/-- Fix the public challenge distribution and the error limit. The
    circuit, block indices, sampling design and intermediate reply type
    may all vary with the private declaration x. Both openings are for
    this prefix. No independence between the exceptional events is used. -/
theorem private_sampling {X D : Type} {Block Reply : X → Type}
    (pairs : List (A × R)) (error : ErrorRate)
    (design : ∀ x, SPOT.SamplingDesign A R (Block x))
    (eligible : X → Prop) (harm : ∀ x, (Block x → Bool) → Prop) (M : ∀ x, Block x → Bool)
    (correct : ∀ x, A → Reply x → (b : Block x) → Fin ((design x).children b) → Prop)
    {opens : D → X → Prop} (d : D) (first : Commitment.Binding opens)
    {refines : ∀ x, A → Reply x → Prop} (second : ∀ x, Commitment.Binding (refines x))
    (certified : ∀ x, eligible x →
      pairs.Perm (design x).pairs ∧ Coverage (design x) (harm x) error)
    (forced : ∀ x, eligible x → ∀ a ∈ (design x).first, ∀ b ∈ (design x).stageOne a,
      M x b = true → ∀ y, ∃ k, ¬correct x a y b k)
    (one exception : A × R → Prop)
    (verified : ∀ w ∈ pairs, one w → ¬exception w →
      ∃ x, opens d x ∧ eligible x ∧ ∃ y, refines x w.1 y ∧ Selected (design x) (correct x) w y) :
    hits pairs (fun w => one w ∧ ¬∃ x, opens d x ∧ eligible x ∧ ¬harm x (M x)) ≤
      error.allowance pairs.length + hits pairs exception := by
  apply first.declaration d pairs one exception
    (fun x w => eligible x ∧ ∃ y, refines x w.1 y ∧ Selected (design x) (correct x) w y)
    (fun x _ => eligible x ∧ ¬harm x (M x)) verified
  intro x
  by_cases ok : eligible x
  · by_cases lost : harm x (M x)
    · obtain ⟨same,coverage⟩ := certified x ok
      have bound := coverage.openings (M x) lost (second x) (correct x) (forced x ok)
      simp only [hits,same.countP_eq,same.length_eq]
      exact Nat.le_trans (hits.mono _ (fun _ h => h.1.2)) bound
    · simp [hits,ok,lost]
  · simp [hits,ok]

/-- Local correctness and the two commitment stages are independent of
    the accounting rule. The partitions may have different sizes. -/
theorem Coverage.two_stage {Op : Nat → Type} (coverage : Coverage s harmful ε)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
    (io : D.PartialTrace) (parent : B → D.Gate → Prop)
    (child : (b : B) → Fin (s.children b) → D.Gate → Prop)
    (cover : ∀ b g, parent b g ↔ ∃ k, child b k g)
    (apart : ∀ b k l g, child b k g → child b l g → k = l)
    (next : A → B → D.PartialTrace)
    (reuse : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, ∀ g, D.boundary (parent b) g → next a b g = io g)
    (M : B → Bool) (marked : ∀ b, M b = true ↔ incorrect D eval io parent b)
    (one exception : A × R → Prop)
    (checked : ∀ w, one w → ¬exception w → ∀ b ∈ s.stageOne w.1,
      ∀ k ∈ s.stageTwo w.1 w.2 b, LocallyCorrect D eval (next w.1 b) (child b k)) :
    ¬harmful M ∨ hits s.pairs one ≤ ε.allowance s.pairs.length + hits s.pairs exception := by
  apply coverage.bound M (fun a b k => incorrect D eval (next a b) (child b) k) _ one exception
  · exact fun w yes clean b hb k hk bad => bad (checked w yes clean b hb k hk)
  intro a ha b hb lost
  apply Classical.byContradiction
  intro none
  exact (marked b).mp lost ((refinement_iff D eval io (parent b) (child b) (cover b) (apart b)).mpr
    ⟨next a b, reuse a ha b hb, fun k => Classical.byContradiction fun h => none ⟨k,h⟩⟩)

end Verity.Security
