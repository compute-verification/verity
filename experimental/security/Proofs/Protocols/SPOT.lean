import verity.circuits.Evaluation
import verity.runtime.Laws
import security.Definitions.Protocols.SPOT
import security.Proofs.Causality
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

variable (fixed : D.PartialTrace) (block : B → D.Gate → Prop)

open Classical in
/-- Evaluate just this block on its claimed inputs. With only boundary
    claims this reduces to checking the output bits and boundary coverage. -/
theorem block_iff (b : B) :
    let part : CircuitDescription Op :=
      { D with gate := fun g => if block b g then D.gate g else .input, parts := .empty }
    ¬incorrectBlocks D eval fixed block b ↔
      OpensBlock D fixed (block b) (part.evaluate eval (fun g => (fixed g).getD false)) := by
  intro part
  let x := fun g => (fixed g).getD false
  let a : D.Trace := part.evaluate eval x
  have evals (g) (h : block b g) : D.correctAt eval a g := by
    have eq := part.evaluate_correct eval x g
    unfold CircuitDescription.correctAt at eq ⊢
    rw [show part.gate g = D.gate g from ite_eq_left h] at eq
    cases h : D.gate g <;> rw [h] at eq <;> exact eq
  constructor
  · intro ok
    obtain ⟨w,⟨agrees,boundary⟩,valid⟩ := Classical.byContradiction ok
    have inputs (g) (h : D.enters (block b) g) : a g = w g := by
      apply (part.evaluate_input eval x g ?_).trans
      · simp [x,boundary g (.inl h)]
      · rcases h with ⟨inside,raw⟩ | ⟨outside,_⟩
        · cases gate : D.gate g <;> simp [CircuitDescription.computed,part,inside,gate] at raw ⊢
        · simp [CircuitDescription.computed,part,outside]
    have same := agree_inside D eval _ a w inputs (fun g h => .inl (evals g h)) valid
    have fixedA : D.agrees fixed a := by
      intro g v e
      by_cases h : block b g
      · exact (same g h).1.trans (agrees g v e)
      · exact (part.evaluate_input eval x g (by simp [CircuitDescription.computed,part,h])).trans
          (by simp [x,e])
    exact ⟨fixedA,fun g h => (boundary g h).trans (congrArg some (fixedA g _ (boundary g h))).symm⟩
  · exact fun opened bad => bad ⟨a,opened,evals⟩

/-- One completion works simultaneously for every correct block, even
    when blocks overlap. It is independent of the choice of sample. -/
theorem common_completion :
    ∃ τ, D.agrees fixed τ ∧ ∀ b, ¬incorrectBlocks D eval fixed block b →
      OpensBlock D fixed (block b) τ ∧ ∀ g, block b g → D.correctAt eval τ g := by
  -- Treat fixed gates as inputs for evaluation only.
  let part : CircuitDescription Op :=
    { D with gate := fun g => if (fixed g).isSome then .input else D.gate g, parts := .empty }
  let x := fun g => (fixed g).getD false
  let τ : D.Trace := part.evaluate eval x
  have agrees : D.agrees fixed τ := by
    intro g v e
    exact (part.evaluate_input eval x g (by simp [CircuitDescription.computed,part,e])).trans
      (by simp [x,e])
  refine ⟨τ,agrees,?_⟩
  intro b ok
  obtain ⟨w,⟨agreesW,boundary⟩,valid⟩ := Classical.byContradiction ok
  have edge (g) (h : D.boundary (block b) g) : τ g = w g := agrees g _ (boundary g h)
  have step (g) (_ : block b g) : D.correctAt eval τ g ∨ τ g = w g := by
    cases h : fixed g with
    | some v => exact .inr ((agrees g v h).trans (agreesW g v h).symm)
    | none =>
      have v := part.evaluate_correct eval x g
      unfold CircuitDescription.correctAt at v ⊢
      rw [show part.gate g = D.gate g by simp [part,h]] at v
      left
      cases gate : D.gate g <;> rw [gate] at v <;> exact v
  have same := agree_inside D eval _ τ w (fun g h => edge g (.inl h)) step valid
  exact ⟨⟨agrees,fun g h => by rw [edge g h]; exact boundary g h⟩,fun g h => (same g h).2⟩

/-- The child statement is equivalent to the sample containing no
    incorrect block. Repetitions and the empty sample need no exceptions. -/
theorem sampled_iff (ids : I → B) :
    Sampled ids (fun b => OpensBlock D fixed (block b))
      (fun b τ => ∀ g, block b g → D.correctAt eval τ g) ↔
    ∀ i, ¬incorrectBlocks D eval fixed block (ids i) := by
  constructor
  · rintro ⟨τ,h⟩ i bad
    exact bad ⟨τ,h i⟩
  · intro h
    obtain ⟨τ,_,valid⟩ := common_completion D eval fixed block
    exact ⟨τ,fun i => valid _ (h i)⟩

/-- A correct stage-one block admits a single extension to all the
    stage-two boundaries. An incorrect block with its boundary present
    has an incorrect child under every extension, even an adaptive one. -/
theorem refinement_iff {J : Type} (b : B) (child : J → D.Gate → Prop)
    (cover : ∀ g, block b g ↔ ∃ j, child j g)
    (present : ∀ g, D.boundary (block b) g → (fixed g).isSome) :
    ¬incorrectBlocks D eval fixed block b ↔
      ∃ next : D.PartialTrace, (∀ g v, fixed g = some v → next g = some v) ∧
        ∀ j, ¬incorrectBlocks D eval next child j := by
  classical
  constructor
  · intro ok
    obtain ⟨w,⟨agrees,_⟩,valid⟩ := Classical.byContradiction ok
    let next := fun g => if ∃ j, D.boundary (child j) g then some (w g) else fixed g
    refine ⟨next,fun g v e => by simp [next,agrees g v e,e],?_⟩
    intro j bad
    apply bad
    refine ⟨w,⟨?_,fun g h => ite_eq_left ⟨j,h⟩⟩,fun g h => valid g ((cover g).mpr ⟨j,h⟩)⟩
    intro g v e
    unfold next at e
    split at e
    · exact Option.some.inj e
    · exact agrees g v e
  · rintro ⟨next,extend,good⟩ bad
    obtain ⟨τ,agrees,valid⟩ := common_completion D eval next child
    have old : D.agrees fixed τ := fun g v e => agrees g v (extend g v e)
    apply bad
    refine ⟨τ,⟨old,?_⟩,?_⟩
    · intro g h
      obtain ⟨v,e⟩ := Option.isSome_iff_exists.mp (present g h)
      rw [old g v e,e]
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
  induction histories with
  | nil => simp [hits]
  | cons h hs ih =>
    have step : hits coins (fun r => one (h,r) ∧ ∃ b, M (h,r) b) ≤ k := by
      by_cases has : ∃ b, bad h b
      · refine Nat.le_trans (hits.mono coins ?_) (rate h (bad h) has)
        intro r ok
        have e := detected (h,r) ok.1
        rw [eq (h,r)] at e
        exact e
      · have none (r : R) : ¬ ∃ b, M (h,r) b := by rw [eq]; exact has
        simp [hits,none]
    rw [List.flatMap_cons, List.length_cons, Nat.succ_mul, Nat.add_comm _ k]
    unfold hits at *
    rw [List.countP_append, List.countP_map]
    exact Nat.add_le_add step ih

end Verity.Security

namespace Verity.Properties
open Exchange

theorem spot_order {I : Exchange.Inputs} {S : Type} {a n b : Nat}
    (commit : Expr (Bits a → I prover → Message n))
    (derive : Expr (Bits a → Bits n → Bits b → Option S))
    (prior : Exchange.Builder I verifier) : SPOT commit derive prior := by
  change _ ∧ _ ∧ ((derive.needs ++ [_]) ++ [_]) ++ [_] = _ ∧ _
  refine ⟨rfl, by simp, by simp [List.append_assoc], ?_⟩
  intro h
  change (((derive <*> _) <*> _) <*> _).run h = _
  simp only [Expr.run_apply, Option.bind_assoc]
  let read (w i : Nat) : Option (Bits w) := lookup h ⟨i,w⟩
  change (do
    let f ← derive.run h
    let stageOneChallenge ← lookup h ⟨prior.messages.size,a⟩
    let commitment ← read n (prior.messages.push _).size
    let stageTwoChallenge ← read b ((prior.messages.push _).push _).size
    return f stageOneChallenge commitment stageTwoChallenge) = _
  simp only [Array.size_push]
  rfl

end Verity.Properties
