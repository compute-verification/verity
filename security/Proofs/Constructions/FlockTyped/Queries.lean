module
public import Proofs.Constructions.FlockTyped.Reruns

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity.Security

variable {C T W : Type}

theorem rerunAll_count (oracle : C → T) : ∀ (seed : List C) (answer : List T → Option W),
    (rerunAll seed answer).reruns oracle = seed.length
  | [], _ => rfl
  | c :: cs, answer => by
    rw [rerunAll,Extractor.reruns,rerunAll_count,List.length_cons]

/-- Issue exactly the listed challenges, in order, and then compute
the answer locally. Repetitions in the seed remain repetitions. -/
def QueriesSeed (E : Unit → List C → Extractor C T W) : Prop :=
  ∀ x seed, ∃ answer, E x seed = rerunAll seed answer

variable {E : Unit → List C → Extractor C T W}

theorem QueriesSeed.count (h : QueriesSeed E) (x : Unit) (seed : List C) (oracle : C → T) :
    (E x seed).reruns oracle = seed.length := by
  obtain ⟨answer,eq⟩ := h x seed
  rw [eq,rerunAll_count]

theorem QueriesSeed.usesSeed (h : QueriesSeed E) : UsesSeed E := by
  intro x seed f g agree
  obtain ⟨answer,eq⟩ := h x seed
  rw [eq]
  exact rerunAll_congr _ _ _ _ agree

variable [BEq C] [LawfulBEq C] [Inhabited T]

omit [Inhabited T] in
private theorem replay_lookup (oracle : C → T) (c : C) (seed : List C) (member : c ∈ seed) :
    (seed.zip (seed.map oracle)).lookup c = some (oracle c) := by
  induction seed with
  | nil => cases member
  | cons a seed ih =>
    by_cases h : c = a
    · subst c; simp
    · simp [List.lookup_cons,beq_eq_false_iff_ne.mpr h,ih ((List.mem_cons.mp member).resolve_left h)]

/-- Cache the seed's answers before running the original extractor.
The default outside the seed is irrelevant by UsesSeed. -/
def collect (e : Unit → List C → Extractor C T W) (x : Unit) (seed : List C) :=
  rerunAll seed fun ts => (e x seed).extract fun c => ((seed.zip ts).lookup c).getD default

omit [LawfulBEq C] in
theorem collect_queries (e : Unit → List C → Extractor C T W) : QueriesSeed (collect e) :=
  fun _ _ => ⟨_,rfl⟩

theorem UsesSeed.extract_collect (h : UsesSeed E) (x : Unit) (seed : List C) (oracle : C → T) :
    (collect E x seed).extract oracle = (E x seed).extract oracle := by
  rw [collect,extract_rerunAll]
  exact h x seed _ _ fun c hc => by rw [replay_lookup oracle c seed hc];rfl

/-- For knowledge soundness with a query restriction alone, semantic
dependence on the seed and a fixed list of reruns are equivalent.
The offline computation can still be unbounded. -/
theorem queriesSeed_iff {P V : Type} (relation : Unit → W → Prop) (verifier : C → V)
    (run : P → V → Unit → T) (check : Unit → T → Prop)
    (within : P → Unit → (C × List C → Prop) → Prop) :
    KnowledgeSound relation verifier run check QueriesSeed within ↔
      KnowledgeSound relation verifier run check UsesSeed within := by
  constructor
  · rintro ⟨e,h,sound⟩
    exact ⟨e,h.usesSeed,sound⟩
  · rintro ⟨e,h,sound⟩
    refine ⟨collect e,collect_queries e,fun p x => ?_⟩
    simp only [Sound,h.extract_collect]
    exact sound p x

end Constructions.FlockTyped
