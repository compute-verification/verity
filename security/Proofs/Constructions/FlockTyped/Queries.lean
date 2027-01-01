module
public import security.Proofs.Argument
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
def QueriesSeed {X : Type} (E : X → List C → Extractor C T W) : Prop :=
  ∀ x seed, ∃ answer, E x seed = rerunAll seed answer

theorem QueriesSeed.count {X : Type} {E : X → List C → Extractor C T W}
    (h : QueriesSeed E) (x : X) (seed : List C) (oracle : C → T) :
    (E x seed).reruns oracle = seed.length := by
  obtain ⟨answer,eq⟩ := h x seed
  rw [eq,rerunAll_count]

private theorem map_rerunAll {U : Type} (f : Option W → Option U) :
    ∀ (seed : List C) (answer : List T → Option W),
      (rerunAll seed answer).mapOutput f = rerunAll seed (f ∘ answer)
  | [], _ => rfl
  | c :: cs, answer => by
    simp only [rerunAll,Extractor.mapOutput]
    exact congrArg (Extractor.rerun c) (funext fun t => map_rerunAll f cs (fun ts => answer (t :: ts)))

/-- Decoding an extracted circuit opening preserves the entire query
sequence, even if the decoder can refuse. -/
theorem QueriesSeed.mapOutput {X U : Type} {E : X → List C → Extractor C T W}
    (h : QueriesSeed E) (decode : X → Option W → Option U) :
    QueriesSeed fun x seed => (E x seed).mapOutput (decode x) := by
  intro x seed
  obtain ⟨answer,eq⟩ := h x seed
  exact ⟨_,(congrArg (Extractor.mapOutput (decode x)) eq).trans (map_rerunAll (decode x) seed answer)⟩

/-- The query restriction is pointwise in the public statement. Choosing
an answer function for each statement gives no uniform time bound. -/
theorem queriesSeed_family {X V : Type} {P : Type _} (relation : X → W → Prop)
    (verifier : C → V) (run : P → V → X → T) (check : X → T → Prop)
    (within : P → X → (C × List C → Prop) → Prop) :
    KnowledgeSound relation verifier run check QueriesSeed within ↔
      ∀ x, KnowledgeSound (Statement := Unit) (fun _ => relation x) verifier
        (fun p v _ => run p v x) (fun _ => check x) QueriesSeed (fun p _ => within p x) := by
  constructor
  · rintro ⟨e,queries,sound⟩ x
    exact ⟨fun _ => e x,fun _ => queries x,fun p _ => sound p x⟩
  · intro h
    exact ⟨fun x => (h x).choose (),fun x => (h x).choose_spec.1 (),
      fun p x => (h x).choose_spec.2 p ()⟩

variable {E : Unit → List C → Extractor C T W}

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
