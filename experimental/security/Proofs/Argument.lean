module

public import security.Definitions.Argument

/-! Facts about the properties of an argument that hold for every
    construction. They read no protocol and no execution model.

    Completeness pulls back along a witness map. Knowledge soundness pushes
    forward along one: a construction proves it once, for the relation its
    extractor reaches, and reads every other relation through
    `KnowledgeSound.map`, within the same bound and with the same reruns.
    It also moves to any other execution whose transcripts read back as
    the first one's (`KnowledgeSound.execution`). -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security

namespace Extractor
variable {C T W W' : Type}

/-- The extractor with its answer read through `g`. -/
def mapOutput (g : Option W → Option W') : Extractor C T W → Extractor C T W'
  | output w => output (g w)
  | rerun c next => rerun c fun t => (next t).mapOutput g

theorem extract_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).extract oracle = g (E.extract oracle)
  | output _ => rfl
  | rerun c next => extract_mapOutput oracle g (next (oracle c))

theorem reruns_mapOutput (oracle : C → T) (g : Option W → Option W') :
    ∀ E : Extractor C T W, (E.mapOutput g).reruns oracle = E.reruns oracle
  | output _ => rfl
  | rerun c next => congrArg (· + 1) (reruns_mapOutput oracle g (next (oracle c)))

/-- The extractor that reads each transcript through `f`. -/
def comap {T' : Type} (f : T' → T) : Extractor C T W → Extractor C T' W
  | output w => output w
  | rerun c next => rerun c fun t => (next (f t)).comap f

theorem extract_comap {T' : Type} (oracle : C → T') (f : T' → T) :
    ∀ E : Extractor C T W, (E.comap f).extract oracle = E.extract fun c => f (oracle c)
  | output _ => rfl
  | rerun c next => extract_comap oracle f (next (f (oracle c)))

theorem reruns_comap {T' : Type} (oracle : C → T') (f : T' → T) :
    ∀ E : Extractor C T W, (E.comap f).reruns oracle = E.reruns fun c => f (oracle c)
  | output _ => rfl
  | rerun c next => congrArg (· + 1) (reruns_comap oracle f (next (f (oracle c))))

end Extractor

universe u
variable {Statement Witness Witness' Verifier Coins Seed Transcript : Type} {Prover : Type u}

/-- A fixed-statement proof suffices when it names the same extractor at
each statement. The resource requirement applies once to the whole family.
This matters when a proof specializes the type of statements to Unit. -/
theorem KnowledgeSound.uniform_iff (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (within : Prover → Statement → (Coins × Seed → Prop) → Prop) :
    KnowledgeSound relation verifier run accepts efficient within ↔
      ∃ E, efficient E ∧ ∀ x, KnowledgeSound (Statement := Unit)
        (fun _ => relation x) verifier (fun P V _ => run P V x) (fun _ => accepts x)
        (fun localE => localE = fun _ => E x) (fun P _ => within P x) := by
  constructor
  · rintro ⟨E, cost, bound⟩
    exact ⟨E, cost, fun x => ⟨_, rfl, fun P _ => bound P x⟩⟩
  · rintro ⟨E, cost, each⟩
    refine ⟨E, cost, fun P x => ?_⟩
    obtain ⟨_, rfl, bound⟩ := each x
    exact bound P ()

/-- If the resource requirement permits every statement-dependent answer
that ignores the prover, the guarantee reduces to soundness on false statements.
The only condition on the error budget is that it allows the empty event. -/
theorem KnowledgeSound.ignoring_iff (relation : Statement → Witness → Prop)
    (verifier : Coins → Verifier) (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (allowed : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (within : Prover → Statement → (Coins × Seed → Prop) → Prop)
    (empty : ∀ P x, within P x (fun _ => False))
    (permit : ∀ f : Statement → Option Witness, ∃ E, allowed E ∧
      ∀ x seed oracle, (E x seed).extract oracle = f x) :
    KnowledgeSound relation verifier run accepts allowed within ↔
      ∀ P x, (¬ ∃ w, relation x w) →
        within P x (fun r => accepts x (run P (verifier r.1) x)) := by
  classical
  constructor
  · rintro ⟨E, _, bound⟩ P x noWitness
    have none (o : Option Witness) : ¬ ∃ w, o = some w ∧ relation x w := by
      rintro ⟨w, _, h⟩
      exact noWitness ⟨w, h⟩
    simpa only [Sound, none, not_false_eq_true, and_true] using bound P x
  · intro bound
    let pick (x : Statement) := if h : ∃ w, relation x w then some h.choose else none
    obtain ⟨E, good, out⟩ := permit pick
    refine ⟨E, good, ?_⟩
    intro P x
    by_cases h : ∃ w, relation x w
    · have ok : ∃ w, pick x = some w ∧ relation x w :=
        ⟨h.choose, by simp [pick, h], h.choose_spec⟩
      simpa only [Sound, out, ok, not_true_eq_false, and_false] using empty P x
    · simpa [Sound, out, pick, h] using bound P x h

/-- The bound must survive shrinking the event (`hmono`), and the
    efficiency notion must accept the mapped extractor (`heff`). -/
theorem KnowledgeSound.map {relation : Statement → Witness → Prop}
    {relation' : Statement → Witness' → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {efficient' : (Statement → Seed → Extractor Coins Transcript Witness') → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (g : Statement → Witness → Option Witness')
    (hg : ∀ x w, relation x w → ∃ w', g x w = some w' ∧ relation' x w')
    (heff : ∀ E, efficient E → efficient' fun x s => (E x s).mapOutput (·.bind (g x)))
    (hmono : ∀ P x (ev ev' : Coins × Seed → Prop), (∀ r, ev' r → ev r) →
      within P x ev → within P x ev')
    (h : KnowledgeSound relation verifier run accepts efficient within) :
    KnowledgeSound relation' verifier run accepts efficient' within := by
  obtain ⟨E, hE, hs⟩ := h
  refine ⟨_, heff E hE, fun P x => hmono P x _ _ (fun r hr => ⟨hr.1, ?_⟩) (hs P x)⟩
  intro ⟨w, hw, hR⟩
  obtain ⟨w', hw', hR'⟩ := hg x w hR
  have hw : Extractor.extract (fun c => run P (verifier c) x) (E x r.2) = some w := hw
  refine hr.2 ⟨w', ?_, hR'⟩
  show Extractor.extract _ ((E x r.2).mapOutput _) = some w'
  rw [Extractor.extract_mapOutput, hw]
  exact hw'

/-- Knowledge soundness at another execution of the same argument: one
    whose transcript, read through `f`, is the first execution's against
    the prover `φ P`, and which accepts when that one does. The extractor
    reads its reruns through `f`. -/
theorem KnowledgeSound.execution.{v} {Prover' : Type v} {Transcript' : Type}
    {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript} {accepts : Statement → Transcript → Prop}
    {efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (φ : Prover' → Prover) (f : Transcript' → Transcript)
    {run' : Prover' → Verifier → Statement → Transcript'} {accepts' : Statement → Transcript' → Prop}
    {efficient' : (Statement → Seed → Extractor Coins Transcript' Witness) → Prop}
    (hrun : ∀ P V x, f (run' P V x) = run (φ P) V x)
    (hacc : ∀ P V x, accepts' x (run' P V x) ↔ accepts x (run (φ P) V x))
    (heff : ∀ E, efficient E → efficient' fun x s => (E x s).comap f)
    (h : KnowledgeSound relation verifier run accepts efficient within) :
    KnowledgeSound relation verifier run' accepts' efficient' fun P => within (φ P) := by
  obtain ⟨E, hE, hs⟩ := h
  refine ⟨_, heff E hE, fun P x => ?_⟩
  unfold Sound
  simp only [hacc, hrun, Extractor.extract_comap]
  exact hs (φ P) x

/-- Completeness at another execution whose acceptance reads back as the
    first one's on the honest prover's run. -/
theorem Complete.execution {Prover' : Type u} {Transcript' Tape : Type}
    {relation : Statement → Witness → Prop} {honest : Statement → Witness → Tape → Prover}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {within : Statement → Witness → (Tape × Coins → Prop) → Prop}
    {honest' : Statement → Witness → Tape → Prover'} {run' : Prover' → Verifier → Statement → Transcript'}
    {accepts' : Statement → Transcript' → Prop}
    (same : ∀ x w ρ V, accepts' x (run' (honest' x w ρ) V x) ↔ accepts x (run (honest x w ρ) V x))
    (h : Complete relation honest verifier run accepts within) :
    Complete relation honest' verifier run' accepts' within := by
  intro x w rel
  have event : (fun r : Tape × Coins => ¬accepts' x (run' (honest' x w r.1) (verifier r.2) x)) =
      fun r => ¬accepts x (run (honest x w r.1) (verifier r.2) x) := by
    funext r
    rw [same]
  exact event ▸ h x w rel

/-- Transfer a simulator along a public observation of its output.
The observation can depend on the auditor and the public input. Both
the cost and the comparison are charged after applying it. -/
theorem Simulated.execution {Auditor Public Secret V W : Type} {Dist : Type → Type}
    {real : Auditor → Public → Secret → Dist V} {target : Auditor → Public → Secret → Dist W}
    {supported : Public → Secret → Prop}
    {efficient : (Public → Dist V) → Prop} {close : Dist V → Dist V → Prop}
    {cost : (Public → Dist W) → Prop} {compareView : Dist W → Dist W → Prop}
    (h : Simulated real supported efficient close)
    (read : Auditor → Public → Dist V → Dist W)
    (same : ∀ a x w, supported x w → target a x w = read a x (real a x w))
    (stable : ∀ a x p q, close p q → compareView (read a x p) (read a x q))
    (cheap : ∀ a sim, efficient sim → cost fun x => read a x (sim x)) :
    Simulated target supported cost compareView := by
  intro a
  obtain ⟨sim,eff,cl⟩ := h a
  refine ⟨_,cheap a sim eff,fun x w ok => ?_⟩
  rw [same a x w ok]
  exact stable a x _ _ (cl x w ok)

/-- Special honest-verifier zero knowledge at another execution of the
    same argument: one whose transcript on the honest prover is the first
    execution's read through `g`. The simulator's output is read through
    `g` too, and closeness must survive that. -/
theorem SHVZK.execution.{v} {Dist : Type → Type} [Functor Dist] [LawfulFunctor Dist] {Prover' : Type v}
    {Transcript' Tape : Type} {relation : Statement → Witness → Prop} {honest : Statement → Witness → Tape → Prover}
    {verifier : Coins → Verifier} {run : Prover → Verifier → Statement → Transcript} {tape : Dist Tape}
    {efficient : (Statement × Coins → Dist Transcript) → Prop} {close : Dist Transcript → Dist Transcript → Prop}
    {honest' : Statement → Witness → Tape → Prover'} {run' : Prover' → Verifier → Statement → Transcript'}
    {efficient' : (Statement × Coins → Dist Transcript') → Prop}
    {close' : Dist Transcript' → Dist Transcript' → Prop} (g : Transcript → Transcript')
    (same : ∀ x w ρ V, run' (honest' x w ρ) V x = g (run (honest x w ρ) V x))
    (hclose : ∀ a b, close a b → close' (g <$> a) (g <$> b))
    (heff : ∀ sim, efficient sim → efficient' fun u => g <$> sim u)
    (h : SHVZK relation honest verifier run tape efficient close) :
    SHVZK relation honest' verifier run' tape efficient' close' := by
  unfold SHVZK at h ⊢
  refine h.execution (fun _ _ p => g <$> p) ?_ (fun _ _ => hclose) (fun _ => heff)
  intro _ u w _
  rw [← comp_map]
  exact congrArg (· <$> tape) (funext fun ρ => same u.1 w ρ (verifier u.2))

end Verity.Security
