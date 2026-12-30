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
  intro a
  obtain ⟨sim,eff,cl⟩ := h a
  refine ⟨fun u => g <$> sim u,heff sim eff,fun u w rel => ?_⟩
  have moved := hclose _ _ (cl u w rel)
  have read : (fun ρ => run' (honest' u.1 w ρ) (verifier u.2) u.1) <$> tape =
      g <$> ((fun ρ => run (honest u.1 w ρ) (verifier u.2) u.1) <$> tape) := by
    rw [← comp_map]
    exact congrArg (· <$> tape) (funext fun ρ => same u.1 w ρ (verifier u.2))
  change close' ((fun ρ => run' (honest' u.1 w ρ) (verifier u.2) u.1) <$> tape) _
  rw [read]
  exact moved

end Verity.Security
