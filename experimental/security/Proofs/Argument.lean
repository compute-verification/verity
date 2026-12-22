import security.Definitions.Argument

/-! Facts about the properties of an argument that hold for every
    construction. They read no protocol and no execution model.

    Completeness pulls back along a witness map. Knowledge soundness pushes
    forward along one: a construction proves it once, for the relation its
    extractor reaches, and reads every other relation through
    `KnowledgeSound.map`, within the same bound and with the same reruns. -/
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

variable {Statement Witness Witness' Verifier Coins Tape Transcript : Type} {Prover : Type u} in
/-- Completeness pulls back along a witness map. If `compile` carries
    every witness of `relation'` to a witness of `relation`, the honest
    prover on the compiled witness is complete for `relation'`, with the
    bound read at the compiled witness. -/
theorem Complete.pullback {relation : Statement → Witness → Prop}
    {relation' : Statement → Witness' → Prop}
    {honest : Statement → Witness → Tape → Prover} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript}
    {accepts : Statement → Transcript → Prop}
    {within : Statement → Witness → (Tape × Coins → Prop) → Prop}
    (complete : Complete relation honest verifier run accepts within)
    (compile : Statement → Witness' → Witness)
    (keeps : ∀ x w, relation' x w → relation x (compile x w)) :
    Complete relation' (fun x w => honest x (compile x w)) verifier run accepts
      (fun x w => within x (compile x w)) :=
  fun x w related => complete x (compile x w) (keeps x w related)

variable {Statement Witness Verifier Coins Seed Transcript : Type} {Prover : Type u} in
/-- Knowledge soundness proved one statement at a time, over one type of
    provers and coins, is knowledge soundness for all the statements: the
    extractor of each statement, with what is asked of it, and each
    statement's own bound. A construction that fixes its statement before
    it builds its game enters a transformation that selects statements,
    such as SPOT, through this. -/
theorem KnowledgeSound.of_each {relation : Statement → Witness → Prop} {verifier : Coins → Verifier}
    {run : Prover → Verifier → Statement → Transcript} {accepts : Statement → Transcript → Prop}
    {efficient : Statement → (Seed → Extractor Coins Transcript Witness) → Prop}
    {within : Prover → Statement → (Coins × Seed → Prop) → Prop}
    (each : ∀ s, KnowledgeSound (Statement := Unit) (fun _ w => relation s w) verifier (fun P V _ => run P V s)
      (fun _ t => accepts s t) (fun E => efficient s (E ())) fun P _ event => within P s event) :
    KnowledgeSound relation verifier run accepts (fun E => ∀ s, efficient s (E s)) within :=
  ⟨fun s => (each s).choose (), fun s => (each s).choose_spec.1, fun P s => (each s).choose_spec.2 P ()⟩

end Verity.Security
