module

public import security.Proofs.Protocols.SPOT.Extracted
public import security.Proofs.Protocols.Sampled

/-! Two-stage SPOT over any knowledge-sound base argument whose selected
    statements can be read as statements about the children of blocks.
    The experiment is joint: both samples, the base verifier's coins and
    the base extractor's seed. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Security.Sampled
universe u
variable {A R B : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}
  {X C₁ C₂ Statement Witness V Coins Seed T : Type} {P : Type u}

/-- How the base statement selected for each sample and needed block is
    read as a statement about one child, and a related base witness as a
    witness of it. A base argument for the circuit relation reads as
    itself, and one for a lowered circuit reads through its embedding. -/
structure Reading (s : SPOT.Table A R B) (D : CircuitDescription Op) (assign : D.Gate → Option s.Child)
    (commit : Commitment Blind width)
    (eval : ∀ {n}, Op n → Bits n → Bool) (relation : Statement → Witness → Prop)
    (select : A × R → s.Child → Statement) where
  ports : A × R → s.Child → Ports D.Gate width
  witness : ∀ w j, Witness → (⟨(s.partition assign).child j.1 j.2, ports w j⟩ : CircuitStatement D commit).Witness
  holds : ∀ w j a, relation (select w j) a → CircuitStatement.Holds _ eval (witness w j a)

namespace Reading
variable {s : SPOT.Table A R B} {D : CircuitDescription Op} {assign : D.Gate → Option s.Child}
  {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} {relation : Statement → Witness → Prop}
  {select : A × R → s.Child → Statement} (read : Reading s D assign commit eval relation select)
  (E : Statement → Seed → Extractor Coins T Witness) (oracle : A × R → s.Child → Coins → T)

open Classical in
/-- What the base extractor returns on each run. The run's coins decide
    acceptance only: the extractor reruns the base prover on coins of its
    own, so the witness depends on the samples and the seed. -/
noncomputable def extracted : Extracted s (Coins × Seed) D assign commit eval where
  ports := read.ports
  witness w r j := ((E (select w j) r.2).extract (oracle w j)).bind fun a =>
    if relation (select w j) a then some (read.witness w j a) else none
  holds w r j a h := by
    obtain ⟨a', -, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · next related => cases h; exact read.holds w j a' related
    · cases h

theorem extracted_none {w : A × R} {r : Coins × Seed} {j : s.Child}
    (h : (read.extracted E oracle).witness w r j = none) :
    ¬∃ a, (E (select w j) r.2).extract (oracle w j) = some a ∧ relation (select w j) a := by
  rintro ⟨a, found, related⟩
  simp [extracted, found, related] at h

/-- Reruns of the base prover that extracting one run's witnesses takes:
    one extraction for each selected child. Finding a collision extracts
    from two runs. -/
def reruns (_ : Reading s D assign commit eval relation select) (u : (A × R) × (Coins × Seed)) : Nat :=
  ((s.selected u.1).map fun j => (E (select u.1 j) u.2.2).reruns (oracle u.1 j)).sum

theorem reruns_le {K : Nat} (each : ∀ s σ (o : Coins → T), (E s σ).reruns o ≤ K)
    (u : (A × R) × (Coins × Seed)) : read.reruns E oracle u ≤ (s.selected u.1).length * K := by
  unfold reruns
  rw [← sum_const]
  exact sum_le _ fun j _ => each _ _ _

end Reading

/-- **Soundness of two-stage SPOT over a knowledge-sound base argument.**
    Fix a sampling design with Core's `Coverage`, the statement and any
    SPOT prover: its stage-one commitments, its stage-two commitments for
    each first challenge and its base prover for each pair of challenges
    and selected child.

    The base argument is knowledge sound under its own `within`, whatever
    experiment that is. What SPOT needs of it is `counted`: one list of
    trials (base coins and extractor seed) on which, for each base prover
    this SPOT prover runs and its selected statement, the base bound reads
    as a count, at most `ε w j` trials accepted without the extractor
    returning a related witness. A base bound stated as a probability over
    a finite space enters through `hits.of_rate`, once that space is
    enumerated as the trials. Only the finitely many base provers of this
    SPOT prover are asked for, so the trials may be chosen for them.

    The joint experiment is every pair of challenges with every trial,
    each once: uniform challenges, and base coins and seed drawn as the
    trials list them, independent of the challenges. Then
    `Extracted.Bounded` holds of what the extractor returns, with the sum
    of ε over the pairs and their selected children charged to the
    argument. The extracted stage-one trace is fixed by the prover and the
    extractor and reads no challenge. A run knows it when every witness
    extracted on that run reads each listed stage-one entry as it does:
    the β term counts the runs that do not. Extracting one run's witnesses
    reruns the base prover `Reading.reruns` times, and a collision takes
    two runs.

    The selected statements of a run share the base coins. The knowledge
    term is a union bound over the selected children, each counted on the
    same list of trials, so it holds whether their coins are shared or
    drawn apart and no independence is modelled.

    For a `PortLayout` whose `check` passes, `coverage`, `ported` and `tables`
    are `PortLayout.coverage`, `PortLayout.ported_ports` and
    `PortLayout.tables`. The base argument's side supplies `base`,
    `counted` and `read`. -/
theorem two_stage_sound {s : SPOT.Table A R B} {condition : (B → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage s.design s.first s.second condition δ) {D : CircuitDescription Op} {assign : D.Gate → Option s.Child}
    {eval : ∀ {n}, Op n → Bits n → Bool} {commit : Commitment Blind width}
    {relation : Statement → Witness → Prop} {baseVerifier : Coins → V} {baseRun : P → V → Statement → T}
    {ok : Statement → T → Prop} {efficient : (Statement → Seed → Extractor Coins T Witness) → Prop}
    {within : P → Statement → (Coins × Seed → Prop) → Prop}
    (base : KnowledgeSound relation baseVerifier baseRun ok efficient within)
    (d : Design X C₁ A C₂ R s.Child Statement) (x : X)
    (needs : ∀ a r, d.selected x a r = s.selected (a, r))
    (p : Prover C₁ A C₂ R s.Child P)
    {trials : List (Coins × Seed)} {ε : A × R → s.Child → Nat}
    (counted : ∀ w ∈ s.pairs, ∀ j ∈ s.selected w, ∀ event,
      within (p.base w.1 w.2 j) (d.statement x p.first w.1 (p.second w.1) w.2 j) event → hits trials event ≤ ε w j)
    (read : Reading s D assign commit eval relation fun w j => d.statement x p.first w.1 (p.second w.1) w.2 j)
    (ported : Ported s D assign read.ports) (tables : Tables s D assign read.ports) :
    ∃ E, efficient E ∧
      let y := read.extracted E fun w j c =>
        baseRun (p.base w.1 w.2 j) (baseVerifier c) (d.statement x p.first w.1 (p.second w.1) w.2 j)
      let accepted := fun u : (A × R) × (Coins × Seed) =>
        accepts d ok x (run d baseRun p (verifier baseVerifier (u.1.1, u.1.2, u.2.1)) x)
      y.Bounded condition δ trials tables.one tables.two accepted
        (s.pairs.map fun w => ((s.selected w).map fun j => ε w j).sum).sum := by
  obtain ⟨E, fast, sound⟩ := base
  refine ⟨E, fast, ?_⟩
  intro y accepted
  refine (two_stage_extracted y tables trials accepted coverage ported).mono ?_
  unfold Extracted.lost SPOT.Table.joint
  rw [hits.rows]
  refine sum_le _ fun w hw => Nat.le_trans (hits.mono trials fun r h => ?_)
    (hits.union trials (s.selected w) _ _ fun j hj => counted w hw j hj _ (sound (p.base w.1 w.2 j) _))
  obtain ⟨good, j, hj, none⟩ := h
  exact ⟨j, hj, (accepts_run d baseRun ok p _ x).mp good j (by rw [needs]; exact hj),
    fun ⟨a, found, related⟩ => read.extracted_none E _ none ⟨a, found, related⟩⟩

end Verity.Security.Sampled
