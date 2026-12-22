import security.Proofs.Protocols.SPOT.Extracted
import security.Proofs.Protocols.Sampled

/-! Two-stage SPOT over any knowledge-sound base argument whose selected
    statements can be read as statements about the children of blocks.
    The experiment is joint: both samples, the base verifier's coins and
    the base extractor's seed. -/
set_option autoImplicit false
namespace Verity.Security.Sampled
open Compute PoUW
variable {Block Pos : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}
  {X C₁ C₂ Statement Witness P V Coins Seed T : Type}

/-- How the base statement selected for each sample and needed block is
    read as a statement about one child, and a related base witness as a
    witness of it. A base argument for the circuit relation reads as
    itself, and one for a lowered circuit reads through its embedding. -/
structure Reading (b : Batch Pos Block) (D : CircuitDescription Op) (commit : Commitment Blind width)
    (eval : ∀ {n}, Op n → Bits n → Bool) (relation : Statement → Witness → Prop)
    (select : Pos × Fin b.children → Block → Statement) where
  child : Block → Fin b.children → D.Gate → Prop
  ports : Pos × Fin b.children → Block → Ports D.Gate width
  witness : ∀ w j, Witness → (⟨child j w.2, ports w j⟩ : CircuitStatement D commit).Witness
  holds : ∀ w j a, relation (select w j) a → CircuitStatement.Holds _ eval (witness w j a)

namespace Reading
variable {b : Batch Pos Block} {D : CircuitDescription Op} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op n → Bits n → Bool} {relation : Statement → Witness → Prop}
  {select : Pos × Fin b.children → Block → Statement} (read : Reading b D commit eval relation select)
  (E : Statement → Seed → Extractor Coins T Witness) (oracle : Pos × Fin b.children → Block → Coins → T)

open Classical in
/-- What the base extractor returns on each run. The run's coins decide
    acceptance only: the extractor reruns the base prover on coins of its
    own, so the witness depends on the samples and the seed. -/
noncomputable def extracted : Extracted b (Coins × Seed) D commit eval where
  child := read.child
  ports := read.ports
  witness w r j := ((E (select w j) r.2).extract (oracle w j)).bind fun a =>
    if relation (select w j) a then some (read.witness w j a) else none
  holds w r j a h := by
    obtain ⟨a', -, h⟩ := Option.bind_eq_some_iff.mp h
    split at h
    · next related => cases h; exact read.holds w j a' related
    · cases h

theorem extracted_none {w : Pos × Fin b.children} {r : Coins × Seed} {j : Block}
    (h : (read.extracted E oracle).witness w r j = none) :
    ¬∃ a, (E (select w j) r.2).extract (oracle w j) = some a ∧ relation (select w j) a := by
  rintro ⟨a, found, related⟩
  simp [extracted, found, related] at h

/-- Reruns of the base prover that extracting one run's witnesses takes:
    one extraction for each needed block. Finding a collision extracts
    from two runs. -/
def reruns (_ : Reading b D commit eval relation select) (u : (Pos × Fin b.children) × (Coins × Seed)) : Nat :=
  ((b.needs u.1.1).map fun j => (E (select u.1 j) u.2.2).reruns (oracle u.1 j)).sum

theorem reruns_le {K : Nat} (each : ∀ s σ (o : Coins → T), (E s σ).reruns o ≤ K)
    (u : (Pos × Fin b.children) × (Coins × Seed)) : read.reruns E oracle u ≤ (b.needs u.1.1).length * K := by
  unfold reruns
  rw [← sum_const]
  exact sum_le _ fun j _ => each _ _ _

end Reading

open Classical in
/-- **Soundness of two-stage SPOT over a knowledge-sound base argument.**
    Fix the statement and any SPOT prover: its stage-one commitments, its
    stage-two commitments for each first sample and its base prover for
    each pair of samples and needed block. Let the base argument be
    knowledge sound with a counting bound: for every base prover P and
    statement s, at most ε P s of the trials (base coins and extractor
    seed) are accepted without the extractor returning a related witness.

    Then, over all sample pairs and all trials, with the extracted traces
    of `Extracted.first` and `Extracted.second` as references:

    * the runs SPOT accepts with a needed block unexplained are at most
      the sum of ε over the sample pairs and their needed blocks, the runs
      unbound alone at an entry, and β;
    * either at least `minSurvivors` positions survive the blocks that are
      incorrect at the extracted stage-one trace, or the accepted runs are
      at most `maxUndetected` for each trial and the same three terms.

    β² is at most the number of entries times the ordered pairs of runs
    that together are unbound at an entry. The extracted stage-one trace
    is fixed by the prover and the extractor and reads no challenge. A run
    knows it when every witness extracted on that run reads each listed
    stage-one entry as it does: the β term counts the runs that do not.
    Extracting one run's witnesses reruns the base prover `Reading.reruns`
    times, and a collision takes two runs.

    The selected statements of a run share the base coins. The knowledge
    term is a union bound over the needed blocks, each counted on the same
    list of trials, so it holds whether their coins are shared or drawn
    apart and no independence is modelled. -/
theorem two_stage_sound {b : Batch Pos Block} {t : Target} {D : CircuitDescription Op}
    {eval : ∀ {n}, Op n → Bits n → Bool} {commit : Commitment Blind width}
    {relation : Statement → Witness → Prop} {baseVerifier : Coins → V} {baseRun : P → V → Statement → T}
    {ok : Statement → T → Prop} {efficient : (Statement → Seed → Extractor Coins T Witness) → Prop}
    {trials : List (Coins × Seed)} {ε : P → Statement → Nat}
    (base : KnowledgeSound relation baseVerifier baseRun ok efficient fun P s event => hits trials event ≤ ε P s)
    (d : Design X C₁ Pos C₂ (Fin b.children) Block Statement) (x : X)
    (needs : ∀ i k, d.selected x i k = b.needs i)
    (p : Prover C₁ Pos C₂ (Fin b.children) Block P)
    (read : Reading b D commit eval relation fun w j => d.statement x p.first w.1 (p.second w.1) w.2 j)
    {parent : Block → D.Gate → Prop} (ρ : Refinement b t D parent read.child read.ports)
    (tables : Tables b D parent read.ports) :
    ∃ E, efficient E ∧
      let y := read.extracted E fun w j c =>
        baseRun (p.base w.1 w.2 j) (baseVerifier c) (d.statement x p.first w.1 (p.second w.1) w.2 j)
      let accepted := fun u : (Pos × Fin b.children) × (Coins × Seed) =>
        accepts d ok x (run d baseRun p (verifier baseVerifier (u.1.1, u.1.2, u.2.1)) x)
      let knowledge := (b.samples.map fun w => ((b.needs w.1).map fun j =>
        ε (p.base w.1 w.2 j) (d.statement x p.first w.1 (p.second w.1) w.2 j)).sum).sum
      let alone := hits (b.joint trials) fun u => ∃ e ∈ tables.one ++ tables.two u.1.1, y.unbound [u] e
      ∃ β : Nat,
        β * β ≤ (tables.one.length + (b.positions.map fun i => (tables.two i).length).sum) *
          y.pairs trials tables.one tables.two ∧
        hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
            ¬Explained D eval commit parent read.child read.ports (y.first trials tables.one)
              (y.second trials tables.one tables.two) u.1 j) ≤ knowledge + alone + β ∧
        (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
            decide (incorrect D eval (fun g => some (y.first trials tables.one g)) parent j)).length ∨
          hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected + knowledge + alone + β) := by
  obtain ⟨E, fast, sound⟩ := base
  refine ⟨E, fast, ?_⟩
  intro y accepted knowledge alone
  obtain ⟨β, small, explained, survive⟩ := two_stage_extracted y tables trials accepted ρ
  have lost : hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, y.witness u.1 u.2 j = none) ≤
      knowledge := by
    unfold Batch.joint
    rw [hits.rows]
    refine sum_le _ fun w _ => Nat.le_trans (hits.mono trials fun r h => ?_)
      (hits.union trials (b.needs w.1) _ _ fun j _ => sound (p.base w.1 w.2 j) _)
    obtain ⟨good, j, hj, none⟩ := h
    exact ⟨j, hj, (accepts_run d baseRun ok p _ x).mp good j (by rw [needs]; exact hj),
      fun ⟨a, found, related⟩ => read.extracted_none E _ none ⟨a, found, related⟩⟩
  refine ⟨β, small, Nat.le_trans explained (Nat.add_le_add_right (Nat.add_le_add_right lost _) _), ?_⟩
  rcases survive with enough | rare
  · exact .inl enough
  · exact .inr (by omega)

end Verity.Security.Sampled
