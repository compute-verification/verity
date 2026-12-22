import security.Proofs.Accounting.Compute.Binding
import security.Proofs.Protocols.Sampled

/-! Two-stage SPOT over any knowledge-sound base argument whose selected
    statements can be read as statements about the children of blocks.
    The experiment is joint: both samples, the base verifier's coins and
    the base extractor's seed. -/
set_option autoImplicit false
namespace Verity.Compute
open Security PoUW
variable {Block Pos : Type} {Op : Nat → Type} {Blind : Type} {width : Nat}
  {X C₁ C₂ Statement Witness Prover Verifier Coins Seed Transcript : Type}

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

open Classical in
/-- What the base extractor returns on each run. The run's coins decide
    acceptance only: the extractor reruns the base prover on coins of its
    own, so the witness depends on the samples and the seed. -/
noncomputable def extracted (E : Statement → Seed → Extractor Coins Transcript Witness)
    (oracle : Pos × Fin b.children → Block → Coins → Transcript) : Extracted b (Coins × Seed) D commit where
  child := read.child
  ports := read.ports
  witness w r j := ((E (select w j) r.2).extract (oracle w j)).bind fun a =>
    if relation (select w j) a then some (read.witness w j a) else none

theorem extracted_sound (E : Statement → Seed → Extractor Coins Transcript Witness)
    (oracle : Pos × Fin b.children → Block → Coins → Transcript) :
    ∀ w r j a, (read.extracted E oracle).witness w r j = some a → CircuitStatement.Holds _ eval a := by
  intro w r j a h
  simp only [extracted] at h
  obtain ⟨a', -, h⟩ := Option.bind_eq_some_iff.mp h
  split at h
  · next related => cases h; exact read.holds w j a' related
  · cases h

theorem extracted_none {E : Statement → Seed → Extractor Coins Transcript Witness}
    {oracle : Pos × Fin b.children → Block → Coins → Transcript} {w : Pos × Fin b.children} {r : Coins × Seed}
    {j : Block} (h : (read.extracted E oracle).witness w r j = none) :
    ¬∃ a, (E (select w j) r.2).extract (oracle w j) = some a ∧ relation (select w j) a := by
  rintro ⟨a, found, related⟩
  simp [extracted, found, related] at h

/-- Reruns of the base prover that extracting one run's witnesses takes:
    one extraction for each needed block. Finding a collision extracts
    from two runs. -/
def reruns (E : Statement → Seed → Extractor Coins Transcript Witness)
    (oracle : Pos × Fin b.children → Block → Coins → Transcript) (u : (Pos × Fin b.children) × (Coins × Seed)) : Nat :=
  ((b.needs u.1.1).map fun j => (E (select u.1 j) u.2.2).reruns (oracle u.1 j)).sum

theorem reruns_le {E : Statement → Seed → Extractor Coins Transcript Witness}
    {oracle : Pos × Fin b.children → Block → Coins → Transcript} {K : Nat}
    (each : ∀ s σ (o : Coins → Transcript), (E s σ).reruns o ≤ K) (u : (Pos × Fin b.children) × (Coins × Seed)) :
    reruns (b := b) (select := select) E oracle u ≤ (b.needs u.1.1).length * K := by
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
      whose own witnesses read an entry two ways, and β;
    * either at least `minSurvivors` positions survive the blocks that are
      incorrect at the extracted stage-one trace, or the accepted runs are
      at most `maxUndetected` for each trial and the same three terms.

    β² is at most the number of entries times the ordered pairs of runs
    whose witnesses read one entry differently. The extracted stage-one
    trace is fixed by the prover and the extractor and reads no challenge.
    A run knows it when every witness extracted on that run reads each
    listed stage-one entry as it does: the β term counts the runs that do
    not. Extracting one run's witnesses reruns the base prover
    `Reading.reruns` times, and a collision takes two runs. -/
theorem two_stage_sound (b : Batch Pos Block) (t : Target)
    (check : sufficient b.positions.length b.children t = true)
    (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool) (commit : Commitment Blind width)
    (relation : Statement → Witness → Prop) (verifier : Coins → Verifier)
    (run : Prover → Verifier → Statement → Transcript) (accepts : Statement → Transcript → Prop)
    (efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (trials : List (Coins × Seed)) (ε : Prover → Statement → Nat)
    (base : KnowledgeSound relation verifier run accepts efficient fun P s event => hits trials event ≤ ε P s)
    (d : Sampled.Design X C₁ Pos C₂ (Fin b.children) Block Statement) (x : X)
    (needs : ∀ i k, d.selected x i k = b.needs i)
    (P : Sampled.Prover C₁ Pos C₂ (Fin b.children) Block Prover)
    (read : Reading b D commit eval relation fun w j => d.statement x P.first w.1 (P.second w.1) w.2 j)
    (parent : Block → D.Gate → Prop)
    (cover : ∀ j g, parent j g ↔ ∃ k, read.child j k g)
    (apart : ∀ j k l g, read.child j k g → read.child j l g → k = l)
    (ported : ∀ w j g, D.boundary (read.child j w.2) g → ∃ p ∈ read.ports w j, g ∈ p.1.gates)
    (one : List (Entry D width)) (two : Pos → List (Entry D width))
    (separate : ∀ i, ∀ e ∈ one ++ two i, ∀ e' ∈ one ++ two i, ∀ g ∈ e.1.gates, g ∈ e'.1.gates → e = e')
    (shared : ∀ w, ∀ j ∈ b.needs w.1, ∀ p ∈ read.ports w j,
      p ∈ one ∨ p ∈ two w.1 ∧ ∀ g ∈ p.1.gates, ¬D.boundary (parent j) g) :
    ∃ E, efficient E ∧
      let y := read.extracted E fun w j c =>
        run (P.base w.1 w.2 j) (verifier c) (d.statement x P.first w.1 (P.second w.1) w.2 j)
      let accepted := fun u : (Pos × Fin b.children) × (Coins × Seed) =>
        Sampled.accepts d accepts x (Sampled.run d run P (Sampled.verifier verifier (u.1.1, u.1.2, u.2.1)) x)
      let knowledge := (b.samples.map fun w => ((b.needs w.1).map fun j =>
        ε (P.base w.1 w.2 j) (d.statement x P.first w.1 (P.second w.1) w.2 j)).sum).sum
      let conflicts := hits (b.joint trials) fun u => ∃ e ∈ one ++ two u.1.1, y.conflict u e
      ∃ β : Nat,
        β * β ≤ (one.length + (b.positions.map fun i => (two i).length).sum) * y.pairs trials one two ∧
        hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1,
            ¬Explained D eval commit parent read.child read.ports (y.first trials one) (y.second trials one two)
              u.1 j) ≤ knowledge + conflicts + β ∧
        (t.minSurvivors ≤ (credited b.positions b.needs fun j =>
            decide (incorrect D eval (fun g => some (y.first trials one g)) parent j)).length ∨
          hits (b.joint trials) accepted ≤ trials.length * t.maxUndetected + knowledge + conflicts + β) := by
  obtain ⟨E, fast, sound⟩ := base
  refine ⟨E, fast, ?_⟩
  intro y accepted knowledge conflicts
  obtain ⟨β, small, explained, survive⟩ := two_stage_extracted b t check D eval commit trials y
    (read.extracted_sound E _) parent cover apart ported one two separate shared accepted
  have lost : hits (b.joint trials) (fun u => accepted u ∧ ∃ j ∈ b.needs u.1.1, y.witness u.1 u.2 j = none) ≤
      knowledge := by
    unfold Batch.joint
    rw [hits.rows]
    refine sum_le _ fun w _ => Nat.le_trans (hits.mono trials fun r h => ?_)
      (hits.union trials (b.needs w.1) _ _ fun j _ => sound (P.base w.1 w.2 j) _)
    obtain ⟨ok, j, hj, none⟩ := h
    exact ⟨j, hj, (Sampled.accepts_run d run accepts P _ x).mp ok j (by rw [needs]; exact hj),
      fun ⟨a, found, related⟩ => read.extracted_none none ⟨a, found, related⟩⟩
  refine ⟨β, small, Nat.le_trans explained (Nat.add_le_add_right (Nat.add_le_add_right lost _) _), ?_⟩
  rcases survive with enough | rare
  · exact .inl enough
  · exact .inr (by omega)

end Verity.Compute
