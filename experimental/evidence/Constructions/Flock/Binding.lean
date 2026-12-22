import security.Proofs.Protocols.SPOT.Sound
import security.Proofs.Protocols.SPOT.Layout
import security.Proofs.Protocols.Sampling
import evidence.Constructions.Flock.Spot

/-! Soundness of two-stage SPOT over the chain, from `two_stage_sound`.
    The base is any knowledge-sound argument for the circuit relation on
    the statements `selected`, under Flock's row commitment. Flock itself
    proves the statement of one independent instance. Reading that as
    `selected`, with a fed first port as the output before it, is checked
    by execution alone: a `Reading` from Flock's own statement would
    replace `reading` here and change nothing else. -/
set_option autoImplicit false
/-! ## Coverage of the layout's design

One block and one child of it, each uniform. -/
namespace Verity.Security.Sampled.PortLayout
variable {Op : Nat → Type} {D : CircuitDescription Op} (L : PortLayout D)

private theorem once {d : Nat} (k : Fin d) : (List.finRange d).countP (fun r => [r].contains k) = 1 := by
  have same : (fun r : Fin d => [r].contains k) = fun r => r == k := by
    funext r
    rw [List.contains_cons, List.contains_nil, Bool.or_false]
    exact Bool.eq_iff_iff.mpr ⟨fun h => (beq_iff_eq.mp h).symm ▸ beq_self_eq_true _, fun h => (beq_iff_eq.mp h).symm ▸ beq_self_eq_true _⟩
  rw [same]
  have le : List.count k (List.finRange d) ≤ 1 := List.nodup_iff_count.mp (List.nodup_finRange d) k
  have pos : 0 < List.count k (List.finRange d) := List.count_pos_iff.mpr (List.mem_finRange k)
  exact Nat.le_antisymm le pos

/-- The blocks a set of incorrect blocks holds. -/
def bad (M : Fin L.blocks → Bool) : Nat := ((List.finRange L.blocks).filter (M ·)).length

private theorem sum_ones {α : Type} (l : List α) : (l.map fun _ => 1).sum = l.length := by
  induction l with
  | nil => rfl
  | cons _ _ ih => simp [ih, Nat.add_comm]

private theorem min_ones {α : Type} (l : List α) (ne : l ≠ []) : ((l.map fun _ => 1).min?).getD 0 = 1 := by
  cases l with
  | nil => contradiction
  | cons x xs =>
    have all : ∀ ys : List α, (ys.map fun _ => 1).foldl min 1 = 1 := by
      intro ys
      induction ys <;> simp_all
    rw [List.map_cons, List.min?_cons', all]
    rfl

theorem undetected (kids : 0 < L.children) (M : Fin L.blocks → Bool) :
    L.design.undetected M = L.blocks*L.children - L.bad M := by
  have min : L.design.minDetections = fun _ => 1 := by
    funext a
    show (([a].flatMap fun _ => (List.finRange L.children).map fun k =>
      (List.finRange L.children).countP fun r => [r].contains k).min?).getD 0 = 1
    simp only [List.flatMap_singleton, once]
    exact min_ones _ fun empty => by have := congrArg List.length empty; simp at this; omega
  show (List.finRange L.blocks).length * (List.finRange L.children).length -
    (((List.finRange L.blocks).filter fun a => !([a].all fun b => !M b)).map L.design.minDetections).sum = _
  rw [min, sum_ones]
  simp [bad]

/-- With m incorrect blocks or more, all but m of the pairs of challenges can miss. -/
theorem coverage (kids : 0 < L.children) {m : Nat} (some : 0 < m) (few : m ≤ L.blocks*L.children) :
    Coverage L.design (fun M => m ≤ L.bad M) ⟨L.blocks*L.children - m,L.blocks*L.children⟩ := by
  have size : L.design.first.length * L.design.second.length = L.blocks*L.children := by simp [design]
  refine Coverage.of_counts _ _ _ (by simp [ErrorRate.valid]; omega) (by rw [size]; omega) fun M harm => ?_
  rw [L.undetected kids, size]
  show _ ≤ L.blocks*L.children * (L.blocks*L.children - m) / (L.blocks*L.children)
  rw [Nat.mul_div_cancel_left _ (by omega)]
  omega
/-- Sixteen blocks of two children with one incorrect block or more: at
    most 31 of the 32 pairs of challenges miss it. -/
theorem coverage_pairs (blocks : L.blocks = 16) (children : L.children = 2) :
    Coverage L.design (fun M => 1 ≤ L.bad M) ⟨31,32⟩ := by
  have general := L.coverage (m := 1) (by omega) (by omega) (by rw [blocks, children]; omega)
  have rate : (⟨L.blocks*L.children - 1,L.blocks*L.children⟩ : ErrorRate) = ⟨31,32⟩ := by rw [blocks, children]
  exact rate ▸ general

end Verity.Security.Sampled.PortLayout

namespace Verity.Flock.Argument
open Verity.Security Verity.Security.Sampled
universe u
variable {D : CircuitDescription Op} (L : PortLayout D)

/-- A trace with the salt of each port. -/
abbrev Opening (D : CircuitDescription Op) := D.Trace × (Nat → Bits 1536)

/-- The circuit relation of a statement, on openings. -/
def Opens (s : CircuitStatement D rowCommitment) (a : Opening D) : Prop := s.Holds Op.eval ⟨a.1,fun i => a.2 i⟩

/-- The protocol's design: the two commitment messages, one block and one
    child of it, and the statement `selected` for that child. -/
def design : Sampled.Design Unit ByteArray (Fin L.blocks) ByteArray (Fin L.children) L.design.Child
    (CircuitStatement D rowCommitment) where
  selected _ a r := L.design.selected (a,r)
  statement _ stageOne _ stageTwo _ j := selected L stageOne stageTwo j.1 j.2

/-- The stage-one commitments of a message, by block and index. -/
def first (stageOne : ByteArray) (j : Fin L.blocks) (q : Nat) : Bits 1024 := rowBits 1024 (entry stageOne (L.ones*j.val+q))

/-- The stage-two commitments sent after each first challenge. -/
def second (stageTwo : Fin L.blocks → ByteArray) (i : Fin L.blocks) (q : Nat) : Bits 1024 := rowBits 1024 (entry (stageTwo i) q)

/-- The selected statements are statements about the children already. -/
def reading (stageOne : ByteArray) (stageTwo : Fin L.blocks → ByteArray) :
    Reading L.design D rowCommitment Op.eval Opens
      (fun w j => (design L).statement () stageOne w.1 (stageTwo w.1) w.2 j) where
  child j := L.child j.1 j.2
  ports w j := L.ports (first L stageOne) (second L stageTwo w.1) j.1 j.2
  witness _ _ a := ⟨a.1,fun i => a.2 i⟩
  holds _ _ _ h := h

variable {V Coins Seed T : Type} {P : Type u}

/-- **Two-stage SPOT over the chain, for every prover.** For a checked
    layout, a sampling design with Core's coverage and a knowledge-sound
    base argument counted on a list of trials, what the base extractor
    returns is bounded as `Extracted.Bounded` says: the unexplained
    accepted runs, and either no harm at the extracted stage-one trace or
    few accepted runs. The base's knowledge soundness and `counted` are
    the premises the argument's side supplies. -/
theorem two_stage (ok : L.check = true) {harmful : (Fin L.blocks → Bool) → Prop} {δ : ErrorRate}
    (coverage : Coverage L.design harmful δ)
    {baseVerifier : Coins → V} {baseRun : P → V → CircuitStatement D rowCommitment → T}
    {accept : CircuitStatement D rowCommitment → T → Prop}
    {efficient : (CircuitStatement D rowCommitment → Seed → Extractor Coins T (Opening D)) → Prop}
    {within : P → CircuitStatement D rowCommitment → (Coins × Seed → Prop) → Prop}
    (base : KnowledgeSound Opens baseVerifier baseRun accept efficient within)
    (p : Sampled.Prover ByteArray (Fin L.blocks) ByteArray (Fin L.children) L.design.Child P)
    {trials : List (Coins × Seed)} {ε : Fin L.blocks × Fin L.children → L.design.Child → Nat}
    (counted : ∀ w ∈ L.design.pairs, ∀ j ∈ L.design.selected w, ∀ event,
      within (p.base w.1 w.2 j) ((design L).statement () p.first w.1 (p.second w.1) w.2 j) event →
        hits trials event ≤ ε w j) :
    ∃ E, efficient E ∧
      let y := (reading L p.first p.second).extracted E fun w j c =>
        baseRun (p.base w.1 w.2 j) (baseVerifier c) ((design L).statement () p.first w.1 (p.second w.1) w.2 j)
      let accepted := fun u : (Fin L.blocks × Fin L.children) × (Coins × Seed) =>
        Sampled.accepts (design L) accept () (Sampled.run (design L) baseRun p
          (Sampled.verifier baseVerifier (u.1.1,u.1.2,u.2.1)) ())
      y.Bounded L.parent harmful δ trials (L.first (first L p.first))
        (fun i => L.second (second L p.second i) i) accepted
        (L.design.pairs.map fun w => ((L.design.selected w).map fun j => ε w j).sum).sum :=
  two_stage_sound coverage base (design L) () (fun _ _ => rfl) p counted (reading L p.first p.second)
    (L.refinement (first L p.first) (second L p.second) ok) (L.tables (first L p.first) (second L p.second) ok)

end Verity.Flock.Argument
