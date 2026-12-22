import security.Proofs.Protocols.SPOT.Sound
import security.Proofs.Protocols.SPOT.Layout
import evidence.Constructions.Flock.Spot

/-! Soundness of two-stage SPOT over the chain, from `two_stage_sound`.
    The base is any knowledge-sound argument for the circuit relation on
    the statements `selected`, under Flock's row commitment. Flock itself
    proves the statement of one independent instance. Reading that as
    `selected`, with a fed first port as the output before it, is checked
    by execution alone: a `Reading` from Flock's own statement would
    replace `reading` here and change nothing else. -/
set_option autoImplicit false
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
