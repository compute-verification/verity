import security.Definitions.Goals

/-! Properties of an argument for a relation between statements and witnesses.
    `run P V x` is the transcript when prover P meets verifier V on statement x,
    and `verifier c` is the honest verifier with public coins c. A protocol
    supplies `run` (Core's rounds run through `Protocol.interact`), so none of these
    properties fixes an execution model or a construction. Each experiment
    supplies its own trials and bounds. As in Goals, soundness-type properties
    bound an event on a run, and privacy compares two distributions. -/
set_option autoImplicit false
namespace Verity.Security

/-- Black-box access. Rerun the same prover against the honest verifier
    on chosen coins, read the transcript, and eventually answer. -/
inductive Extractor (Coins Transcript Witness : Type) where
  | output (w : Option Witness)
  | rerun (coins : Coins) (next : Transcript → Extractor Coins Transcript Witness)

namespace Extractor
variable {C T W : Type} (oracle : C → T)

def extract : Extractor C T W → Option W
  | output w => w
  | rerun c next => (next (oracle c)).extract

def reruns : Extractor C T W → Nat
  | output _ => 0
  | rerun c next => (next (oracle c)).reruns + 1

end Extractor

variable {Statement Witness Prover Verifier Coins Tape Seed Transcript : Type}

/-- On each related pair, the honest prover with randomness ρ convinces
    the honest verifier with coins c, except within the bound. -/
def Complete (relation : Statement → Witness → Prop)
    (honest : Statement → Witness → Tape → Prover) (verifier : Coins → Verifier)
    (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (within : Statement → Witness → (Tape × Coins → Prop) → Prop) : Prop :=
  ∀ x w, relation x w →
    within x w fun r => ¬accepts x (run (honest x w r.1) (verifier r.2) x)

/-- One extractor for every prover and statement, with its own seed.
    Bound the joint event that the honest verifier accepts and the extractor
    returns no related witness. The bound may depend on the prover, for
    example through a collision finder that the construction builds from it. -/
def KnowledgeSound (relation : Statement → Witness → Prop) (verifier : Coins → Verifier)
    (run : Prover → Verifier → Statement → Transcript)
    (accepts : Statement → Transcript → Prop)
    (efficient : (Statement → Seed → Extractor Coins Transcript Witness) → Prop)
    (within : Prover → Statement → (Coins × Seed → Prop) → Prop) : Prop :=
  ∃ E, efficient E ∧ ∀ P x,
    Sound (fun r : Coins × Seed => accepts x (run P (verifier r.1) x))
      (fun r => (E x r.2).extract fun c => run P (verifier c) x)
      (fun w => ¬∃ w', w = some w' ∧ relation x w') (within P x)

/-- Special honest-verifier zero knowledge. Given the statement and the
    honest verifier's coins in advance, one simulator reproduces the
    distribution of transcripts over the honest prover's randomness. -/
def SHVZK {Dist : Type → Type} [Monad Dist] (relation : Statement → Witness → Prop)
    (honest : Statement → Witness → Tape → Prover) (verifier : Coins → Verifier)
    (run : Prover → Verifier → Statement → Transcript) (tape : Dist Tape)
    (efficient : (Statement × Coins → Dist Transcript) → Prop)
    (close : Dist Transcript → Dist Transcript → Prop) : Prop :=
  Private (Auditor := Unit)
    (fun _ (r : {xw : Statement × Witness // relation xw.1 xw.2} × Coins) =>
      (fun ρ => run (honest r.1.1.1 r.1.1.2 ρ) (verifier r.2) r.1.1.1) <$> tape)
    (fun _ r => pure (r.1.1.1, r.2)) efficient close

/-- Zero knowledge against every verifier, not only the honest one. For
    each verifier, one simulator that sees only the statement reproduces
    the distribution of that verifier's transcripts. -/
def ZeroKnowledge {Dist : Type → Type} [Monad Dist] (relation : Statement → Witness → Prop)
    (honest : Statement → Witness → Tape → Prover)
    (run : Prover → Verifier → Statement → Transcript) (tape : Dist Tape)
    (efficient : (Statement → Dist Transcript) → Prop)
    (close : Dist Transcript → Dist Transcript → Prop) : Prop :=
  Private (Auditor := Verifier)
    (fun V (r : {xw : Statement × Witness // relation xw.1 xw.2}) =>
      (fun ρ => run (honest r.1.1 r.1.2 ρ) V r.1.1) <$> tape)
    (fun _ r => pure r.1.1) efficient close

end Verity.Security
