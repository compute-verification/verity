module

public import security.Definitions.Goals

/-! Properties of an argument for a relation between statements and witnesses.
    `run P V x` is the transcript when prover P meets verifier V on statement x,
    and `verifier c` is the honest verifier with public coins c. A construction
    supplies `run` from the execution of its graph (`Rounds.Protocol.interact`), so
    none of these properties names a construction. Each experiment
    supplies its own trials and bounds. As in Goals, soundness-type properties
    bound an event on a run, and privacy compares two distributions. -/

@[expose] public section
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

/-- Ask once per entry, retaining the order and multiplicity of challenges.
Only after the last reply can the local decoder decide on a witness. -/
def rerunAll : List C → (List T → Option W) → Extractor C T W
  | [], answer => .output (answer [])
  | c :: cs, answer => .rerun c fun t => rerunAll cs fun ts => answer (t :: ts)

end Extractor

/-- The seed specifies the exact query sequence for each public statement.
This restricts access to the prover and leaves the decoder's work unbounded. -/
def QueriesSeed {X C T W : Type} (E : X → List C → Extractor C T W) : Prop :=
  ∀ x seed, ∃ answer, E x seed = Extractor.rerunAll seed answer

/-- Fix both the reruns and the local algorithm. The decoder receives
the public statement and the replies in order, including failed runs.
Its running time is a separate obligation. -/
def UsesDecoder {X C T W : Type} (decode : X → List T → Option W)
    (E : X → List C → Extractor C T W) : Prop :=
  ∀ x seed, E x seed = Extractor.rerunAll seed (decode x)

universe u
variable {Statement Witness Verifier Coins Tape Seed Transcript : Type}
-- A prover may live in any universe: an arbitrary handler of a graph's
-- actions quantifies over the actions' types.
variable {Prover : Type u}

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

/-- Simulation from a public input. One simulator per auditor reproduces
    its view of every supported secret from the public input alone. With the
    public input fixed this is Core's `Private`. -/
def Simulated {Auditor Public Secret View : Type} {Dist : Type → Type}
    (real : Auditor → Public → Secret → Dist View) (supported : Public → Secret → Prop)
    (efficient : (Public → Dist View) → Prop) (close : Dist View → Dist View → Prop) : Prop :=
  ∀ a, ∃ sim : Public → Dist View, efficient sim ∧
    ∀ u x, supported u x → close (real a u x) (sim u)

theorem Simulated.private {Auditor Public Secret View : Type} {Dist : Type → Type}
    {real : Auditor → Public → Secret → Dist View} {supported : Public → Secret → Prop}
    {efficient : (Public → Dist View) → Prop} {close : Dist View → Dist View → Prop}
    (simulated : Simulated real supported efficient close) (u : Public) :
    Private (fun a x => real a u x) (supported u) (fun d => ∃ sim, efficient sim ∧ d = sim u) close :=
  fun a => (simulated a).elim fun sim ok => ⟨sim u,⟨sim,ok.1,rfl⟩,ok.2 u⟩

/-- Special honest-verifier zero knowledge. Given the statement and the
    honest verifier's coins in advance, one simulator reproduces the
    distribution of transcripts over the honest prover's randomness.
    The statement and the coins are public and the witness is secret. -/
def SHVZK {Dist : Type → Type} [Functor Dist] (relation : Statement → Witness → Prop)
    (honest : Statement → Witness → Tape → Prover) (verifier : Coins → Verifier)
    (run : Prover → Verifier → Statement → Transcript) (tape : Dist Tape)
    (efficient : (Statement × Coins → Dist Transcript) → Prop)
    (close : Dist Transcript → Dist Transcript → Prop) : Prop :=
  Simulated (Auditor := Unit)
    (fun _ (u : Statement × Coins) (w : Witness) =>
      (fun ρ => run (honest u.1 w ρ) (verifier u.2) u.1) <$> tape)
    (fun u w => relation u.1 w) efficient close

end Verity.Security
