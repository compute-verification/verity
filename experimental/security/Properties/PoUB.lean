import security.Definitions.Goals
import security.Definitions.Finite
import security.Definitions.Models.Hardware
import security.Properties.Interaction
import verity.protocols.accounting.memory.PoUB

/-! PoUB's top layer over Core's rounds. One pass of Core's `poub`: the
    memory attester sends a seed, the prover commits a receipt over the
    whole store, the attester picks openings, checks them against its
    measurement and reports one bit to the verifier. The claim is about the
    hardware: how many bits reached the chips during the pass. A prover is
    a program of a hardware model fixed before it, so what it moved is the
    model's report, not a free field. The construction's error terms live
    here. Statements only. -/
set_option autoImplicit false
namespace Verity.Properties.PoUB
open Rounds

/-- What the store and the tag oracle fix before any coin. -/
abbrev World (Store Q R : Type) := Store × (Q → R)

/-- One trial: the world, the honest prover's tape and the attester's coins. -/
abbrev Trial (Store Q R Tape Coins : Type) := World Store Q R × Tape × Coins

/-- What a program did on one trial, as its model reports: a placed
    circuit and its pebbling, the pass's window on its clock, the blocks it
    regenerated and its tag computations. -/
structure Usage (Op : Nat → Type) (L : Type) where
  circuit : CircuitDescription Op
  place : Placement circuit L
  pebbling : Pebbling place
  pass : Std.Rco Nat
  regens : Nat
  calls : Nat

/-- PoUB's hardware models. -/
abbrev Model (Store Q R Tape Coins : Type) (Op : Nat → Type) (L : Type) :=
  Rounds.Model (World Store Q R) (Trial Store Q R Tape Coins) (Usage Op L)

/-- One pass over a registered store of N blocks of b bits, with s sampled
    openings and h-bit tags. The prover's functions and the check read the
    oracle. The experiment ranges over every store, oracle, tape and coin;
    the attester's `clock` request is the measured one, and `window` reads
    the pass's window off its answer. -/
structure Audit (I : Inputs) (Store Q R Tape Coins X Y Z : Type) (Op : Nat → Type) (L : Type) where
  prover : Party
  attester : Party
  verifier : Party
  witness : I prover X
  seed : I attester Message
  sample : I attester Y
  clock : I attester Z
  receipt : (Q → R) → X → Message → Option Message
  position : Y → Message → Message → Option Message
  opening : (Q → R) → X → Message → Message → Option Message
  check : (Q → R) → Z → List Message → Bool
  blocks : Nat
  blockBits : Nat
  samples : Nat
  tagBits : Nat
  window : Z → Std.Rco Nat
  experiment : Experiment I (Trial Store Q R Tape Coins)
  measurement : Measurement I prover verifier (Trial Store Q R Tape Coins) (Usage Op L)

variable {I : Inputs} {Store Q R Tape Coins X Y Z : Type} {Op : Nat → Type} {L : Type}
  (a : Audit I Store Q R Tape Coins X Y Z Op L) (M : Model Store Q R Tape Coins Op L)

def Audit.protocol (H : Q → R) : Protocol I :=
  poub a.prover a.attester a.verifier a.witness a.seed a.sample a.clock
    (a.receipt H) a.position (a.opening H) (a.check H)

/-- Core accepts the pass's schedule at every oracle, so with
    `deviate_valid` no deviation makes soundness vacuous. -/
theorem Audit.protocol_valid (H : Q → R) : (a.protocol H).valid = true := rfl

/-- The attester's device measures the window of the run it watches: its
    clock is measured, and every reading of it is the window the model
    reports for that run. This is the trusted-device premise. -/
def Audit.MeasuresWindow : Prop :=
  a.measurement.measured a.clock = true ∧
    ∀ t u n z, a.measurement.reading t u a.clock n = some z → a.window z = u.pass

/-- ⟨P,V⟩ = 1 when the program plays the prover on one trial. -/
def accepted (prog : M.Program) (t : Trial Store Q R Tape Coins) : Prop :=
  M.Accepted a.experiment a.measurement Prod.fst (fun w => a.protocol w.2) prog t

/-- Bits delivered into the chips from any device outside them during the pass. -/
noncomputable def delivered (chips : L → Prop) (prog : M.Program) (t : Trial Store Q R Tape Coins) : Nat :=
  let u := M.usage prog t
  u.pebbling.delivered chips u.pass

/-- On every trial the chips hold at most S bits when the pass starts, and
    the program regenerates at most G blocks and makes at most q tag
    computations. -/
def Bounded (chips : L → Prop) (prog : M.Program) (S G q : Nat) : Prop :=
  ∀ t, let u := M.usage prog t
    (u.pebbling.resident chips u.pass.lower).length ≤ S ∧ u.regens ≤ G ∧ u.calls ≤ q

/-- The pass credits k blocks, yet fewer bits reached the chips than they
    hold, after the slack: S held, G regenerated, λ to name the k blocks. -/
def short (S G k lam : Nat) (d : Nat) : Prop :=
  d + S + G * a.blockBits + lam < k * a.blockBits

/-- The deployed error `((k−1)/N)^s + s/2^h + ways/2^λ`: the sample misses
    every block never computed on, a guessed tag, and a program that named
    k blocks among `ways` choices (`C(q,k)`) with λ bits fewer than they hold. -/
def passError (k lam ways : Nat) : Rat :=
  ((k - 1 : Nat) / a.blocks : Rat) ^ a.samples + (a.samples : Rat) / 2 ^ a.tagBits + (ways : Rat) / 2 ^ lam

/-- **Soundness.** A program within budget is accepted while the chips
    received fewer bits than the credit, after the slack, within ε at its
    k, q and λ. -/
def Sound (chips : L → Prop) (ε : Nat → Nat → Nat → Rat) : Prop :=
  a.MeasuresWindow → ∀ prog S G q k lam, Bounded M chips prog S G q →
    Security.Sound (accepted a M prog) (delivered M chips prog) (short a S G k lam)
      (a.experiment.atMost (ε k q lam))

/-- **Completeness.** The honest program implements the prover's rounds,
    stays within its budget and is accepted on every trial, with the whole
    store delivered to its chips. -/
def Complete (chips : L → Prop) (honest : M.Program) (S G q : Nat) : Prop :=
  Bounded M chips honest S G q ∧
    M.Implements a.experiment a.measurement Prod.fst (fun w => a.protocol w.2) honest ∧
    Security.Useful (accepted a M honest) (delivered M chips honest)
      (a.blocks * a.blockBits ≤ ·) (a.experiment.atMost 0)

/-- The oracle together with the verifier's view. -/
abbrev Seen (Q R : Type) := (Q → R) × Option (List (Option Message))

/-- **Privacy against the verifier.** The verifier's view of an honest
    pass, with the oracle, is simulated from its verdict. No privacy is
    claimed against the attester, which sees the openings. -/
def Private {Dist : Type → Type} [Monad Dist] (honest : M.Program)
    (efficient : (Prop → Dist (Seen Q R)) → Prop)
    (close : Dist (Seen Q R) → Dist (Seen Q R) → Prop) : Prop :=
  Security.Private (Auditor := Unit)
    (fun _ (t : Trial Store Q R Tape Coins) =>
      let g := a.protocol t.1.2
      let supply : Supply I := a.measurement.supply a.experiment t (M.usage honest t)
      pure (t.1.2, (g.played a.prover (M.strategy honest t.1) supply).map (g.view a.verifier)))
    (fun _ t => pure (accepted a M honest t)) efficient close

end Verity.Properties.PoUB
