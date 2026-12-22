import verity.protocols.accounting.memory.PoUB
import verity.runtime.Runtime
import security.Definitions.Goals
import security.Definitions.Finite
import security.Definitions.Models.Hardware

/-! PoUB, proof of useful bandwidth, as a construction over `Exchange.poub`.
    One pass: the memory attester sends a seed, the prover commits a
    receipt over the whole registered store, the attester then names the
    openings, checks them and reports one bit to the verifier. The claim
    is about the hardware, not the transcript: how many bits reached the
    chips during the pass. Statements only; nothing here is proved. -/
set_option autoImplicit false
namespace Verity.Properties.PoUB
open Exchange (prover verifier memoryAttester roles assign)

/-- The prover's input P holds the store; the attester's M holds the
    registration and its coins. The verifier and network attester hold nothing. -/
abbrev Inputs (P M : Type) : Exchange.Inputs := roles P Unit M Unit

/-- The honest prover's two messages and the attester's three functions. -/
structure Construction (P M : Type) where
  seedBits : Nat
  receiptBits : Nat
  challengeBits : Nat
  openingBits : Nat
  seed : M → Bits seedBits
  receipt : Bits seedBits → P → Bits receiptBits
  challenge : Bits seedBits → Bits receiptBits → M → Bits challengeBits
  opening : Bits seedBits → Bits challengeBits → P → Bits openingBits
  check : Bits seedBits → Bits receiptBits → Bits challengeBits → Bits openingBits → M → Bool

variable {P M : Type}

def Construction.protocol (c : Construction P M) : Exchange.Protocol (Inputs P M) verifier :=
  Exchange.build (Exchange.poub (I := Inputs P M) (pure c.seed)
    (fun s x => Thunk.pure (c.receipt s x)) c.challenge
    (fun s q x => Thunk.pure (c.opening s q x)) (pure c.check))

/-- Any prover: a local algorithm at the prover's endpoint and its input in each round. -/
abbrev Prover (P M : Type) := Exchange.Local (Inputs P M prover) × (Nat → P)

/-- The protocol's own prover on a fixed store. -/
def Construction.honest (c : Construction P M) (store : P) : Prover P M :=
  (c.protocol.project prover, fun _ => store)

/-- The verifier's record when prover A meets the honest attester with
    input m and the honest verifier; none if the schedule is rejected. -/
def Construction.view (c : Construction P M) (A : Prover P M) (m : M) : Option Exchange.State :=
  let a := c.protocol
  let r := do
    a.validate [prover, memoryAttester, verifier]
    Exchange.interact a.rounds verifier
      [⟨prover, A.1⟩, ⟨memoryAttester, a.project memoryAttester⟩, ⟨verifier, a.project verifier⟩]
      (fun p t => assign (A.2 t) () m () p) (fun _ _ => none)
  r.toOption.map fun r => r.localState verifier

def Construction.verdict (c : Construction P M) (A : Prover P M) (m : M) : Option Bool :=
  (c.view A m).bind (·.verdict)

/-! ## The pass's parameters and error -/

/-- `C(q,k)`, for the pass's error term. -/
def choose : Nat → Nat → Nat
  | _, 0 => 1
  | 0, _ + 1 => 0
  | n + 1, k + 1 => choose n k + choose n (k + 1)

/-- One pass: N blocks of b bits, h-bit tags, s sampled openings, and k
    blocks credited. The slack charges what the chips hold at the seed
    (S bits), the blocks they regenerate (G) and the λ bits that name
    which k of the device's q tag computations carried a block. -/
structure Pass where
  blocks : Nat
  blockBits : Nat
  tagBits : Nat
  samples : Nat
  credited : Nat
  chipBits : Nat
  regens : Nat
  queries : Nat
  slackBits : Nat

structure Pass.Valid (p : Pass) : Prop where
  positive : 0 < p.credited
  credited : p.credited ≤ p.blocks

namespace Pass
variable (p : Pass)

def slack : Nat := p.chipBits + p.regens * p.blockBits + p.slackBits

/-- The pass credits k blocks, yet fewer bits reached the chips, after the slack. -/
def short (delivered : Nat) : Prop := delivered + p.slack < p.credited * p.blockBits

/-- `((k−1)/N)^s + s/2^h + C(q,k)/2^λ` over the denominator `N^s·2^h·2^λ`:
    the sample misses every block never computed on, a guessed tag, and a
    device that described k blocks in fewer bits than they hold. -/
def errorNum : Nat :=
  (p.credited - 1) ^ p.samples * 2 ^ p.tagBits * 2 ^ p.slackBits +
  p.samples * p.blocks ^ p.samples * 2 ^ p.slackBits +
  choose p.queries p.credited * p.blocks ^ p.samples * 2 ^ p.tagBits

def errorDen : Nat := p.blocks ^ p.samples * 2 ^ p.tagBits * 2 ^ p.slackBits

/-- An event's share of the finite experiment is at most the pass's error. -/
def within {Run : Type} (runs : List Run) (event : Run → Prop) : Prop :=
  hits runs event * p.errorDen ≤ runs.length * p.errorNum

end Pass

/-! ## The hardware and the experiment -/

/-- What the hardware did on one run: a placed circuit and its pebbling. -/
structure Hardware (Op : Nat → Type) (L : Type) where
  circuit : CircuitDescription Op
  place : Placement circuit L
  pebbling : Pebbling place

/-- Bits delivered into the chips from any device outside them during the pass. -/
noncomputable def Hardware.delivered {Op : Nat → Type} {L : Type} (x : Hardware Op L)
    (chips : L → Prop) (pass : Std.Rco Nat) : Nat :=
  x.pebbling.delivered chips pass

/-- The finite experiment. A world (the store, the tag oracle) is fixed
    before the attester's coins; the attester's input is read from both.
    Repeated entries encode weights. -/
structure Experiment (M World Coins : Type) where
  worlds : List World
  coins : List Coins
  attester : World → Coins → M

def Experiment.runs {World Coins : Type} (e : Experiment M World Coins) : List (World × Coins) :=
  e.worlds.flatMap fun w => e.coins.map (Prod.mk w)

/-- A device: its endpoint, fixed by the world before any coin, and what
    its hardware did on each run. -/
structure Device (P M : Type) (Op : Nat → Type) (L World Coins : Type) where
  endpoint : World → Prover P M
  hardware : World → Coins → Hardware Op L

/-! ## What PoUB should satisfy

    Every statement fixes the hardware model 𝓗 (`feasible`: chip space,
    regenerations and tag computations within the pass's budget), the
    tie between an endpoint and the hardware that ran it (`realizes`: its
    receipt leaves the chips by the deadline), the chips and the pass's
    window on each run. -/

section
variable {Op : Nat → Type} {L World Coins : Type}
  (c : Construction P M) (p : Pass) (e : Experiment M World Coins)
  (feasible : Hardware Op L → Prop) (realizes : Prover P M → Hardware Op L → Prop)
  (chips : L → Prop) (pass : World × Coins → Std.Rco Nat)

/-- Soundness: for every device in 𝓗, the attester accepts while the
    chips received fewer bits than the credit, after the slack, on at
    most the pass's error of the runs. -/
def Sound : Prop :=
  ∀ D : Device P M Op L World Coins,
    (∀ w r, feasible (D.hardware w r) ∧ realizes (D.endpoint w) (D.hardware w r)) →
    Security.Sound (fun x : World × Coins => c.verdict (D.endpoint x.1) (e.attester x.1 x.2) = some true)
      (fun x => (D.hardware x.1 x.2).delivered chips (pass x)) p.short (p.within e.runs)

/-- Completeness: the honest prover on the world's store has hardware in
    𝓗 that is accepted, and credited, on every run. -/
def Complete (store : World → P) : Prop :=
  ∃ hw : World → Coins → Hardware Op L,
    (∀ w r, feasible (hw w r) ∧ realizes (c.honest (store w)) (hw w r)) ∧
    Security.Useful (fun x : World × Coins => c.verdict (c.honest (store x.1)) (e.attester x.1 x.2) = some true)
      (fun x => (hw x.1 x.2).delivered chips (pass x)) (fun d => ¬p.short d)
      (fun event => hits e.runs event = 0)

end

/-- Privacy: against the honest prover, the verifier's record is a
    function of the verdict alone. The openings stay with the attester. -/
def Private {World Coins : Type} {Dist : Type → Type} [Monad Dist] (c : Construction P M)
    (e : Experiment M World Coins) (store : World → P)
    (efficient : (Option Bool → Dist (Option Exchange.State)) → Prop)
    (close : Dist (Option Exchange.State) → Dist (Option Exchange.State) → Prop) : Prop :=
  Security.Private (Auditor := Unit)
    (fun _ (x : World × Coins) => pure (c.view (c.honest (store x.1)) (e.attester x.1 x.2)))
    (fun _ x => pure (c.verdict (c.honest (store x.1)) (e.attester x.1 x.2))) efficient close

end Verity.Properties.PoUB
