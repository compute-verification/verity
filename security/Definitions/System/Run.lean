module

public import Definitions.Core.Game
public import Definitions.Model.Amounts
public import Definitions.Model.Bound
public import Definitions.Model.Argument
public import Definitions.Model.Circuits
public import Definitions.Model.Witness
public import Definitions.System.Policy
public import Definitions.System.Proof
public import Definitions.System.Accounting.Compute
public import Definitions.System.Accounting.Memory
public import Definitions.System.Accounting.Network

/-!
# An accepted run is not prohibited

The security argument at the model's sets, over one run of the protocol (`Verity.Interaction`): a developer's
program plays the attester's and the verifier's game and computes a computation, everything the machines did, which
the verifier's output does not hold.

`RemoteNoTraining` is the statement of record for a deployment that runs the policy and audits of work: over one
period, at the sets of `Definitions.Model.Circuits`, with the hardware assumption the compute rate, a unit of
compute a gate and the fan-in. That the machines' declared gates are the circuit the developer declares, but for
`B` of its proof blocks (`DeclaredBut`), is a subprotocol's set, enforced with its error, as the work at each window
is; the inference blocks those proof blocks are in are charged as undeclared gates, `B c` of them. It is the
argument over the resources (`Exhausted`) at work: each window's work is a resource, its limit the compute rate,
and a training circuit needs more work outside the declared circuit than the limits leave (`TrainingNeedsWork`).

`OnsiteNoTraining` is the statement for a deployment whose auditor has devices at the datacenter: at each window a
subprotocol enforces how much the server carries across the cut that opens it and another how much is delivered to
it, and the blocks are the windows, each reading at most `k_S`, the two added. It reads no declared circuit, no
work and, of the hardware, the latencies and whatever the two subprotocols' sets need: the accounted part is the
registered inputs, and a training circuit carries more outside them, or is delivered more, than the thresholds
allow (`TrainingNeedsReads`).

`RemoteSecure` and `OnsiteSecure` are the two at the subprotocols a deployment runs, one statement for each list
`run` accepts: the proof layer (`ProofsDeclared`), the policy and PoUW (`ComputeWorkRun`) with no device at the
datacenter; PoUS (`MemoryRegisteredRun`) and the network attester on its links (`countOn`) with devices there, on
a hardware whose boundary links registration has checked the attester covers (`Covered`). Their premises are what
ties each subprotocol to the machines, and nothing else.

`SystemSecure` is the statement at any list of subprotocols (`Verity.Narrowing`), which is how a deployment states
what it runs: each subprotocol enforces its set with its error, the verifier accepts where all do, and the amounts
are any that the enforced sets together give. It is the security argument (`Verity.Guarantees.Argument`) at the
model's sets, and it names no subprotocol and no window an audit covers. `WorkSecure` is the same argument where
work is all that is accounted for, at `WorkBounded`: the hardware assumption is the compute rate alone, and the
bound on training is the unaccounted work.

`RunAccounted` and `RunSecure` are the argument with one slot for each audit, in the stronger form for a computation
`world a` that the output `a` holds, sound against every strategy (`Verity.Sound`). In `RunSecure` the developer's
strategies are the feasible ones: every output's computation is in `H`.

Each audit has a slot: its own acceptance and, at each window it covers, its clause of `𝒜`
(`HeldAtLeast`, `DeliveredAtLeast`, `DeliveredAtMost`, `WorkAtLeast`), sound with its own error. The slots are
hypotheses, so what an audit's guarantee must conclude to fill one is read off the statement. The verifier accepts
where the four audits do.

`RunAccounted`: where each audit is sound for its clause, the verifier accepts a run whose computation is outside `𝒜`
with probability at most the audits' errors added over the windows. It is what the system establishes, and it reads
no hardware and no training bound. `RunSecure` is `Secure` applied to it: at a hardware every outcome's computation
is feasible on and a training bound that holds, the same holds of a run whose computation is prohibited.

`RunSecure`'s witnesses are at the run of `Definitions.Model.Witness`, as an interaction with no message and no
coin. The honest one is the statement's completeness at that run: every audit's clause holds of the run with every
gate the declared circuit's. That a strategy each audit accepts outside its own error is accepted outside their sum
is `Slowdown.SecurityProofs.RunComplete`.
-/

@[expose] public section

namespace Slowdown.Guarantees

open Verity Slowdown.Security Slowdown.Security.Witness InferenceOnly Spot.Sampling

open scoped ENNReal

universe v

/-- **An accepted run is accounted for, outside the audits' errors.** `g` is the run's interaction, `world a` the
computation behind its outcome `a`, and the verifier accepts where each of the four audits does. The amounts `x_s a`,
`x_b a`, `y_b a` and `x_w a` are what the audits certify at the outcome `a`. Where memory's audit is sound for
`HeldAtLeast` at `x_s`, bandwidth's for `DeliveredAtLeast` at `x_b` and the count for `DeliveredAtMost` at `y_b` at
each covered window, and work's for `WorkAtLeast` at `x_w` at each missed one, with errors `δ_s`, `δ_b`, `δ_y` and
`δ_w`, the run is sound for "the computation is in `A F` at the outcome's amounts", with error
`|missed| δ_w + (n J − |missed|) (δ_s + δ_b + δ_y)`. It reads no hardware and no training bound. -/
def RunAccounted : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (g : Game α) (world : α → Computation L E)
    (F : Frame L) (x_s x_b x_w y_b : α → ℕ) (acc_s acc_b acc_y acc_w : α → Prop) (δ_s δ_b δ_y δ_w : ℝ≥0∞),
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_s (fun a => world a ∈ HeldAtLeast F i j (x_s a)) δ_s) →
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_b (fun a => world a ∈ DeliveredAtLeast F i j (x_b a)) δ_b) →
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_y (fun a => world a ∈ DeliveredAtMost F i j (y_b a)) δ_y) →
    (∀ i j, finProdFinEquiv (i, j) ∈ F.missed →
      Sound g acc_w (fun a => world a ∈ WorkAtLeast F i j (x_w a)) δ_w) →
    Sound g (fun a => acc_s a ∧ acc_b a ∧ acc_y a ∧ acc_w a)
      (fun a => A F (x_s a) (x_b a) (x_w a) (y_b a) (world a))
      (F.missed.card * δ_w + (F.n * F.cuts.J - F.missed.card : ℕ) * (δ_s + δ_b + δ_y))

/-- **An accepted run is not prohibited, outside the audits' errors**: `RunAccounted` and `Secure` together. At a
hardware `hw` the frame's servers are locations of, with every outcome's computation feasible on it, a training
bound `tb` that holds and every `Y a` at least the bound on training at the outcome's amounts (`F.BoundAtMost`), the
run is sound for "the computation is not in `B F tb sh (Y a)`", with `RunAccounted`'s error. The shared amounts
`sh` are a parameter: the statement excludes a reference training algorithm that shares at most `sh` with the
declared circuit, and no premise of it gives `sh` (`SystemSecure` takes `SharesAtMost`). -/
def RunSecure : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] {α : Type} (g : Game α) (world : α → Computation L E)
    (F : Frame L) (x_s x_b x_w y_b : α → ℕ) (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared)
    (Y : α → ℝ) (acc_s acc_b acc_y acc_w : α → Prop) (δ_s δ_b δ_y δ_w : ℝ≥0∞), F.On hw → tb.Holds →
    (∀ a, F.BoundAtMost hw (x_s a) (x_b a) (x_w a) (y_b a) tb sh (Y a)) → (∀ a, H hw (world a)) →
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_s (fun a => world a ∈ HeldAtLeast F i j (x_s a)) δ_s) →
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_b (fun a => world a ∈ DeliveredAtLeast F i j (x_b a)) δ_b) →
    (∀ i j, finProdFinEquiv (i, j) ∉ F.missed →
      Sound g acc_y (fun a => world a ∈ DeliveredAtMost F i j (y_b a)) δ_y) →
    (∀ i j, finProdFinEquiv (i, j) ∈ F.missed →
      Sound g acc_w (fun a => world a ∈ WorkAtLeast F i j (x_w a)) δ_w) →
    Sound g (fun a => acc_s a ∧ acc_b a ∧ acc_y a ∧ acc_w a) (fun a => ¬ B F tb sh (Y a) (world a))
      (F.missed.card * δ_w + (F.n * F.cuts.J - F.missed.card : ℕ) * (δ_s + δ_b + δ_y))

/-- **A run every subprotocol accepts is not prohibited, outside their errors added**: the security argument
(`Verity.Guarantees.Argument`) at the model's sets. `I` is the run, and `ps` the subprotocols a deployment runs,
each enforcing its set with its error (`Narrowing.Enforces`); the verifier accepts where all do (`Narrowing.all`).
The amounts `x_s a`, `x_b a`, `x_w a` and `y_b a` and the shared amounts `sh` are any the enforced sets together
give: at each output, a computation feasible on `hw` in every subprotocol's set is in `A F` at the amounts and in
`SharesAtMost F tb sh`. Then at a hardware `hw` the frame's servers are locations of, a training bound `tb` that
holds and every `Y a` at least the bound on training at the output's amounts (`F.BoundAtMost`), for every program
the verifier accepts while the program's computation is feasible on `hw` and in `Prohibited F tb (Y a)` with
probability at most the subprotocols' errors added. A subprotocol a deployment does not run is not in the list, and
the amount it would establish is zero. -/
def SystemSecure : Prop :=
  ∀ {L E : Type*} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (ps : List (Narrowing α (Computation L E))) (F : Frame L) (x_s x_b x_w y_b : α → ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : α → ℝ), F.On hw → tb.Holds →
    (∀ a, F.BoundAtMost hw (x_s a) (x_b a) (x_w a) (y_b a) tb sh (Y a)) →
    (∀ p ∈ ps, p.Enforces I) →
    (∀ a, ∀ M ∈ (Narrowing.all ps).enforced a, M ∈ H hw →
      M ∈ A F (x_s a) (x_b a) (x_w a) (y_b a) ∧ M ∈ SharesAtMost F tb sh) →
    ∀ P, Sound (I.run P) (Narrowing.all ps).verdict
      (fun a => I.circuit P a ∈ H hw → I.circuit P a ∉ Prohibited F tb (Y a)) (Narrowing.all ps).error

/-- **With no memory audit and no attester**: the security argument at `WorkBounded`, at a frame whose every window
the memory and bandwidth audits miss, which is a deployment whose auditor has no device at the datacenter. The
subprotocols' enforced sets give work at each window (`WorkAtLeast` at `x_w a i j`, zero at a window no accepted
verdict covers) and the shared amounts, and the count `Y a` is at least the unaccounted work over the frame's
windows. The hardware assumption is the compute rate alone (`WorkWithin hw`): the statement reads nothing of
latency, of memory, of the links or of a count, and the training bound need not hold. -/
def WorkSecure : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (ps : List (Narrowing α (Computation L E))) (F : Frame L) (x_w : α → Fin F.n → Fin F.cuts.J → ℕ)
    (hw : ResourceAccounting.Hardware L E) (tb : Training) (sh : Shared) (Y : α → ℝ), F.On hw →
    F.missed = Finset.univ → (∀ a, (F.unaccountedWork hw Finset.univ (x_w a) sh : ℝ) ≤ Y a) →
    (∀ p ∈ ps, p.Enforces I) →
    (∀ a, ∀ M ∈ (Narrowing.all ps).enforced a, M ∈ WorkWithin hw →
      (∀ i j, M ∈ WorkAtLeast F i j (x_w a i j)) ∧ M ∈ SharesAtMost F tb sh) →
    ∀ P, Sound (I.run P) (Narrowing.all ps).verdict
      (fun a => I.circuit P a ∈ WorkWithin hw → I.circuit P a ∉ Prohibited F tb (Y a)) (Narrowing.all ps).error

/-- **With the policy and an audit of work at each window, an accepted run is no training circuit**: the security
argument at a deployment whose auditor has no device at the datacenter, over one period, the frame `F`. The
verifier checks the policy on the circuit `declared a` the developer declares: its inference blocks are at most `n`
and a `(c, k)`-partition. A subprotocol `proofs` enforces that the computation's declared gates are that circuit,
computed as it has them but for `B` of its proof blocks (`DeclaredBut`); and at each window `(i, j)` an audit
`audit i j` enforces that the declared gates do at least `amount i j a` work, an amount read off the output, which
the verifier compares with the threshold `x_w i j`. A window with no audit has the audit that accepts every output
with no error, and the amount and the threshold zero. Where each of them enforces its set, and `Y` is at least
`macBound` at the undeclared gates the work leaves and `B c` more, for every program the verifier accepts while the
program's circuit is within the compute rate of `hw`, every computed gate using at least one unit and reading at
most `f` gates, and is a `(k, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most their
errors added. -/
def RemoteNoTraining : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
    (declared : α → RegisteredCircuit) (proofs : Narrowing α (Computation L E))
    (audit : Fin F.n → Fin F.cuts.J → Narrowing α (Computation L E)) (amount : Fin F.n → Fin F.cuts.J → α → ℕ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    proofs.Enforces I → (∀ a, proofs.enforced a ⊆ DeclaredBut F (declared a) B) →
    (∀ i j, (audit i j).Enforces I) → (∀ i j a, (audit i j).enforced a ⊆ WorkAtLeast F i j (amount i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => (proofs.verdict a ∧ (declared a).n ≤ n ∧ (declared a).𝓘.IsCK (declared a) c k) ∧
        ∀ i j, (audit i j).verdict a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit P a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit P a ∉ TrainingCircuit F k ω q b o Y) (proofs.error + ∑ i, ∑ j, (audit i j).error)

/-- **With what a server carries in and what is delivered to it accounted for at each window, an accepted run is no
training circuit**: the security argument at a deployment whose auditor has devices at the datacenter. `H` is the
feasible computations, within the latencies of `hw` with every gate holding one bit. At each window `(i, j)` a
subprotocol `memory i j` enforces a set whose feasible computations carry at most `kept i j a` bits outside the
registered inputs across the cut that opens the window, and `network i j` one whose feasible computations are
delivered at most `count i j a` bits outside them in the window, amounts read off the output, which the verifier
compares with the thresholds `s` and `y`. Where each of them enforces its set, and `Y` is at least `macBound` at
the frame's `n J` windows as blocks, each reading at most `k_S = s + y`, for every program the verifier accepts
while the program's circuit is feasible and is a `(k_S, q, ω, b)`-training circuit of more than `Y` MACs, with
probability at most their errors added. -/
def OnsiteNoTraining : Prop :=
  ∀ {L E : Type*} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (H : Set (Computation L E)) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin F.n → Fin F.cuts.J → Narrowing α (Computation L E))
    (kept count : Fin F.n → Fin F.cuts.J → α → ℕ),
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y → H ⊆ Causal hw ∩ Boolean →
    (∀ i j, (memory i j).Enforces I) →
    (∀ i j a, H ∩ (memory i j).enforced a ⊆ CarriedAtMost F i j (kept i j a)) →
    (∀ i j, (network i j).Enforces I) →
    (∀ i j a, H ∩ (network i j).enforced a ⊆
      (F.delivered i j).OutsideAtMost Computation.registered (count i j a)) →
    ∀ P, Sound (I.run P)
      (fun a => ∀ i j, ((memory i j).verdict a ∧ kept i j a ≤ s) ∧ (network i j).verdict a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ H → I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, ((memory i j).error + (network i j).error))

/-- **The remote deployment: an accepted run is no training circuit.** The subprotocols are the proof layer, the
policy and PoUW, and the statement is `RemoteNoTraining` at them. The registered circuit `d` is public. The proof
layer is the sampled audit of `d`'s proof blocks under the design `D`, knowledge sound and binding with errors
`εks` and `εbind`, where what it commits is what the machines computed (`CommittedComputed`); the policy's check is
that `d`'s inference blocks are at most `n` and a `(c, k)`-partition; and at each window `(i, j)` the run is
audited for work (`ComputeAudited`) with verdict `work i j`, amount `amount i j` and error `ε i j`. For every
program the verifier accepts, the amounts at least the thresholds `x_w`, while the program's circuit is within the
compute rate of `hw`, every computed gate using at least one unit and reading at most `f` gates, and is a
`(k, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most
`miss(B + 1) + εks + εbind + ∑ ε i j`. -/
def RemoteSecure : Prop :=
  ∀ {L : Type*} {E : Type} [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E)) (F : Frame L)
    (hw : ResourceAccounting.Hardware L E) (d : RegisteredCircuit) (D : SamplingDesign (Fin d.m)) (Reg : Type)
    (session : Finset (Fin d.m) → Reg → Game Bool) (A : Spot.Sampling.ExtractionAnalysis D Reg session)
    (view : α → Bool × Finset (Fin d.m)) (c k n f ω B : ℕ) (x_w : Fin F.n → Fin F.cuts.J → ℕ) (q b o Y : ℝ)
    (εks εbind : ℝ≥0∞) (work : Fin F.n → Fin F.cuts.J → α → Prop) (amount : Fin F.n → Fin F.cuts.J → α → ℕ)
    (ε : Fin F.n → Fin F.cuts.J → ℝ),
    F.On hw → 0 < ω → 0 < q → 0 < b → 0 ≤ o →
    macBound n k ω q b o (unaccountedMacs n k f (F.undeclaredWork hw x_w + B * c) ω q b) ≤ Y →
    A.KnowledgeSound (fun _ _ => εks) → A.BindSound (fun _ _ => εbind) → CommittedComputed I F d A view →
    (∀ i j, ComputeAudited I F i j (work i j) (amount i j) (ε i j)) →
    ∀ P, Sound (I.run P)
      (fun a => ((view a).1 = true ∧ d.n ≤ n ∧ d.𝓘.IsCK d c k) ∧ ∀ i j, work i j a ∧ x_w i j ≤ amount i j a)
      (fun a => I.circuit P a ∈ WorkWithin hw ∩ Priced ∩ FanInAtMost f →
        I.circuit P a ∉ TrainingCircuit F k ω q b o Y)
      (D.miss (B + 1) + εks + εbind + ∑ i, ∑ j, ENNReal.ofReal (ε i j))

/-- **The on-site deployment: an accepted run is no training circuit.** The subprotocols are PoUS and the network
attester at each window, on a hardware registration has checked, and the statement is `OnsiteNoTraining` at them.
The frame's servers are locations of `hw`, and every link across a server's boundary has an end at an attester's
leaf, one of `cert` (`Covered`): the two facts of the Site the statement reads. At each window `(i, j)` the run's
registered inputs are audited for capacity (`RegisteredAudited`) with verdict `memory i j`, amount `held i j` and
error `ε i j`, and the attester enforces its record `count i j` of what its links delivered, with error `δ i j`
(`countOn`). What the server's memory leaves beside the registered inputs held is what it carries outside them
(`MemoryAccounted`), and what the attester's links delivered is what entered (`CoveredCount`). For every program
the verifier accepts, each window's memory less the amount held at most `s` and each count at most `y`, while the
program's circuit is within the latencies, the memory and the links of `hw`, every gate holding one bit, and is a
`(s + y, q, ω, b)`-training circuit of more than `Y` MACs, with probability at most `∑ (ε i j + δ i j)`. The remote
deployment's subprotocols run on site too, and `RemoteSecure` holds of it. -/
def OnsiteSecure : Prop :=
  ∀ {L : Type*} {E : Type} [Fintype E] [DecidableEq L] {α : Type} (I : Interaction.{_, v} α (Computation L E))
    (F : Frame L) (hw : ResourceAccounting.Hardware L E) (cert : Finset L) (ω s y : ℕ) (q b o Y : ℝ)
    (memory network : Fin F.n → Fin F.cuts.J → α → Prop) (held count : Fin F.n → Fin F.cuts.J → α → ℕ)
    (ε : Fin F.n → Fin F.cuts.J → ℝ) (δ : Fin F.n → Fin F.cuts.J → ℝ≥0∞),
    F.On hw → (∀ i, ResourceAccounting.Covered hw.ends hw.β cert (F.server i)) →
    0 < ω → 0 < q → 0 < b → 0 ≤ o → macBound (F.n * F.cuts.J) (s + y) ω q b o 0 ≤ Y →
    (∀ i j, RegisteredAudited I F i j (memory i j) (held i j) (ε i j)) →
    (∀ i j, (countOn F i j hw cert (network i j) (count i j) (δ i j)).Enforces I) →
    ∀ P, Sound (I.run P)
      (fun a => ∀ i j, (memory i j a ∧ hw.M (F.server i) - held i j a ≤ s) ∧ network i j a ∧ count i j a ≤ y)
      (fun a => I.circuit P a ∈ Causal hw ∩ Boolean ∩ HeldWithin hw ∩ DeliveredWithin hw →
        I.circuit P a ∉ TrainingCircuit F (s + y) ω q b o Y)
      (∑ i, ∑ j, (ENNReal.ofReal (ε i j) + δ i j))

/-- The run with no message and no coin: one outcome. -/
abbrev still : Game Unit := .ret ()

/-- **`RunSecure`'s premises hold together** at the run with every gate the declared circuit's, on the hardware of
one unit of work a tick, one bit of memory and one bit a tick of link, with the window covered and every audit
accepting: the run is a run (`Faithful`, `Holding`), its server a location of the hardware, the fit bound holds
and its count `0`, the computation is feasible, and each covered window's three clauses hold with no error. -/
def RunSecure_honest : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧ fitted.Holds ∧
    (∀ _ : Unit, (frame ∅).BoundAtMost (hw 1 1 1) 1 1 1 1 fitted apart 0) ∧
    (∀ _ : Unit, H (hw 1 1 1) served) ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ HeldAtLeast (frame ∅) i j 1) 0) ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ DeliveredAtLeast (frame ∅) i j 1) 0) ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ DeliveredAtMost (frame ∅) i j 1) 0)

/-- **`RunSecure` without the audits**: at the run with no gate the declared circuit's, feasible and at the fit
bound `0` of audits that account for everything, memory's audit is not sound for its clause at any error below 1,
and the verifier accepts a prohibited computation with probability 1. -/
def RunSecure_nontrivial : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧ (frame ∅).On (hw 1 1 1) ∧ fitted.Holds ∧
    (∀ _ : Unit, (frame ∅).BoundAtMost (hw 1 1 1) 1 1 1 1 fitted apart 0) ∧
    (∀ _ : Unit, H (hw 1 1 1) trained) ∧
    (∀ δ : ℝ≥0∞, δ < 1 → ∀ i j,
      ¬ Sound still (fun _ => True) (fun _ => trained ∈ HeldAtLeast (frame ∅) i j 1) δ) ∧
    ∀ δ : ℝ≥0∞, δ < 1 → ¬ Sound still (fun _ => True) (fun _ => ¬ B (frame ∅) fitted apart 0 trained) δ

/-- **`RunAccounted`'s premises hold together** at the run with every gate the declared circuit's, with the window
covered and every audit accepting: the run is a run (`Faithful`, `Holding`) and each covered window's three clauses
hold with no error. -/
def RunAccounted_honest : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ HeldAtLeast (frame ∅) i j 1) 0) ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ DeliveredAtLeast (frame ∅) i j 1) 0) ∧
    (∀ i j, finProdFinEquiv (i, j) ∉ (frame ∅).missed →
      Sound still (fun _ => True) (fun _ => served ∈ DeliveredAtMost (frame ∅) i j 1) 0)

/-- **`RunAccounted` without the audits**: at the run with no gate the declared circuit's, memory's audit is not
sound for its clause at any error below 1, and the verifier accepts a computation the audits' amounts don't account
for with probability 1. -/
def RunAccounted_nontrivial : Prop :=
  run.Faithful actual.val ∧ run.Holding actual.held ∧
    (∀ δ : ℝ≥0∞, δ < 1 → ∀ i j,
      ¬ Sound still (fun _ => True) (fun _ => trained ∈ HeldAtLeast (frame ∅) i j 1) δ) ∧
    ∀ δ : ℝ≥0∞, δ < 1 → ¬ Sound still (fun _ => True) (fun _ => A (frame ∅) 1 1 1 1 trained) δ

end Slowdown.Guarantees
