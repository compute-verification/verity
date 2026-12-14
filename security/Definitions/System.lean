module

public import Definitions.System.Run
public import Definitions.System.Run.Verdict
public import Definitions.System.Proof.Spot
public import Definitions.System.Proof.Recursion
public import Definitions.System.Accounting.Audit
public import Definitions.System.Accounting.Network.Count
public import Definitions.System.Accounting.Network.Coverage
public import Definitions.System.Accounting.Compute.Pouw
public import Definitions.System.Accounting.Memory.Pous
public import Definitions.System.Accounting.Memory.Poub
public import Definitions.System.Accounting.Memory.Wipe
public import Definitions.System.Policy.InferenceOnly
public import Definitions.System.Registration

/-!
# The system (trusted)

What the subprotocols establish, each one layer (`Verity.Layer`): a verdict, its set at each output and an error,
with the statement that the protocol is sound for the set (`Layer.Enforces`) or that the layer is sound on those
beneath it (`Layer.SoundOver`). The files are laid out
as the protocols are under `verity/protocols/`, and change with a subprotocol and with nothing of the hardware or of
machine learning; the bound on training that the amounts give is `Definitions.Model`'s.

* `Run`: the two configurations, each a value of the public parameters (`Verity.Parameters`): `remote`, the proof
  layer, the policy and an audit of work at each window, and `onsite`, the attesters' coverage, a subprotocol of
  memory and the count of the network attester, a party of the run, at each window. Each statement is the one
  statement (`Parameters.Secure`) at one of them: `RemoteSecure`, `OnsiteSecure`, and `OnsiteWipeSecure` at the wipe;
  `RemoteRegisteredSecure` is the first of the prover who registers the declared circuit.
  * `Run.Verdict`: a configuration's compiled verifier, one check of everything the developer sent, as one
    layer: where it is sound in its game for its subprotocols' claims, and the claims are about what the
    machines computed (`ClaimsComputed`), it enforces the circuits in every subprotocol's set (`VerdictEnforces`).
    Alone it is a configuration (`Parameters.ofClaims`).
* `Proof`, the proof layer:
  * `Proof.Spot`: the sampled audit of the declared circuit's proof blocks enforces the set that ties that circuit
    to the computation (`DeclaredBut`: computed as declared but for `B` proof blocks; `ProofsDeclared`), from the
    sampling layer's theorem and the premise that what the audit commits is what the machines computed
    (`CommittedComputed`).
  * `Proof.Recursion`: behind a verdict that stands for the audit's, an outer proof's or the outer prover's release,
    it enforces the same (`ReleaseDeclared`). That the verdict stands for the audit's is a premise
    (`ReleaseStands`), which no theorem gives.
* `Accounting`, the accounting layer:
  * `Accounting.Audit`: an audited run, the joint audit of compute, bandwidth and capacity with what the machines
    did at each value of its coins, and each audit as a subprotocol on those coins. An audit of an audited run is a
    subprotocol of a run with messages where the run against each program is one (`AuditOver`). PoUS's
    statements are at it.
  * `Accounting.Network.Count`: bits that entered (`DeliveredAtMost`), from an attester's count or, with no
    attester, at the links' capacity.
  * `Accounting.Network.Coverage`: the check of where the auditor's devices sit enforces, with no error, that what
    enters the developer's hardware enters on a link with an end at an auditor's device (`CoverageEnters`); a
    hardware description that passes the check on site has such a device on every link across the developer's
    boundary (`HardwareCovered`).
  * `Accounting.Compute.Pouw`: work (`WorkAtLeast`) at Pearl-C's certificate, with Pearl-C's error
    (`PouwWorkRun`), from Pearl-C's guarantee in its own game and the premise that what Pearl-C charges the
    declared gates did (`PearlCAudited`).
  * `Accounting.Memory.Pous`: bits held (`HeldAtLeast`), from the capacity audit, and the registered inputs held
    (`RegisteredHeldAtLeast`) where the capacity account's gates are registered inputs.
  * `Accounting.Memory.Poub`: bits of the registered inputs delivered (`RegisteredDeliveredAtLeast`) at PoUB's
    certificate, with PoUB's error (`PoubDeliveredRun`), from PoUB's guarantee in its own game and the premise that
    the links deliver what its device takes in (`PoubAudited`).
  * `Accounting.Memory.Wipe`: what a server carries across the wipe (`CarriedAtMost`), from the wipe game's bound
    and the premise that the wipe is at the machines (`WipeAtMachine`).
* `Policy.InferenceOnly`: the policy, a layer with no rounds on the proof layer (`policy`): its check of the
  circuit the developer declares gives, with `DeclaredBut`, the model's inference blocks but for `B c` gates
  (`PolicyInference`), so it is sound on the proof layer with no error (`PolicySound`).
* `Registration`, which is no layer: θ, with the declared circuit, is the prover's first message, sent before any
  coin (`Interaction.registerFirst`), so what the protocol is sound for at every registration that passes the
  check, it is sound for of the prover who chooses the registration (`RegisteredFirst`).

An application is a choice of public parameters: the subprotocols it runs with theirs, a hardware and the training
circuits' parameters. It reads its bound and its error off `RemoteSecure` or `OnsiteSecure`, and no statement here
is about one application.
-/
