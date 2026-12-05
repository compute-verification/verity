module

public import Definitions.System.Accounting.Audit
public import Definitions.System.Accounting.Compute
public import Definitions.System.Accounting.Memory
public import Definitions.System.Accounting.Network
public import Definitions.System.Accounting.Wipe
public import Definitions.System.Policy
public import Definitions.System.Proof
public import Definitions.System.Registration
public import Definitions.System.Run
public import Definitions.System.Verdict

/-!
# The system (trusted)

What the subprotocols establish, each in the one form (`Verity.Narrowing`): a verdict, the set it enforces at each
output, and an error, with the statement that it enforces that set (`Narrowing.Enforces`). The files here change
with a subprotocol and with nothing of the hardware or of machine learning; the bound on training that the amounts
give is `Definitions.Model`'s.

* `Accounting.Audit`: an audited run, the joint audit of compute, bandwidth and capacity with what the machines did
  at each value of its coins, and each audit as a subprotocol on those coins. An audit of an audited run is a
  subprotocol of a run with messages where the run against each program is one (`AuditOver`).
* `Accounting.Compute`: work (`WorkAtLeast`), from the compute audit; PoUW's certificate and error.
* `Accounting.Memory`: bits held (`HeldAtLeast`), from the capacity audit, the registered inputs held
  (`RegisteredHeldAtLeast`) where the capacity account's gates are registered inputs, and bits delivered
  (`DeliveredAtLeast`), from the bandwidth audit; PoUB's certificate and error.
* `Accounting.Wipe`: what a server carries across the wipe (`CarriedAtMost`), from the wipe game's bound and the
  premise that the wipe is at the machines (`WipeAtMachine`).
* `Accounting.Network`: bits that entered (`DeliveredAtMost`), from an attester's count or, with no attester, at
  the links' capacity.
* `Policy`: the policy's check of the circuit the developer declares, with no error, and the set that ties that
  circuit to the computation (`DeclaredBut`: computed as declared but for `B` proof blocks); the two give the
  model's inference blocks but for `B c` gates (`PolicyInference`).
* `Proof`: the proof layer, the sampled audit of the declared circuit's proof blocks, enforces `DeclaredBut`
  (`ProofsDeclared`), from the sampling layer's theorem and the premise that what the audit commits is what the
  machines computed (`CommittedComputed`); behind a verdict that stands for the audit's, an outer proof's or the ZK
  server's release, it enforces the same (`ReleaseDeclared`).
* `Registration`: registration's check of the log enforces, with no error, that what enters the developer's
  hardware enters on a link with an end at an auditor's device (`RegistrationEnters`); a log that passes the check
  on site has such a device on every link across the developer's boundary (`RegistrationCovered`).
* `Run`: a run every subprotocol accepts is no training circuit, outside their errors added, at the policy with an
  audit of work at each window (`RemoteNoTraining`) and at what each server carries in with the count at each
  window (`OnsiteNoTraining`), and the two at the subprotocols each deployment runs (`RemoteSecure`,
  `OnsiteSecure`, and `OnsiteWipeSecure` at the wipe).
* `Verdict`: the deployment's compiled verifier, one check of everything the developer sent, as one narrowing: where
  it is sound in its game for its subprotocols' claims, and the claims are about what the machines computed
  (`ClaimsComputed`), it enforces the circuits in every subprotocol's set (`VerdictEnforces`).

An application is a choice of public parameters: the subprotocols it runs with theirs, a hardware and the training
circuits' parameters. It reads its bound and its error off `RemoteSecure` or `OnsiteSecure`, and no statement here
is about one application.
-/
