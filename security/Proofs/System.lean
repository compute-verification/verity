module

public import Proofs.System.Run
public import Proofs.System.Run.Verdict
public import Proofs.System.Run.Witness
public import Proofs.System.Proof.Spot
public import Proofs.System.Proof.Recursion
public import Proofs.System.Proof.Flock
public import Proofs.System.Accounting.Audit
public import Proofs.System.Accounting.Slots
public import Proofs.System.Accounting.Network.Count
public import Proofs.System.Accounting.Network.Coverage
public import Proofs.System.Accounting.Compute.Pouw
public import Proofs.System.Accounting.Memory.Pous
public import Proofs.System.Accounting.Memory.Poub
public import Proofs.System.Accounting.Memory.Wipe
public import Proofs.System.Policy.InferenceOnly
public import Proofs.System.Registration

/-!
# The system: proofs

The proofs of the statements of `Definitions.System`, a file for each of its files, the audits' slots
(`Accounting.Slots`), the proof layer at Flock's session (`Proof.Flock`) and the deployments' witnesses
(`Run.Witness`).
-/
