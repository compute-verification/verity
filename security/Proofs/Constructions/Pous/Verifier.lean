import PousVerifier.RunProtocol
import Properties.Pous.EndToEndAt
import Proofs.Properties.Pous

/-!
# PoUS: the real verifier

`verify` is the deployed compiled check, unchanged: `RunProtocol.check` under S1's LMS (`SCHEMES`), the check onsite
Verity runs on PoUS's case (`RunProtocol.protocol`, `verity/pous/p2/v4/run`). Its parameters are the auditor's point,
designated session id and trusted memory-challenger keys; its commitment is setup's public outputs; its evidence is
the challenger's row-digest table, the signed session, and setup's commitment and `C*`. It accepts exactly when
setup accepts `C*` and publishes the commitment, and the composed check accepts the session
(`verify_iff`); it then publishes `certify` of the point.

The decoder tie is `DecodeIsModel` (`PousVerifier.Properties`): the code's per-block decoder `P2.decodeValue` is the
ring model's `decBlock` at the identity labeling. It is stated in the deployed tree, open there, and imported here.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open PousVerifier MemoryAttester

/-- **The verifier**: PoUS's compiled check under S1's LMS. -/
abbrev verify : RunProtocol.Params → SetupProtocol.Public → RunProtocol.Evidence →
    Core.Outcome RunProtocol.Public Run.Point :=
  RunProtocol.check SCHEMES

theorem verify_eq : verify = RunProtocol.protocol.check := rfl

/-- **`verify` accepts exactly the runs the deployed checks accept** (`Pous.EndToEnd.AcceptedAt`: setup accepts `C*`
and publishes `pub`, and the composed check accepts the session), and publishes `certify` of the point. -/
theorem verify_iff (p : RunProtocol.Params) (pub : SetupProtocol.Public) (e : RunProtocol.Evidence)
    (out : RunProtocol.Public) (prof : Run.Point) :
    verify p pub e = .accept out prof ↔
      _root_.Pous.EndToEnd.AcceptedAt p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests
          e.session p.sessionId ∧ out = RunProtocol.certify p.point ∧ prof = p.point := by
  show RunProtocol.check SCHEMES p pub e = _ ↔ _
  unfold RunProtocol.check _root_.Pous.EndToEnd.AcceptedAt
  rw [← RunProtocol.accepts_iff]
  cases RunProtocol.accepts SCHEMES p.point p.trusted.toList e.setup.commitment e.setup.store pub e.digests e.session
    p.sessionId with
  | ok u => cases u; simp [eq_comm]
  | error r => simp

/-- The decoder tie, the deployed tree's statement (open). -/
abbrev DecodeIsModel : Prop := PousVerifier.Properties.DecodeIsModel

end Verity.Constructions.Pous
