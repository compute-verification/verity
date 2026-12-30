module

public import Proofs.Properties.Pous.RunAt

/-!
# PoUS: what an accepted run establishes

The relation, read off `Pous.EndToEnd.RunCertifiesAt`'s conclusion and split in two: the part the executable
establishes outright (`Setup`), and the part it establishes up to a break of the run's own data (`Answered`, else
`Break`). Every conjunct is a deployed definition; nothing is restated.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUS

open _root_.Pous.EndToEnd PousVerifier PousVerifier.Properties MemoryAttester MemoryAttester.Properties

/-- **Setup, outright**: `C*` decodes, under the server's salt, to a payload whose commitment is the server's (P2's
decoder, `Decodes`); setup published `C*`'s Merkle root, commitment, salt and block count; the session audits that
setup at the point `pt` (its blocks, `k` rounds, the deadline, the block width, bound to the root) under the
designated id `sid`, signed under a key of the verifier's own list `trusted`. -/
def Setup (pt : Run.Point) (trusted : List ByteArray) (c : SetupProtocol.Commitment) (C : Array (Array ByteArray))
    (pub : SetupProtocol.Public) (r : Run.ChallengePhaseRecord) (sid : ByteArray) : Prop :=
  DecodesToCommitment pt.params c C ∧ Published pt.params c C pub ∧ AuditsSetupAt pt pub r.commitment ∧
    r.commitment.session = sid ∧ r.signed.publicKey ∈ trusted

/-- **The answers**: the holder of the session's key ran, on the memory attester `dev`, a session with the signed
commitment in which each of the `k` recorded answers is the challenged block of `C*` and arrived within the deadline on
the challenger's own clock (`AnsweredOnTime`). -/
def Answered (dev : Challengers) (r : Run.ChallengePhaseRecord) (C : Array (Array ByteArray)) : Prop :=
  ∃ run ∈ dev.sessions r.signed.publicKey, run.commitment = r.commitment ∧ AnsweredOnTime run C

/-- **A break of the run's own data**: two distinct strings the session, `C*` or the two Merkle trees hash with one
SHA-512 digest, or an LMS signature under a trusted key on a session message `dev` never signed (`RunBreak`,
`TableBreakAt`). Each witness is a finite object the run's data contains. -/
def Break (pt : Run.Point) (trusted : List ByteArray) (pub : SetupProtocol.Public) (digests : ByteArray)
    (r : Run.ChallengePhaseRecord) (dev : Challengers) (C : Array (Array ByteArray)) : Prop :=
  RunBreak trusted r.signed dev C ∨ TableBreakAt pt.params pub digests C

/-- **The relation**: setup decoded to the committed payload and published its root, and the recorded answers are the
challenged blocks, on time. -/
def Relation (pt : Run.Point) (trusted : List ByteArray) (c : SetupProtocol.Commitment) (C : Array (Array ByteArray))
    (pub : SetupProtocol.Public) (r : Run.ChallengePhaseRecord) (sid : ByteArray) (dev : Challengers) : Prop :=
  Setup pt trusted c C pub r sid ∧ Answered dev r C

/-- `RunCertifiesAt` is this file's split of the relation, word for word. -/
theorem runCertifiesAt_iff : RunCertifiesAt ↔
    ∀ (pt : Run.Point) (trusted : List ByteArray) (c : SetupProtocol.Commitment) (C : Array (Array ByteArray))
      (pub : SetupProtocol.Public) (digests : ByteArray) (r : Run.ChallengePhaseRecord) (sid : ByteArray)
      (dev : Challengers), AcceptedAt pt trusted c C pub digests r sid →
        Setup pt trusted c C pub r sid ∧ (Answered dev r C ∨ Break pt trusted pub digests r dev C) := by
  refine forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ =>
    forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ => forall_congr' fun _ =>
    forall_congr' fun _ => imp_congr_right fun _ => ?_
  simp only [Setup, Answered, Break, and_assoc]

end Verity.Constructions.PoUS
