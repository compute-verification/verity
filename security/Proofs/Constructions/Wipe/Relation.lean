import MemoryAttester.WipeSpec
import Properties.Pous.WipeSigned

/-!
# The wipe: what an accepted run establishes

`View` is what the verifier holds when it decides, parsed. The relation is over it and a model `dev` of the memory
attesters: the deployed tree's `SignedWipeParty`, the sessions the holder of each key ran.
-/

set_option autoImplicit false

namespace Verity.Constructions.Wipe

open MemoryAttester MemoryAttester.Properties

/-- What the verifier holds at the last round, parsed: the session id it sent, the evidence the prover relayed, and the
attester's commitment to its coins and openings of them. -/
structure View where
  session : ByteArray
  evidence : WipeProtocol.Evidence
  coins : CoinCommitment
  openings : Array CoinOpening

/-- **The coins open**: the attester committed to `k` reads of the wipe's labels in this session, and opened reads
`0, 1, …`, one for each of the `reads` the signed session records. -/
def Opened (w : StreamedWipe.Params) (v : View) (reads : ℕ) : Prop :=
  v.coins.session = v.session ∧ v.coins.blocks = w.labels ∧ v.coins.k = w.k ∧ v.openings.size = reads ∧
    ∀ j (h : j < v.openings.size), v.openings[j].j = j ∧ Flock.SessionCoins.verify v.session v.coins.root v.coins.key
      w.labels w.k j v.openings[j].index v.openings[j].salt v.openings[j].path = true

/-- **The attester ran it**: the holder of the session's key ran the wipe `c` itself, recorded what `s` says, and every
one of its `k` reads was answered with its label, within the deadline on the attester's clock, after the fill
(`WipeRun.Accepted`). -/
def Ran (dev : SignedWipeParty) (c : StreamedWipe.Commitment) (s : StreamedWipe.Signed) : Prop :=
  ∃ r ∈ dev.wipes s.publicKey, r.commitment = c ∧ r.startMark = s.startMark ∧ r.fillStartNs = s.fillStartNs ∧
    r.fillEndNs = s.fillEndNs ∧ r.recorded.batches = s.batches ∧ r.Accepted

/-- **The relation**: the evidence is a session `s` of the verifier's own wipe and session id, under a key it trusts, the
coins open, and the attester ran it. -/
def Relation (dev : SignedWipeParty) (pp : WipeSpec.Params) (v : View) (s : StreamedWipe.Signed) : Prop :=
  v.evidence.signed = some s ∧ s.publicKey ∈ pp.trusted ∧ s.commitment = WipeSpec.commitment pp v.session ∧
    Opened pp.wipe v s.batches.size ∧ Ran dev (WipeSpec.commitment pp v.session) s

/-- **A break of the run's own data**, one of two explicit witnesses: two different strings the run hashes with one SHA-512
digest, or a signature under a trusted key on a message `dev` never signed. -/
def Break (dev : SignedWipeParty) (pp : WipeSpec.Params) (s : StreamedWipe.Signed) : Prop :=
  WipeBreak SCHEMES pp.trusted.toList s dev

end Verity.Constructions.Wipe
