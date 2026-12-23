import Proofs.Constructions.Core
import Proofs.Constructions.Pous.Witness

/-!
# PoUS's setup check

`SetupProtocol.check` (`verity/pous/p2/v4/setup`) reads P2's parameters `q`, the server's commitment to `W` with the
verifier's salt `c`, and `C*`; on accept it publishes `⟨q.blocks, c.w, root, c.salt⟩`, `root` the Merkle root of
`C*`'s leaves. No configuration runs it alone: onsite's list runs it inside the run check, as its tie
(`RunProtocol.tie`), so every accept of `verify` holds one of its accepts (`verify_setup`).

* `setup_accepts_iff`: an accept is valid parameters and `Setup.verifierKeyFromEncoding`'s key, published.
* `setup_sound`, **unconditional**: an accept establishes `SetupRelation`, `C*` decoding to the committed payload and its
  root published (the deployed `acceptsDecodes`, `publishesRoot`).
* `relation_setup`: the run check's `Relation` gives `SetupRelation`; `setup_not_run`: not conversely, at the certified
  store, whose setup holds while no session audits it under an empty key list.
* `setup_complete`, from the open `AcceptsComplete`; `setup_certified`, an accept of the certified store under
  `PrimeP16448`, or a collision.
* `Core.setup_sound_of_run`: `setup_sound` for an accepted run of Core's period with this check as an accounting child.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period PousVerifier PousVerifier.Properties MemoryAttester
  MemoryAttester.Properties
open Pous.Period.SecurityProofs (certifiedAudit certifiedPublic certifiedCommitment certifiedStore certifiedSalt
  PlayCollision certified_setup_accepts)

/-- **The setup's relation**: `C*` decodes, under the server's salt, to a payload whose commitment is the server's, and
`pub` is its root, the commitment, the salt and the block count. -/
def SetupRelation (q : P2.Params) (c : SetupProtocol.Commitment) (C : Array (Array ByteArray))
    (pub : SetupProtocol.Public) : Prop :=
  DecodesToCommitment q c C ∧ Published q c C pub

/-- **An accept of the setup check** is valid parameters and the key `verifierKeyFromEncoding` builds, published. -/
theorem setup_accepts_iff (q : P2.Params) (c : SetupProtocol.Commitment) (C : Array (Array ByteArray))
    (pub : SetupProtocol.Public) (u : Unit) :
    SetupProtocol.check q c C = .accept pub u ↔
      (∃ q', q.validate = .ok q') ∧ ∃ vk, Setup.verifierKeyFromEncoding q c.w c.salt C = .ok vk ∧
        pub = ⟨q.blocks, c.w, vk.root, c.salt⟩ := by
  unfold SetupProtocol.check
  cases q.validate with
  | error m => simp
  | ok q' =>
    cases Setup.verifierKeyFromEncoding q c.w c.salt C with
    | error r => simp
    | ok vk => cases u; simp [eq_comm]

/-- **The setup check is sound**: an accept establishes `SetupRelation`. No assumption. -/
theorem setup_sound {q : P2.Params} {c : SetupProtocol.Commitment} {C : Array (Array ByteArray)}
    {pub : SetupProtocol.Public} {u : Unit} (h : SetupProtocol.check q c C = .accept pub u) :
    SetupRelation q c C pub :=
  ⟨SecurityProofs.acceptsDecodes q c C ⟨pub, u, h⟩, SecurityProofs.publishesRoot q c C pub u h⟩

/-- **Every accept of the run check holds an accept of the setup check**, on the case's setup. -/
theorem verify_setup {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) :
    SetupProtocol.check p.point.params e.setup.commitment e.setup.store = .accept pub () :=
  ((verify_iff p pub e out prof).1 h).1.1

/-- The run check's relation gives the setup's. -/
theorem relation_setup {pt : Run.Point} {trusted : List ByteArray} {c : SetupProtocol.Commitment}
    {C : Array (Array ByteArray)} {pub : SetupProtocol.Public} {r : Run.ChallengePhaseRecord} {sid : ByteArray}
    {dev : Challengers} (h : Relation pt trusted c C pub r sid dev) : SetupRelation pt.params c C pub :=
  ⟨h.1.1, h.1.2.1⟩

/-- **The setup check accepts the certified store**, under `PrimeP16448`, or the certified play holds a collision. -/
theorem setup_certified (prime : P2.Assumptions.PrimeP16448) :
    SetupProtocol.check P2.Params.deployed certifiedCommitment certifiedStore = .accept certifiedPublic () ∨
      PlayCollision certifiedAudit :=
  keysOk_or_play.imp (certified_setup_accepts prime) id

/-- **The setup's relation does not give the run's**: it holds of the certified store, and no session audits that
setup under an empty list of keys. Under `PrimeP16448`, or a collision. -/
theorem setup_not_run (prime : P2.Assumptions.PrimeP16448) :
    (SetupRelation P2.Params.deployed certifiedCommitment certifiedStore certifiedPublic ∧
      ∀ r sid, ¬ Setup Run.DEPLOYED [] certifiedCommitment certifiedStore certifiedPublic r sid) ∨
      PlayCollision certifiedAudit :=
  (setup_certified prime).imp (fun h => ⟨setup_sound h, fun _ _ hs => List.not_mem_nil hs.2.2.2.2⟩) id

/-- **Completeness from setup's**: under `AcceptsComplete` (open), an honest setup is accepted. -/
theorem setup_complete (complete : AcceptsComplete) {q : P2.Params} {c : SetupProtocol.Commitment}
    {C : Array (Array ByteArray)} (honest : HonestSetup q c C) :
    ∃ pub, SetupProtocol.check q c C = .accept pub () := by
  obtain ⟨pub, u, h⟩ := complete q c C honest
  exact ⟨pub, h⟩

namespace Core

open Verity.Constructions.Core

/-- **An accepted run of Core's period holds a setup the setup check accepts**, and of it `SetupRelation`. -/
theorem setup_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party} {policy : Rounds.Message → Bool}
    {accounting : List (Rounds.Graph I 1)} {input : I sender X} {observe : X → Rounds.Message}
    {select : Rounds.Message → Option (P2.Params × SetupProtocol.Commitment)}
    {read : Rounds.Message → Option (Array (Array ByteArray))} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun s r => (read r).any fun C => accepted (SetupProtocol.check s.1 s.2 C)) ∈ accounting) :
    ∃ m d s i r C pub, run.Declared m d ∧ select d = some s ∧ run.SentBy sender m i r ∧ read r = some C ∧
      SetupRelation s.1 s.2 C pub := by
  obtain ⟨m, d, s, i, r, C, hd, hs, hr, hC, ok⟩ := run.report mem
  obtain ⟨pub, u, ok⟩ := accepted_iff.1 ok
  exact ⟨m, d, s, i, r, C, pub, hd, hs, hr, hC, setup_sound ok⟩

end Core

end Verity.Constructions.Pous
