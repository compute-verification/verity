import Proofs.Constructions.Core
import Proofs.Constructions.Pous.Witness

/-!
# The memory challenger's verdict

`MemoryAttester.Judge.judge` reads a record as its caller holds it, the signed session, the commitment released with
it, the coin openings, the expected digests, the trusted keys and the scheme ids, and publishes
`{"accepted", "late", "reasons", "wrong"}`; its decision is `MemoryAttester.verdict` under the schemes the record
names. No configuration runs it alone: the PoUS benchmark's live challenger judges each session with it, and onsite's
list runs `verdict` inside the run check, at the setup's table (`verify_verdict`).

* `verdict_sound`, **unconditional**: an accepted verdict establishes `VerdictRelation`, its checks (`Accepted`) and
  the session the device's, or a break (`SignedByDevice`): the deployed `verdictAccepts` and `verdictSigned`.
  `judge_sound`: the same for `judge`.
* `verdict_complete`: the deployed `verdict_accepted_of`, a session meeting every check is accepted.
  `verdict_certified`: the certified session's verdict accepts, with no premise.
* `verify_verdict`: the run check's accept holds the verdict's. `verdict_not_run`: not conversely, at the certified
  session, whose verdict accepts at a store no setup accepts.
* `Core.verdict_sound_of_run`: `judge_sound` for an accepted run of Core's period with `judge` as an accounting child.
-/

set_option autoImplicit false
set_option exponentiation.threshold 20000

namespace Verity.Constructions.Pous

open _root_.Pous _root_.Pous.EndToEnd _root_.Pous.Period PousVerifier PousVerifier.Properties MemoryAttester
  MemoryAttester.Properties
open Pous.Period.SecurityProofs (certifiedRecord certifiedPublic certifiedSalt certifiedPrivateKey
  certified_run_accepts)
open PousVerifier.Properties.SecurityProofs.Accepts (setupDigests)

/-- **The verdict's relation**: every check `verdict` makes holds (`Accepted`: a trusted key's signature verifies, the
session complete after `k` rounds, each round's index its committed coin, its digest the expected one, on time), and
on every model `dev` of the memory challengers the session is one the key's holder ran and recorded, or the run's data
holds a SHA-512 collision or an LMS forgery (`SignedByDevice`). -/
def VerdictRelation (schemes : Schemes) (trusted : List ByteArray) (expected : Nat → Option ByteArray)
    (s : SignedChallengePhase) (c : ChallengePhaseCommitment) (openings : Array CoinOpening) (dev : Challengers) : Prop :=
  Accepted schemes trusted expected s c openings ∧ SignedByDevice schemes trusted s dev

/-- **The verdict is sound**: an accept establishes its relation on every model of the challengers. No assumption. -/
theorem verdict_sound {schemes : Schemes} {trusted : List ByteArray} {expected : Nat → Option ByteArray}
    {s : SignedChallengePhase} {c : ChallengePhaseCommitment} {openings : Array CoinOpening}
    (h : (verdict schemes trusted expected s c openings).accepted = true) (dev : Challengers) :
    VerdictRelation schemes trusted expected s c openings dev :=
  ⟨SecurityProofs.verdictAccepts _ _ _ _ _ _ h, SecurityProofs.verdictSigned _ _ _ _ _ _ dev h⟩

/-- **`judge` is sound**: an accepted record's schemes are the ones it names, and the verdict's relation holds there. -/
theorem judge_sound {r : Judge.JudgeInputs} (h : Verdict.accepted <$> Judge.judge r = .ok true) (dev : Challengers) :
    ∃ schemes, Judge.schemesOf r.schemes = .ok schemes ∧
      VerdictRelation schemes r.trusted.toList r.expected.find r.signed r.commitment r.openings dev := by
  obtain ⟨schemes, hs, ha⟩ := SecurityProofs.judgeAccepts r h
  obtain ⟨schemes', hs', hd⟩ := SecurityProofs.judgeSigned r dev h
  obtain rfl : schemes = schemes' := Except.ok.inj (hs.symm.trans hs')
  exact ⟨schemes, hs, ha, hd⟩

/-- **The verdict is complete**: a session meeting every check it makes is accepted. -/
theorem verdict_complete {schemes : Schemes} {trusted : List ByteArray} {expected : Nat → Option ByteArray}
    {s : SignedChallengePhase} {c : ChallengePhaseCommitment} {openings : Array CoinOpening} {p : Lms.Params}
    {m : ByteArray} (hp : schemes.lookup s.scheme = some p) (ht : trusted.contains s.publicKey = true)
    (hm : s.message = .ok m) (hv : lmsVerify p s.publicKey s.commitment.session m s.signature = .ok true)
    (hc : (s.commitment == c) = true) (he : s.ended = Flock.SessionCoins.COMPLETE) (hn : s.rounds.size = c.k)
    (hr : ∀ j (hj : j < s.rounds.size),
      (∃ o, openings.findRev? (·.j == j) = some o ∧ s.rounds[j].j = j ∧ o.index = s.rounds[j].index ∧
        verifyCoin c o = true) ∧
      s.rounds[j].index < c.blocks ∧ expected s.rounds[j].index = some s.rounds[j].digest ∧
      0 ≤ s.rounds[j].elapsedNs ∧ s.rounds[j].elapsedNs ≤ c.limitNs) :
    (verdict schemes trusted expected s c openings).accepted = true :=
  SecurityProofs.verdict_accepted_of hp ht hm hv hc he hn hr

/-- **Every accept of the run check holds an accepted verdict**, at the setup's table. -/
theorem verify_verdict {p : RunProtocol.Params} {pub : SetupProtocol.Public} {e : RunProtocol.Evidence}
    {out : RunProtocol.Public} {prof : Run.Point} (h : verify p pub e = .accept out prof) :
    (verdict SCHEMES p.trusted.toList (Run.expected p.point.params e.digests) e.session.signed e.session.commitment
      e.session.openings).accepted = true :=
  (EndToEnd.SecurityProofs.checkAt_ok ((verify_iff p pub e out prof).1 h).1.2).2.2.2.2.2.2.2.2.2.2

/-- **The certified session's verdict accepts**, with no premise. -/
theorem verdict_certified :
    (verdict SCHEMES [certifiedPrivateKey.publicKey] (Run.expected P2.Params.deployed (setupDigests certifiedSalt))
      certifiedRecord.signed certifiedRecord.commitment certifiedRecord.openings).accepted = true :=
  (EndToEnd.SecurityProofs.checkAt_ok certified_run_accepts).2.2.2.2.2.2.2.2.2.2

/-- **The verdict's relation does not give the run's**: the certified session's verdict accepts, and no run's `Setup`
holds of an empty `C*`, which decodes to nothing. -/
theorem verdict_not_run :
    (verdict SCHEMES [certifiedPrivateKey.publicKey] (Run.expected P2.Params.deployed (setupDigests certifiedSalt))
      certifiedRecord.signed certifiedRecord.commitment certifiedRecord.openings).accepted = true ∧
      ∀ c pub r sid, ¬ Setup Run.DEPLOYED [certifiedPrivateKey.publicKey] c #[] pub r sid := by
  refine ⟨verdict_certified, fun c pub r sid hs => ?_⟩
  obtain ⟨W, ⟨hsize, -⟩, -⟩ := hs.1
  simp [Run.DEPLOYED, P2.Params.deployed] at hsize

/-- `judge`'s decision as a bit: accepted, or refused or undecodable. -/
def judged (r : Judge.JudgeInputs) : Bool :=
  match Judge.judge r with
  | .ok v => v.accepted
  | .error _ => false

theorem judged_iff (r : Judge.JudgeInputs) : judged r = true ↔ Verdict.accepted <$> Judge.judge r = .ok true := by
  unfold judged
  cases Judge.judge r <;> simp [Functor.map, Except.map]

namespace Core

open Verity.Constructions.Core

/-- **An accepted run of Core's period holds a record `judge` accepts**, and of it the verdict's relation on every model
of the challengers. -/
theorem verdict_sound_of_run {I : Rounds.Inputs} {X : Type} {p v sender : Rounds.Party}
    {policy : Rounds.Message → Bool} {accounting : List (Rounds.Graph I 1)} {input : I sender X}
    {observe : X → Rounds.Message} {select : Rounds.Message → Option Unit}
    {read : Rounds.Message → Option Judge.JudgeInputs} (run : AcceptedRun I p v policy accounting)
    (mem : Rounds.network sender v input observe select
      (fun _ m => (read m).any judged) ∈ accounting) :
    ∃ m d s i msg r, run.Declared m d ∧ select d = some s ∧ run.SentBy sender m i msg ∧ read msg = some r ∧
      ∀ dev, ∃ schemes, Judge.schemesOf r.schemes = .ok schemes ∧
        VerdictRelation schemes r.trusted.toList r.expected.find r.signed r.commitment r.openings dev := by
  obtain ⟨m, d, s, i, msg, r, hd, hs, hm, hr, ok⟩ := run.report mem
  exact ⟨m, d, s, i, msg, r, hd, hs, hm, hr, judge_sound ((judged_iff r).1 ok)⟩

end Core

end Verity.Constructions.Pous
