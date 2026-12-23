import Proofs.Flock.Claims.Complete.Sim
import evidence.Constructions.Flock.Session

/-!
# The honest prover of Core's Flock rounds

Core's run of Flock is `Rounds.Protocol.interact (protocol s)` (`evidence/Constructions/Flock/Session.lean`):
the prover's replies come from a `Reply Ask`, and a reply reads every earlier message of the interaction.
The tree's honest prover is the deployed session program `FlockComplete.sessionP`, which talks through two
asks (the link message, and a round's framed bytes, each answered by coins). `FlockComplete.sessionS` is that
program at a fixed sequence of answers, with the bodies it sent.

`honestReply` is the same prover as a reply function. It keeps no state: at each position it runs
`sessionS` on the coins the earlier messages hold and sends what the session sends at that position. A send
of the session reads only the answers before it, so the coins not yet drawn do not matter.

| position | Core's turn | the honest reply |
|---|---|---|
| 0 | the prover's nonce | the first 32 bytes on the prover's tape, zero-padded (`fitBytes 32`): the verifier refuses any other length |
| 2 | the commitment `root_B` | the root in the session's link message |
| 4 | the link values | zeros, one element a point (the session records `y = 0`) |
| `5 + 2j` | round `j`'s bytes, repetition 0's rounds then repetition 1's | the session's `(1 + j)`-th send |
| last two | the proof frames | the session's proof files, each in its frame (`encodeProof`) |

The session is answered by the coins at position 3 (the link points) and at positions `6 + 2j`.

The session is the one the setting was set up with: `s.spec` and its one statement `t`
(`Plain.setup s.profile s.sample = .ok (s.spec, t)`).

**Completeness of the executable's statement class at Core's run is open.** It is the statement
`RunComplete s valid (honestReply H s t) first δ` (`Complete/Run.lean`), from which `complete_run` gives the table
game's. The deployed completeness theorem `FlockComplete.Replay.complete_plain_json` (the deployed plain
verifier accepts the reference prover except with probability `|outer coins| / 2^128`, two repetitions of
`m − 13` per table) does not give it: it is for seed coins. The deployed plain setup `setupOf false` sets up at `Coins.seed`, so its session has no keyed coin tree
(`StmtOk`: `c.spec.coinTree = none`), while `Plain.setup` sets up at a keyed coin tree, so the two setups never
return the same session. The absence of a coin tree is read where the honest record is written and read back:
`recordJson_eq` and `JsonRT.decode_recordObj`, through `JsonRT.sessionP_reps` and `stmtOk`. Those are what a
completeness theorem at a keyed coin tree would generalise; the masked theorem has the coin tree's checks
(`checkHello_ok`, `checkRecord_ok`) but is for the masked prover under the masked tags. Past that, a proof
crosses three differences between Core's turns and the deployed session:

* Core's turn 4 carries the link values; the deployed prover sends none and records them as zeros.
* Core's record takes the nonce from turn 0 and the coin tree's root and key from turn 1; the deployed record
  writes zeros for all three (`helloOf`).
* Core's last two turns carry each proof file in a frame of the schedule's length (`encodeProof`); the
  deployed prover hands over the files.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity.Flock.Argument FlockDeploy
open Rounds (Message)

/-- The bytes of the message at position `i`, empty where there is none. -/
def bytesAt (xs : List Message) (i : ℕ) : ByteArray := (xs[i]?.bind toBytes).getD .empty

/-- **The answers the session has had**: the link points, then each round's coins, as the earlier messages
hold them. -/
def answers (xs : List Message) : ℕ → Hash.Msg
  | 0 => Claims.toMsg (bytesAt xs 3)
  | j + 1 => Claims.toMsg (bytesAt xs (6 + 2 * j))

/-- **The honest prover's reply function** for the setting `s` and its statement `t`, on the witness `w`, the
nonce `fitBytes 32 ρ.1` and the session's tape `ρ.2`. The nonce is 32 bytes because the verifier's
`CoinTree.checkHello` refuses a `Hello` whose `coins.nonce` is not 64 lowercase hexadecimal digits. -/
def honestReply (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) : Rounds.Reply Ask := fun p _ xs =>
  let run := FlockComplete.sessionS H (answers xs) s.spec #[t] w ρ.2
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
  .ok <|
    if p = 0 then some (ofBytes (FlockComplete.fitBytes 32 ρ.1))
    else if p = 2 then
      ((run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?).map ofBytes
    else if p = 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
    else if p < frames then run.2[1 + (p - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)
    else match run.1 with
      | .ok (_, proofs) =>
        (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table (p - frames)
          (proofs.getD (p - frames) .empty)).map List.ofFn
      | .error _ => none

/-- **The honest reply function over a session program** `sess`, a function of the answers the session has had (its
sends' bodies and its verdict), with the nonce `nonce`. It is `honestReply`'s body with the session abstracted: at each
position it runs `sess` on the coins the earlier messages hold and sends what the session sends there. -/
def honestReplyWith (sess : (ℕ → Hash.Msg) → Except String (String × Array ByteArray) × Array Hash.Msg)
    (s : Setting) (nonce : ByteArray) : Rounds.Reply Ask := fun p _ xs =>
  let run := sess (answers xs)
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
  .ok <|
    if p = 0 then some (ofBytes (FlockComplete.fitBytes 32 nonce))
    else if p = 2 then
      ((run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?).map ofBytes
    else if p = 4 then some (ofBytes ⟨Array.replicate (16 * s.spec.points) 0⟩)
    else if p < frames then run.2[1 + (p - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)
    else match run.1 with
      | .ok (_, proofs) =>
        (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table (p - frames)
          (proofs.getD (p - frames) .empty)).map List.ofFn
      | .error _ => none

/-- The plain honest reply is `honestReplyWith` at the plain session. -/
theorem honestReply_eq_with (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) :
    honestReply H s t w ρ = honestReplyWith (fun A => FlockComplete.sessionS H A s.spec #[t] w ρ.2) s ρ.1 := rfl

end FlockArgument
