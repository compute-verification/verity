module

public import Proofs.Flock.Claims.Complete.Sim
public import evidence.Reference.Flock.Session

/-!
# The honest prover of Core's Flock rounds

`honestReply` is the deployed session program as a reply function: at each position it runs the program on the coins the
earlier messages hold and sends what the program sends there (`msgsOfRun`). A send reads only the answers before it, so
the coins not yet drawn do not matter.
-/

@[expose] public section

namespace FlockArgument

open Verity.Flock.Argument FlockDeploy
open Rounds (Message)

/-- The bytes of the message at position `i`, empty where there is none. -/
def bytesAt (xs : List Message) (i : ℕ) : ByteArray := (xs[i]?.bind toBytes).getD .empty

/-- The answers the session has had: the link points, then each round's coins, as the earlier messages hold them. -/
def answers (xs : List Message) : ℕ → Hash.Msg
  | 0 => Claims.toMsg (bytesAt xs 3)
  | j + 1 => Claims.toMsg (bytesAt xs (6 + 2 * j))

/-- The message at each reply position: the 32-byte nonce at 0, the root at 2, the link values (zeros) at 4, round `j`'s
bytes at `5 + 2 j`, repetition 0's rounds before repetition 1's, then the two proof frames. -/
def msgsOfRun (s : Setting) (nonce : ByteArray) (run : Except String (String × Array ByteArray) × Array Hash.Msg)
    (p : ℕ) : Option Message :=
  let frames := 5 + 2 * (2 * s.schedule.plan.length)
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

/-- The honest reply function over a session program: at each position it runs `sess` on the coins the earlier messages
hold and sends what the session sends there. -/
def honestReplyWith (sess : (ℕ → Hash.Msg) → Except String (String × Array ByteArray) × Array Hash.Msg)
    (s : Setting) (nonce : ByteArray) : Rounds.Reply Ask := fun p _ xs => .ok (msgsOfRun s nonce (sess (answers xs)) p)

/-- The honest prover's reply function for the setting `s` and its statement `t`, on the witness `w`, the nonce
`fitBytes 32 ρ.1` and the session's tape `ρ.2`. -/
def honestReply (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) : Rounds.Reply Ask :=
  honestReplyWith (fun A => FlockComplete.sessionS H A s.spec #[t] w ρ.2) s ρ.1

end FlockArgument
