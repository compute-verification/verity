import Proofs.Flock.Chain.Complete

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
| 0 | the prover's nonce | the nonce on the prover's tape |
| 2 | the commitment `root_B` | the root in the session's link message |
| 4 | the link values | zeros, one element a point (the session records `y = 0`) |
| `5 + 2j` | round `j`'s bytes, repetition 0's rounds then repetition 1's | the session's `(1 + j)`-th send |
| last two | the proof frames | the session's proof files, each in its frame (`encodeProof`) |

The session is answered by the coins at position 3 (the link points) and at positions `6 + 2j`.

`RunCarries` is the one hypothesis between this prover and the deployed completeness theorem.
`runComplete_honest` is completeness at Core's run from it, and `complete_honest` the same for the table
game: the game rejects the strategy the code refinement gives `honestReply` with probability at most
`ε x = |outer coins of x| / 2^128`.
-/

set_option autoImplicit false

namespace FlockChain

open Verity.Flock.Argument FlockDeploy
open Rounds (Message)

/-- The bytes of the message at position `i`, empty where there is none. -/
def bytesAt (xs : List Message) (i : ℕ) : ByteArray := (xs[i]?.bind toBytes).getD .empty

/-- **The answers the session has had**: the link points, then each round's coins, as the earlier messages
hold them. -/
def answers (xs : List Message) : ℕ → Hash.Msg
  | 0 => Claims.toMsg (bytesAt xs 3)
  | j + 1 => Claims.toMsg (bytesAt xs (6 + 2 * j))

/-- **The honest prover's reply function** on the statement `x`, the witness `w`, the nonce `ρ.1` and the
session's tape `ρ.2`. -/
def honestReply (H : Hash.Msg → Hash.Msg) (x : Hash.Msg) (s : Setting) (w : Claims.Flock.Wit)
    (ρ : ByteArray × FlockComplete.Tape) : Rounds.Reply Ask := fun p _ xs =>
  .ok <| match setupOf false x with
    | none => none
    | some (_, spec, sts) =>
      let run := FlockComplete.sessionS H (answers xs) spec sts w ρ.2
      let frames := 5 + 2 * (2 * s.schedule.plan.length)
      if p = 0 then some (ofBytes ρ.1)
      else if p = 2 then
        ((run.2[0]?.bind fun body => linkOf (0 :: body)).bind fun link => link.1[0]?).map ofBytes
      else if p = 4 then some (ofBytes ⟨Array.replicate (16 * spec.points) 0⟩)
      else if p < frames then run.2[1 + (p - 5) / 2]?.map fun body => ofBytes (Claims.ofMsg body)
      else match run.1 with
        | .ok (_, proofs) =>
          (Verity.Flock.encodeProof s.schedule.bound s.profile.files.tags.table (p - frames)
            (proofs.getD (p - frames) .empty)).map List.ofFn
        | .error _ => none

/-! ## Completeness at Core's run -/

open Claims FlockSoundness FlockSoundness.Refine Verity Verity.Game

/-- **Core's run carries the deployed run** at the honest prover, on the statement `x`, the setting `s` with
its table `t`, and the verifier's first message `first`.

* `paired`: the deployed setup of `x` returns the session and the one statement the setting was set up
  with. The setting and `x` are otherwise unrelated, and `carries` is false where they disagree.
* `carries`: Core's run against `honestReply` is accepted, over its uniform live coins, at least as often as
  the deployed verifier accepts the reference prover over its coins.

A proof of `carries` couples the two coin spaces (each deployed coin's first `n` elements are a round's `n`
coins) and shows that `decision s` accepts the messages `honestReply` sends wherever the deployed verifier
accepts the session's record. Three differences between Core's turns and the deployed session are what it
must cross:

* Core's turn 4 carries the link values; the deployed prover sends none and records them as zeros.
* Core's record takes the nonce from turn 0 and the coin tree's root and key from turn 1; the deployed record
  takes all three from the statement (`helloOf`).
* Core's last two turns carry each proof file in a frame of the schedule's length (`encodeProof`); the
  deployed prover hands over the files. -/
structure RunCarries (H : Hash.Msg → Hash.Msg) (x : Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt)
    (first : Message) : Prop where
  paired : ∃ ins, setupOf false x = some (ins, s.spec, #[t])
  carries : ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape),
    Pr (fun r : Fin (plainRecord.V.k x) → Coin =>
        (Claims.run H (plainRecord.P w) plainRecord.V x ρ.2 r).out = .acc) ≤
      Pr (accepts s (honestReply H x s w ρ) first)

variable {H : Hash.Msg → Hash.Msg} {x : Hash.Msg} {s : Setting} {t : _root_.Flock.Stmt} {first : Message}

/-- **The honest prover is complete at Core's run.** For a related statement and witness, at every nonce and
tape, Core's run against `honestReply` ends with the verdict one with probability at least `1 − ε x` over the
live coins. -/
theorem runComplete_honest (h64 : Out64 H) (hcarry : RunCarries H x s t first) :
    RunComplete s (Related H x) (honestReply H x s) first (FlockComplete.ε x) :=
  fun w hw ρ => (accepted_of_related H h64 hw ρ.2).trans (hcarry.carries w ρ)

/-- **Completeness of plain Flock at Core's run, for the table game.** For a related statement and witness,
the table game of the setting rejects the strategy the code refinement gives the honest prover's replies
with probability at most `ε x = |outer coins of x| / 2^128`, at every nonce and tape. The table's leaves are
`hm96-sha512/v1`. What it rests on besides `RunCarries`: the refinement's `RecordReads` and `TapesDecode`. -/
theorem complete_honest {sch : _root_.Flock.Schedule} {m k0 : ℕ} {l₀ l₁ : Accounting.Level}
    {rest : List Accounting.Level} {ext : ℕ} {dec : ℕ → ByteArray → List FlockSoundness.Game.Msg}
    {one : ℕ → Bool} {fin : Fin 2 → Array ByteArray → List FlockSoundness.Game.Msg}
    (h64 : Out64 H) (hcarry : RunCarries H x s t first) (dg : ByteArray → ByteArray) (w : Wire s.spec.mPts)
    (sc : Scope s t sch m k0 l₀ l₁ rest ext) (hleaf : Hm96 t) (htape : TapesDecode sc dec one fin)
    (hread : RecordReads dg s w) :
    Security.Complete (fun (_ : Unit) z => Related H x z)
      (fun _ z ρ => sc.strategy dg w hleaf htape (honestReply H x s z ρ) first) id
      (fun σ c _ => play (sc.table.game H512 enc512 leaf512) σ c) (fun _ out => out.accepted = true)
      (fun _ z ev => ∀ ρ, prPlay (sc.table.game H512 enc512 leaf512)
          (sc.strategy dg w hleaf htape (honestReply H x s z ρ) first) (fun c => ev (ρ, c)) ≤
        FlockComplete.ε x) :=
  complete_run (runComplete_honest h64 hcarry) dg w sc hleaf htape hread

end FlockChain
