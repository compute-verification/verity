import Proofs.Flock.Argument.Complete.Reply
import Proofs.Flock.Argument.Complete.Run
import Proofs.Flock.Claims.Scope.Tables

/-!
# Completeness at Core's run, from four named hypotheses

`complete_of_setting`: for a setting `s` with its statement `t`, on every hidden-value assignment that
satisfies the table's block R1CS (`Traced`), at every nonce and tape, Core's run against the honest replies
(`honestReply`) ends with the verdict one with probability at least `1 − 2·(t.m − 13)/2^128` over the live
coins. The loss is the outer coins alone: a zerocheck outer coin equal to one, at which the honest prover's
residual round has no inverse (`residualStep`'s `(1 + req)⁻¹`) and the verifier's zerocheck refuses.

**It is conditional.** Its four hypotheses are stated below as propositions and none is proved here:

* `OuterBound`: the outer coins are one with probability at most that bound.
* `HonestVerifies`: outside those coins, the executable's check accepts the honest record and proof files.
  This is the mathematics of completeness and most of the work.
* `FramesDecide`: the verifier's decision on the honest messages is that check: the two frames decode to the
  proof files and the record is the one written from the messages.
* `RunDecides`: Core's run against the honest replies is accepted when the decision accepts the honest
  messages.

Everything the hypotheses mention is computed by a named function of the live coins: `honestMessages`,
`honestProofs`, `honestText`.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity.Flock.Argument FlockDeploy
open Rounds (Message)
open _root_.Flock.Readable (Tab zOf)

/-- **The hidden values satisfy the table's statement**: the table's block R1CS holds of them. -/
def Traced (t : _root_.Flock.Stmt) (w : Claims.Flock.Wit) : Prop :=
  ∃ h : (Tab.ofStmt t).Ok, ((Tab.ofStmt t).toModel h).Satisfies (zOf 1 w 0 t.m)

/-- **The first `n` messages of the run** of a prover at the live coins `ω`: the verifier's coins at its
positions (`coinAt`), the prover's reply to all the earlier messages elsewhere; absent as soon as the prover
sends nothing or stops, as Core's run then has no verdict. -/
def transcript (s : Setting) (first : Message) (prover : Rounds.Reply Ask) (ω : Live s) :
    ℕ → Option (List Message)
  | 0 => some []
  | n + 1 => (transcript s first prover ω n).bind fun xs =>
      ((coinAt s first ω n).orElse fun _ => replyTo prover n (some xs)).map fun x => xs ++ [x]

variable (H : Hash.Msg → Hash.Msg) (s : Setting) (t : _root_.Flock.Stmt) (first : Message)

/-- **The honest messages** at the live coins `ω`: every message of the run against `honestReply`, none
where the honest prover stops. -/
def honestMessages (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s) : List Message :=
  (transcript s first (honestReply H s t w ρ) ω s.schedule.turns.length).getD []

/-- The honest prover sends every message at the live coins `ω`. -/
def honestSends (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s) : Prop :=
  (transcript s first (honestReply H s t w ρ) ω s.schedule.turns.length).isSome = true

/-- **The honest proof files** at the live coins `ω`: the session's, at the coins the honest messages hold;
none where the session stops. -/
def honestProofs (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s) : Array ByteArray :=
  match (FlockComplete.sessionS H (answers (honestMessages H s t first w ρ ω)) s.spec #[t] w ρ.2).1 with
  | .ok (_, proofs) => proofs
  | .error _ => #[]

/-- **The record the verifier writes from the honest messages** and the honest proof files. -/
def honestText (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s) : _root_.Flock.V String :=
  match bytes (honestMessages H s t first w ρ ω) with
  | some m => record s m.toArray (honestProofs H s t first w ρ ω)
  | none => .error "a message is not a whole number of bytes"

/-- **A zerocheck outer coin is one**: element `i < t.m − 13` of the second coin round of a repetition, as
the session reads it. -/
def outerOne (ω : Live s) : Prop :=
  ∃ q < 2, ∃ i < t.m - 13,
    FlockComplete.coinOf (Claims.toMsg (bytesOf
      (RoundCoins.message (rounds s) ω.2 (1 + q * s.schedule.plan.length)))) i = 1

/-- **Unproved: the outer coins are one with probability at most `2·(t.m − 13)/2^128`** over the live coins. -/
def OuterBound : Prop := Claims.Pr (outerOne s t) ≤ 2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128

/-- **Unproved: the honest prover sends every message and the executable's check accepts the honest record
and proof files** outside the outer coins, on every hidden-value assignment that satisfies the table's
statement, at every nonce and tape. The check is `Plain.verify`: `Flock.verify` on the table set up for the
sample, then the refusals after it. -/
def HonestVerifies : Prop :=
  ∀ w, Traced t w → ∀ (ρ : ByteArray × FlockComplete.Tape) (ω : Live s), ¬ outerOne s t ω →
    honestSends H s t first w ρ ω ∧
      (honestText H s t first w ρ ω >>= fun text =>
        Verity.Flock.Plain.verify s.profile s.sample text (honestProofs H s t first w ρ ω)) = .ok ()

/-- **Unproved: the decision on the honest messages is that check.** Where the check accepts the honest
record and proof files, `decision` accepts the honest messages: its two frames decode to those proof files
and it writes that record. -/
def FramesDecide : Prop :=
  ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s),
    (honestText H s t first w ρ ω >>= fun text =>
      Verity.Flock.Plain.verify s.profile s.sample text (honestProofs H s t first w ρ ω)) = .ok () →
    (decision s (honestMessages H s t first w ρ ω)).isOk = true

/-- **Unproved: Core's run against the honest replies is accepted when the honest prover sends every message
and the decision accepts them**, at a first message of the width the first coin turn draws. -/
def RunDecides : Prop :=
  first.length = 8 * 320 - 1 →
    ∀ (w : Claims.Flock.Wit) (ρ : ByteArray × FlockComplete.Tape) (ω : Live s),
      honestSends H s t first w ρ ω → (decision s (honestMessages H s t first w ρ ω)).isOk = true →
        accepts s (honestReply H s t w ρ) first ω

variable {H s t first}

/-- **Completeness at Core's run, conditional on the four hypotheses.** At a first message of the first coin
turn's width, on every hidden-value assignment satisfying the table's statement and every nonce and tape,
Core's run against the honest replies ends with the verdict one with probability at least
`1 − 2·(t.m − 13)/2^128` over the live coins. That bound is the only loss: it is the probability that a
zerocheck outer coin is one, where the verifier's zerocheck refuses the honest proof. A first message of
another width is refused by the first coin turn, and no run is accepted there. -/
theorem complete_of_setting (hfirst : first.length = 8 * 320 - 1) (hcoins : OuterBound s t)
    (hverify : HonestVerifies H s t first) (hframes : FramesDecide H s t first)
    (hrun : RunDecides H s t first) :
    RunComplete s (Traced t) (honestReply H s t) first (2 * ((t.m - 13 : ℕ) : ℝ) / 2 ^ 128) :=
  RunComplete.of_refused (outerOne s t) hcoins fun w hw ρ ω hω =>
    hrun hfirst w ρ ω (hverify w hw ρ ω hω).1 (hframes w ρ ω (hverify w hw ρ ω hω).2)

end FlockArgument
