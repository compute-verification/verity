module

public import Proofs.Constructions.FlockTyped.PhaseDelivery
public import Proofs.Constructions.FlockTyped.DrawsBack

/-! The packet conditions needed by the endpoint knowledge theorem,
specialized to a full Flock session. Only the verifier's field codec
must round-trip. Every prover message is checked on its actual bits. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds

variable {E D L V : Type} [DecidableEq L] (p v : L) (ne : p ≠ v)
  (coin : Codec E) (bits : Nat) (digest : Codec D) (width : Nat)
  (long : ∀ x, (coin.encode x).length = bits) (back : ∀ x, coin.decode (coin.encode x) = some x)
  (reply challenge : Message → List V) (encode : List V → Message)
  (append : ∀ x y, encode (x ++ y) = encode x ++ encode y) (empty : encode [] = [])
  {S : Constraints} {A : L → Type} {net rest : ∀ l, Endpoint L V (A l)}
  {senders : List L} {allow : Delivery L V → Bool} {ms : List Message}

include ne long back append empty

local notation "phase" => sessionPhase coin bits digest width S

/-- A completed session. Replies need not be honest or canonical. -/
theorem Records.session (c : SessionCoins E S) (fit : c.Fit)
    (ok : List.Forall₂ (fun f m => f m = some []) (phase).readers ms)
    (recover : ∀ m ∈ ms, encode (reply m) = m)
    (ran : executePrefix net senders allow =
      (packets p v reply challenge (sessionTurns S bits) ms (sessionDraws coin bits c),rest)) :
    Records (A := A) p (sessionTurns S bits) (List.flatMap challenge)
      (fun i ys => readBits (phase).readers i (encode (ys.map Prod.snd)))
      (readSession coin bits digest width S) (net p) (sessionDraws coin bits c)
      ((readSession coin bits digest width S).all ms) :=
  Records.parsed p v ne reply challenge encode append empty (phase)
    (sessionPhase_backs coin bits digest width long back False nofun S)
    (sessionPhase_stable ..) c ((sessionPhase_fits ..).mpr fit) ok recover ran

/-- A stopped session. The unfinished fragment may include deliveries
from the next reply, but cannot include a new challenge to the prover. -/
theorem Records.sessionStopped (c : SessionCoins E S) (fit : c.Fit)
    (pre post : List Move) (turn : sessionTurns S bits = pre ++ .send :: post)
    (fs : List (Message → Option Message)) (next : Message → Option Message)
    (later : List (Message → Option Message)) (split : (phase).readers = fs ++ next :: later)
    (hm : ms.length = sendCount pre)
    (ok : List.Forall₂ (fun f m => f m = some []) fs ms)
    (recover : ∀ m ∈ ms, encode (reply m) = m)
    (fragment : List (Delivery L V)) (quiet : receivedBy p fragment = [])
    (ran : executePrefix net senders allow =
      (packets p v reply challenge pre ms ((sessionDraws coin bits c).take (drawCount pre)) ++ fragment,rest))
    (fail : next (encode ((sentBy p fragment ++ repliesTo (rest p) []).map Prod.snd)) = none) :
    Records (A := A) p (sessionTurns S bits) (List.flatMap challenge)
      (fun i ys => readBits (phase).readers i (encode (ys.map Prod.snd)))
      (readSession coin bits digest width S) (net p) (sessionDraws coin bits c) none :=
  Records.unreadable p v ne reply challenge encode append empty (phase)
    (sessionPhase_backs coin bits digest width long back False nofun S)
    c ((sessionPhase_fits ..).mpr fit) pre post turn fs next later split hm
    ((sessionPhase_stable ..).closed_prefix split ok) recover fragment quiet ran fail

end Constructions.FlockTyped.Network
