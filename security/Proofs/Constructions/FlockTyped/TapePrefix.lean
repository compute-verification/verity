module
public import Proofs.Constructions.FlockTyped.RawTape
public import Proofs.Constructions.FlockTyped.BitSound
public import security.Proofs.Endpoint.Input

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

/-- Changing the bits in each draw leaves all receive positions fixed.
The comparison is on the requests, before choosing any frame readers. -/
theorem Phase.supply_request (ts : List Move) (xs ys : List Message)
    (widths : xs.map List.length = ys.map List.length) :
    supply false (request ts xs).fragment (ys.flatten.map fun b => [b]) =
      (request ts ys).fragment := by
  induction ts generalizing xs ys with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send => exact congrArg (Endpoint.recv prover) (funext fun _ => ih xs ys widths)
    | draw w =>
      cases xs <;> cases ys <;> simp at widths
      · rfl
      · rename_i x xs y ys
        rw [request,request,fragment_send,fragment_send,List.flatten_cons,List.map_append,
          supply_sendAll _ _ _ _ _ (by simpa using widths.1),ih _ _ widths.2]

theorem Frame.checked_input {L : Type} (peer : L) (limit : Nat) (checks : List Frame.Check) :
    ∀ _ : L, ∀ r ∈ checks.map (Frame.receiveChecked peer limit),
      Sends (fun _ => True) r 0 := by
  intro _ reader h
  obtain ⟨check,_,rfl⟩ := List.mem_map.mp h
  exact sends_receiveUntil peer _ _ _

/-- Input-only frame checks preserve the outgoing length of a fixed request. -/
theorem Frame.checked_sends {L : Type} (peer : L) (limit : Nat) (checks : List Frame.Check)
    {p : Endpoint L Message Bool} (fixed : p.Nonadaptive) :
    Sends (fun x => x.isSome) (p.readFrames (fun _ r => r) (checks.map (Frame.receiveChecked peer limit)))
      (p.sentStream (fun _ => [])).length :=
  sends_readFrames _ _ _ _ (checked_input peer limit checks)
    (fun answer => congrArg List.length (fixed.sentStream_eq answer))

namespace Deployed
open _root_.Flock (F128)
variable (S : Constraints)

theorem supply_plain (limit : Nat) (c : SessionCoins F128 S) (fit : c.Fit) :
    supply none (projectedSession S limit (zeroCoins S)) (challengeTape S c) = projectedSession S limit c := by
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S
  rw [projectedSession,projectedSession,challengeTape_eq S c fit,
    supply_readFrames _ _ _ (Frame.checked_input prover limit _),sessionRequest_eq S _ (zeroCoins_fit S),
    ← readFrames_fragment _ (sessionRequest S _),sessionRequest_eq S _ fit]
  congr 1
  exact Phase.supply_request (sessionTurns S 128) _ _
      ((widths _ (zeroCoins_fit S)).trans (widths _ fit).symm)

/-- Against any peer, at most this many sends. A complete response
requires every challenge bit to have been delivered. -/
theorem projectedSession_sends (limit : Nat) (c : SessionCoins F128 S) :
    Sends (fun x => x.isSome) (projectedSession S limit c) (challengeTape S c).length :=
  Frame.checked_sends prover limit (plainFraming S).tests (Network.request_nonadaptive numberCodec 128 S c)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least

theorem tapeVerifier_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape) :
    tapeVerifier C s least limit bs =
      projectedVerifier C s least limit (completeCoins numberCodec 128 shape bs) := by
  obtain ⟨hc,eq,_⟩ := challengeTape_complete shape bs len
  have supplied := supply_plain shape limit _ (session_fit shape _ hc)
  rw [eq] at supplied
  rw [tapeVerifier,ite_eq_left len,supplied,projectedVerifier]
  congr 1
  funext ms
  rw [checkBits_wire _ _ _ _ (session_fit shape _ hc),eq]

/-- Interrupt before the next challenge bit. Even the final verdict
on early termination is independent of the unread suffix. -/
theorem tapeVerifier_prefix (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape)
    (n : Nat) (few : n < challengeBits shape) :
    limitSends false (tapeVerifier C s least limit bs) n =
      (supply none (projectedSession shape limit (zeroCoins shape)) (bs.take n) >>= fun _ => .done false) := by
  rw [tapeVerifier,ite_eq_left len]
  exact (projectedSession_sends shape limit (zeroCoins shape)).verdict_prefix
    (fun ms => ms.any (verifyMessages setup s bs)) rfl bs n few

theorem tapeVerifier_causal (limit : Nat) (bs cs : Message) (hb : bs.length = challengeBits shape)
    (hc : cs.length = challengeBits shape) (n : Nat) (same : bs.take n = cs.take n) :
    limitSends false (tapeVerifier C s least limit bs) n =
      limitSends false (tapeVerifier C s least limit cs) n := by
  by_cases few : n < challengeBits shape
  · rw [tapeVerifier_prefix C s least limit bs hb n few,tapeVerifier_prefix C s least limit cs hc n few,same]
  · rw [List.take_of_length_le (by omega : bs.length ≤ n),List.take_of_length_le (by omega : cs.length ≤ n)] at same
    rw [same]

/-- The prover sees a prefix of the verifier's random tape. Whenever
the verifier returns true every bit has crossed the channel in order. -/
theorem tapeVerifier_delivers {A : Type} (limit : Nat) (bs : Message) (peer : Endpoint Party Bool A) :
    let v := tapeVerifier C s least limit bs
    let seen := incoming prover verifier peer v
    seen <+: bs ∧ (∀ rest, runAgainst verifier prover v peer = some (true,rest) → seen = bs) := by
  by_cases len : bs.length = challengeBits shape
  · rw [tapeVerifier,ite_eq_left len]
    refine Sends.verdict_delivers verifier_ne_prover peer bs ?_ (fun ms => ms.any (verifyMessages setup s bs)) rfl
    rw [len]
    exact projectedSession_sends shape limit (zeroCoins shape)
  · cases peer <;> simp [tapeVerifier,len,incoming,connect,sentValues,runAgainst]

end Deployed
end Constructions.FlockTyped
