module
public import Proofs.Constructions.FlockTyped.RawTape
public import Proofs.Constructions.FlockTyped.ChallengeTape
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

theorem Frame.checked_input (limit : Nat) (checks : List Frame.Check) :
    ∀ _ : Party, ∀ r ∈ checks.map (Frame.receiveChecked prover limit),
      Sends (fun _ => True) r 0 := by
  intro _ reader h
  obtain ⟨check,_,rfl⟩ := List.mem_map.mp h
  exact sends_receiveUntil prover _ _ _

namespace Deployed
variable (S : Constraints)

theorem tapeSession_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits S) :
    tapeSession S limit bs = projectedSession S limit (completeCoins numberCodec 128 S bs) := by
  obtain ⟨hc,eq,_⟩ := challengeTape_complete S bs len
  have fit := session_fit S _ hc
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S
  rw [tapeSession,projectedSession,projectedSession]
  conv_lhs => rw [← eq,challengeTape_eq S _ fit]
  rw [supply_readFrames _ _ _ (Frame.checked_input limit _),sessionRequest_eq S _ (zeroCoins_fit S),
    ← readFrames_fragment _ (sessionRequest S _),sessionRequest_eq S _ fit]
  congr 1
  exact Phase.supply_request (sessionTurns S 128) _ _
      ((widths _ (zeroCoins_fit S)).trans (widths _ fit).symm)

theorem tapeSession_prefix (limit : Nat) (bs : Message) (n : Nat) :
    limitSends none (tapeSession S limit bs) n = tapeSession S limit (bs.take n) :=
  limitSends_supply ..

/-- Against any peer, at most this many sends. A complete response
requires every challenge bit to have been delivered. -/
theorem projectedSession_sends (limit : Nat) (c : SessionCoins _root_.Flock.F128 S) (fit : c.Fit) :
    Sends (fun x => x.isSome) (projectedSession S limit c) (challengeBits S) := by
  apply sends_readFrames (fun _ reader => reader) (p := sessionRequest S c)
    (fs := (plainFraming S).tests.map (Frame.receiveChecked prover limit))
  · exact Frame.checked_input limit _
  · intro answer
    rw [session_sends S c,challengeTape_length S c fit]

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)
local notation "shape" => constraints C s least

theorem tapeVerifier_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape) :
    tapeVerifier C s least limit bs =
      projectedVerifier C s least limit (completeCoins numberCodec 128 shape bs) := by
  simp only [tapeVerifier,ite_eq_left len,tapeSession_eq shape limit bs len,
    (challengeTape_complete shape bs len).2.2,Option.any_some,projectedVerifier]

/-- Interrupt before the next challenge bit. Even the final verdict
on early termination is independent of the unread suffix. -/
theorem tapeVerifier_prefix (limit : Nat) (bs : Message) (len : bs.length = challengeBits shape)
    (n : Nat) (few : n < challengeBits shape) :
    limitSends false (tapeVerifier C s least limit bs) n =
      (tapeSession shape limit (bs.take n) >>= fun _ => .done false) := by
  let c := completeCoins numberCodec 128 shape bs
  let f := fun ms => checkBits C s least (c,ms)
  rw [tapeVerifier_eq C s least limit bs len,projectedVerifier,← tapeSession_eq shape limit bs len]
  exact (projectedSession_sends shape limit _ (zeroCoins_fit shape)).verdict_prefix f rfl bs n few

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
  · let c := completeCoins numberCodec 128 shape bs
    let f := fun ms => checkBits C s least (c,ms)
    rw [tapeVerifier_eq C s least limit bs len,projectedVerifier,← tapeSession_eq shape limit bs len]
    have sends := projectedSession_sends shape limit _ (zeroCoins_fit shape)
    rw [← len] at sends
    exact sends.verdict_delivers verifier_ne_prover peer bs f rfl
  · cases peer <;> simp [tapeVerifier,len,incoming,connect,sentValues,runAgainst]

end Deployed
end Constructions.FlockTyped
