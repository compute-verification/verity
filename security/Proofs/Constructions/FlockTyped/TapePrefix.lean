module
public import Proofs.Constructions.FlockTyped.RawTape
public import Proofs.Constructions.FlockTyped.BitSound
public import security.Proofs.Endpoint.Input

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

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
  exact (Network.request_layout numberCodec 128 number_length S (zeroCoins_fit S) fit).supply_readFrames
    (Network.request_nonadaptive _ _ _ _) (read := fun _ reader => reader)
    (Frame.checked_input prover limit (plainFraming S).tests)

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

theorem tapeVerifier_eq (limit : Nat) (c : SessionCoins F128 shape) (fit : c.Fit) :
    tapeVerifier C s least limit (challengeTape shape c) = projectedVerifier C s least limit c := by
  rw [tapeVerifier,ite_eq_left (challengeTape_length shape c fit),supply_plain shape limit c fit,
    projectedVerifier]
  congr 1
  funext ms
  rw [checkBits_wire C s least c fit]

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
