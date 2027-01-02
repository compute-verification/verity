module
public import Proofs.Constructions.FlockTyped.LastReply
public import Proofs.Constructions.ChallengeBits
public import Proofs.Constructions.SplitLengths
public import Proofs.Constructions.FlockTyped.Budget
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import Proofs.Constructions.FlockTyped.RequestFrames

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

theorem tapeVerifier_eq (limit : Nat) (c : SessionCoins F128 S) (fit : c.Fit) :
    tapeVerifier S limit (challengeTape S c) = projectedVerifier S limit c := by
  rw [tapeVerifier,ite_eq_left (challengeTape_length S c fit),supply_plain S limit c fit,
    projectedVerifier]
  congr 1
  funext ms
  rw [checkBits_wire S c fit]

/-- Interrupt before the next challenge bit. Even the final verdict
on early termination is independent of the unread suffix. -/
theorem tapeVerifier_prefix (limit : Nat) (bs : Message) (len : bs.length = challengeBits S)
    (n : Nat) (few : n < challengeBits S) :
    limitSends false (tapeVerifier S limit bs) n =
      (supply none (projectedSession S limit (zeroCoins S)) (bs.take n) >>= fun _ => .done false) := by
  rw [tapeVerifier,ite_eq_left len]
  exact (projectedSession_sends S limit (zeroCoins S)).verdict_prefix
    (fun ms => ms.any (verifyMessages S bs)) rfl bs n few

theorem tapeVerifier_causal (limit : Nat) (bs cs : Message) (hb : bs.length = challengeBits S)
    (hc : cs.length = challengeBits S) (n : Nat) (same : bs.take n = cs.take n) :
    limitSends false (tapeVerifier S limit bs) n =
      limitSends false (tapeVerifier S limit cs) n := by
  by_cases few : n < challengeBits S
  · rw [tapeVerifier_prefix S limit bs hb n few,tapeVerifier_prefix S limit cs hc n few,same]
  · rw [List.take_of_length_le (by omega : bs.length ≤ n),List.take_of_length_le (by omega : cs.length ≤ n)] at same
    rw [same]

/-- The prover sees a prefix of the verifier's random tape. Whenever
the verifier returns true every bit has crossed the channel in order. -/
theorem tapeVerifier_delivers {A : Type} (limit : Nat) (bs : Message) (peer : Endpoint Party Bool A) :
    let v := tapeVerifier S limit bs
    let seen := incoming prover verifier peer v
    seen <+: bs ∧ (∀ rest, runAgainst verifier prover v peer = some (true,rest) → seen = bs) := by
  by_cases len : bs.length = challengeBits S
  · rw [tapeVerifier,ite_eq_left len]
    refine Sends.verdict_delivers verifier_ne_prover peer bs ?_ (fun ms => ms.any (verifyMessages S bs)) rfl
    rw [len]
    exact projectedSession_sends S limit (zeroCoins S)
  · cases peer <;> simp [tapeVerifier,len,incoming,connect,sentValues,runAgainst]

/-- Replay agrees with the live endpoint for every tape and peer.
A malformed tape rejects before the first transfer. -/
theorem verifyTape_run {A : Type} (limit : Nat) (p : Endpoint Party Bool A) (bs : Message) :
    let v := tapeVerifier S limit
    verifyTape prover v (recordTape verifier prover (fun _ : Unit => v) p bs ()) = (runAgainst verifier prover (v bs) p).any Prod.fst := by
  dsimp only [recordTape,verifyTape,tapeVerifier]
  split
  · exact LastInput.verdict verifier_ne_prover
      ((session_lastInput S limit (zeroCoins S)).supply bs) _ p
  · cases p <;> rfl

/-- Cutting the replies at public offsets gives the same decision
for every record, including malformed
tapes and interrupted frames, provided the budget test is retained. -/
theorem verifyTape_iff (limit : Nat) (bs xs : Message) :
    verifyTape prover (tapeVerifier S limit) (bs,xs) = true ↔
      bs.length = challengeBits S ∧
      ((Frame.replyBits 128 512 1536 S).splitExact xs).any (verifyMessages S bs) = true ∧
      Frame.budget 128 512 1536 S ≤ limit := by
  by_cases len : bs.length = challengeBits S
  case neg => cases xs <;> simp [verifyTape,tapeVerifier,len,fromInputs]
  obtain ⟨c,fit,rfl⟩ := challengeTape_complete S bs len
  rw [and_iff_right len,verifyTape,tapeVerifier_eq _ _ c fit,projectedVerifier,
    fromInputs_return,← checkBits_wire S c fit]
  have result : ∀ r : Option (Option (List Message)),
      (r.map fun ms => checkBits S (c,ms)).getD false = checkBits S (c,r.join) := by
    intro r
    cases r <;> rfl
  rw [result]
  refine List.any_splitExact xs (Frame.replyBits 128 512 1536 S)
    (fromInputs prover (projectedSession S limit c) xs).join (fun ms => checkBits S (c,some ms)) _ ?_
  intro ms pass
  obtain ⟨sizes,frames⟩ := checkBits_frames S c fit ms pass
  refine ⟨sizes,?_⟩
  rw [Option.join_eq_some_iff,projectedSession,Frame.budget_iff 128 512 1536 S ms sizes]
  exact Frame.read_consumed verifier_ne_prover (session_delimits S).1 _
    (session_read S c fit ms (Frame.consumed frames).length_eq.symm) frames limit xs

/-- The next block is uniform even given the entire verifier endpoint
up to this point. This includes counterfactual replies. Any event and
prediction computed by interacting with that prefix are allowed. -/
theorem tapeVerifier_fresh (limit n k : Nat) (space : n+k ≤ challengeBits S)
    (event : Endpoint Party Bool Bool → Prop)
    (guess : Endpoint Party Bool Bool → Message) (width : ∀ p, (guess p).length = k) :
    let past := fun bs => limitSends false (tapeVerifier S limit bs) n
    let tapes := seqs [false,true] (challengeBits S)
    2^k * hits tapes (fun bs => event (past bs) ∧ (bs.drop n).take k = guess (past bs)) =
      hits tapes (fun bs => event (past bs)) := by
  intro past tapes
  exact hits_predict n k _ space past (fun xs ys hx hy =>
    tapeVerifier_causal S limit xs ys hx hy n) event guess width

/-- A successful replay is equivalent to reaching a positive return
under some runtime schedule, even for an arbitrary bit peer. -/
theorem tapeVerifier_schedule {A : Type} (limit : Nat) (p : Endpoint Party Bool A) (bs : Message) :
    let v := tapeVerifier S limit
    verifyTape prover v (recordTape verifier prover (fun _ : Unit => v) p bs ()) = true ↔
      ∃ (ss : List Party) (guard : Delivery Party Bool → Bool),
        (executePrefix (peers verifier_ne_prover.symm p (v bs)) ss guard).2 verifier = .done true := by
  dsimp only
  rw [verifyTape_run]
  exact verifier_schedule _ _

end Deployed
end Constructions.FlockTyped
