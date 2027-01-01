module
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import Proofs.Constructions.EndpointInput

public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

namespace Phase
theorem supply_receiveUntil {A : Type} (stop : A) (f : Option Message → Endpoint Party Bool A)
    (complete : Message → Bool) (n : Nat) (pre bs : Message) :
    supply stop (receiveUntil complete n pre >>= f) bs =
      (receiveUntil complete n pre >>= fun m => supply stop (f m) bs) := by
  induction n generalizing pre with
  | zero => rfl
  | succ n ih =>
    rw [receiveUntil]
    split
    · rfl
    · exact congrArg (Endpoint.recv prover) (funext fun _ => ih _)

/-- Framing consumes inputs only. It cannot use the challenge tape. -/
theorem supply_requestBits (limit : Nat) (checks : List Frame.Check)
    (ts : List Move) (xs ys : List Message) (widths : xs.map List.length = ys.map List.length) :
    supply none (requestBits ts (checks.map (receiveChecked limit)) xs) ys.flatten =
      requestBits ts (checks.map (receiveChecked limit)) ys := by
  induction ts generalizing checks xs ys with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | draw w =>
      cases xs <;> cases ys <;> simp at widths
      · rfl
      · rename_i x xs y ys
        rw [requestBits_draw,requestBits_draw,List.flatten_cons,
          supply_sendAll _ _ _ _ _ widths.1,ih _ _ _ widths.2]
    | send =>
      cases checks with
      | nil => rfl
      | cons check checks =>
        rw [List.map_cons,requestBits_send,requestBits_send,receiveChecked,supply_receiveUntil]
        congr 1
        funext m
        cases m with
        | none => rfl
        | some m =>
          exact (supply_return none _ (Option.map (m :: ·)) _).trans
            (congrArg (fun p : Endpoint Party Bool (Option (List Message)) =>
              p >>= fun ms => .done (ms.map (m :: ·))) (ih checks xs ys widths))

theorem sends_receiveUntil {A : Type} (ok : A → Prop) (f : Option Message → Endpoint Party Bool A)
    (complete : Message → Bool) (n : Nat) (pre : Message) (size : Nat)
    (after : ∀ m, Sends ok (f m) size) :
    Sends ok (receiveUntil complete n pre >>= f) size := by
  induction n generalizing pre with
  | zero => exact after _
  | succ n ih =>
    rw [receiveUntil]
    split
    · exact after _
    · exact fun _ => ih _

theorem sends_requestBits (limit : Nat) (checks : List Frame.Check)
    (ts : List Move) (ds : List Message) (count : ds.length = drawCount ts) :
    Sends (fun x => x.isSome) (requestBits ts (checks.map (receiveChecked limit)) ds) ds.flatten.length := by
  induction ts generalizing checks ds with
  | nil =>
    have h : ds = [] := List.length_eq_zero_iff.mp count
    subst ds
    exact fun _ => rfl
  | cons t ts ih =>
    cases t with
    | draw w =>
      rw [drawCount_draw] at count
      cases ds with
      | nil => simp at count
      | cons d ds =>
        rw [requestBits_draw,List.flatten_cons,List.length_append]
        exact (ih checks ds (Nat.succ.inj count)).sendAll prover d
    | send =>
      cases checks with
      | nil => exact fun h => by cases h
      | cons check checks =>
        rw [List.map_cons,requestBits_send,receiveChecked]
        apply sends_receiveUntil
        intro x
        cases x with
        | none => exact fun h => by cases h
        | some m =>
          exact (ih checks ds count).return_map (Option.map (m :: ·)) (by simp)

end Phase

namespace Deployed
variable (S : Constraints)

theorem tapeSession_eq (limit : Nat) (bs : Message) (len : bs.length = challengeBits S) :
    tapeSession S limit bs = projectedSession S limit (completeCoins numberCodec 128 S bs) := by
  obtain ⟨hc,eq,_⟩ := challengeTape_complete S bs len
  have fit := session_fit S _ hc
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S
  have law := Phase.supply_requestBits limit (sessionChecks S).tests (sessionTurns S 128)
    (sessionDraws numberCodec 128 (zeroCoins S)) (sessionDraws numberCodec 128 (completeCoins numberCodec 128 S bs))
    ((widths _ (zeroCoins_fit S)).trans (widths _ fit).symm)
  unfold challengeTape at eq
  rw [eq] at law
  rw [tapeSession,← session_endpoint S limit _ (zeroCoins_fit S),← session_endpoint S limit _ fit]
  exact law

theorem tapeSession_prefix (limit : Nat) (bs : Message) (n : Nat) :
    limitSends none (tapeSession S limit bs) n = tapeSession S limit (bs.take n) :=
  limitSends_supply ..

/-- Against any peer, at most this many sends. A complete response
requires every challenge bit to have been delivered. -/
theorem projectedSession_sends (limit : Nat) (c : SessionCoins _root_.Flock.F128 S) (fit : c.Fit) :
    Sends (fun x => x.isSome) (projectedSession S limit c) (challengeBits S) := by
  rw [← session_endpoint S limit c fit,← challengeTape_length S c fit]
  exact Phase.sends_requestBits limit (sessionChecks S).tests (sessionTurns S 128)
    (sessionDraws numberCodec 128 c) (by
      rw [← draws_back numberCodec 128 S c fit,drawsIn_length])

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
  change limitSends (f none) (tapeSession shape limit bs >>= fun ms => .done (f ms)) n = _
  rw [limitSends_return,tapeSession_prefix]
  exact (projectedSession_sends shape limit _ (zeroCoins_fit shape)).short none (bs.take n)
    (by rw [List.length_take];omega) f (by rintro (_|m) <;> simp)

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
    let p := projectedSession shape limit (zeroCoins shape)
    have sends : Sends (fun x => x = true) (p >>= fun ms => .done (f ms)) bs.length := by
      rw [len]
      exact (projectedSession_sends shape limit _ (zeroCoins_fit shape)).return_map f
        (by rintro (_|m) <;> simp [f,checkBits])
    have eq : tapeVerifier C s least limit bs =
        supply (f none) (p >>= fun ms => .done (f ms)) bs := by
      rw [tapeVerifier_eq C s least limit bs len,projectedVerifier,
        ← tapeSession_eq shape limit bs len,supply_return]
      rfl
    rw [eq]
    obtain ⟨pre,all⟩ := sends.delivered (a := verifier) (b := prover) (by decide) _ peer (f none) bs
    exact ⟨pre,fun r h => all true r h rfl⟩
  · cases peer <;> simp [tapeVerifier,len,incoming,connect,receivedBy,runAgainst]

end Deployed
end Constructions.FlockTyped
