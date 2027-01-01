module
public import Proofs.Constructions.FlockTyped.MaskedChallengeTape
public import Proofs.Constructions.FlockTyped.MaskedProverBits
public import Proofs.Constructions.FlockTyped.TapePrefix
public import Proofs.Constructions.ChallengeBits

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint
open _root_.Flock (F128)

variable (S : Constraints)

/-- Supply the public request with the actual challenge bits. Only the
order and frame readers come from the zero challenges. -/
theorem supply_masked (limit : Nat) (c : MaskedSessionCoins F128 S) (fit : c.Fit) :
    supply none (projectedMaskedSession S limit (zeroMaskedCoins S)) (maskedChallengeTape S c) =
      projectedMaskedSession S limit c := by
  have widths := maskedSessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back S
  rw [← masked_session_endpoint S limit _ (zeroMaskedCoins_fit S),← masked_session_endpoint S limit _ fit,
    maskedChallengeTape_eq S c fit,masked_session_frames]
  exact Phase.supply_requestBits limit (maskedFraming S).tests (maskedSessionTurns S 128)
    (maskedSessionDraws numberCodec 128 (zeroMaskedCoins S)) (maskedSessionDraws numberCodec 128 c)
    ((widths _ (zeroMaskedCoins_fit S)).trans (widths _ fit).symm)

theorem projectedMaskedSession_sends (limit : Nat) :
    Sends (fun x => x.isSome) (projectedMaskedSession S limit (zeroMaskedCoins S)) (maskedChallengeBits S) := by
  apply sends_readFrames (fun _ reader => reader) (p := Network.maskedRequest numberCodec 128 S (zeroMaskedCoins S))
    (fs := (maskedFraming S).tests.map (Frame.receiveChecked prover limit))
  · intro l reader h
    obtain ⟨check,_,rfl⟩ := List.mem_map.mp h
    exact sends_receiveUntil prover _ _ _
  · intro answer
    rw [masked_sends]
    rfl

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least limit : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "widthV" => maskedChallengeBits (shape)
local notation "request" => projectedMaskedSession (shape) limit (zeroMaskedCoins (shape))

/-- Reject a malformed random tape before any transfer. -/
def maskedTapeVerifier (bs : Message) : Endpoint Party Bool Bool :=
  if bs.length = widthV then
    supply none (request) bs >>= fun ms => .done (ms.any (verifyMaskedMessages setup s bs))
  else .done false

/-- Replay the same endpoint, supplying only the actual received bits. -/
def verifyMaskedTape (t : Message × Message) : Bool :=
  (fromInputs prover (maskedTapeVerifier C s least limit t.1) t.2).getD false

theorem maskedTapeVerifier_eq (c : MaskedSessionCoins F128 (shape)) (fit : c.Fit) :
    maskedTapeVerifier C s least limit (maskedChallengeTape (shape) c) =
      projectedMaskedVerifier setup s limit c := by
  rw [maskedTapeVerifier,ite_eq_left (maskedChallengeTape_length _ _ fit),supply_masked _ _ _ fit]
  rfl

theorem verifyMaskedTape_eq (c : MaskedSessionCoins F128 (shape)) (fit : c.Fit) (xs : Message) :
    verifyMaskedTape C s least limit (maskedChallengeTape (shape) c,xs) =
      checkMaskedProverBits C s least limit c xs := by
  simp only [verifyMaskedTape,maskedTapeVerifier_eq C s least limit c fit,projectedMaskedVerifier,
    fromInputs_return,checkMaskedProverBits]
  cases fromInputs prover (projectedMaskedSession (shape) limit c) xs <;> rfl

/-- The verifier keeps its whole tape private and logs only inputs actually delivered. -/
def recordMaskedTape {A : Type} (p : Endpoint Party Bool A) (bs : Message) (_ : Unit) :=
  (bs,incoming verifier prover (maskedTapeVerifier C s least limit bs) p)

theorem verifyMaskedTape_run {A : Type} (p : Endpoint Party Bool A) (bs : Message) :
    verifyMaskedTape C s least limit (recordMaskedTape C s least limit p bs ()) =
      (runAgainst verifier prover (maskedTapeVerifier C s least limit bs) p).any Prod.fst := by
  by_cases len : bs.length = widthV
  · obtain ⟨h,eq,_⟩ := maskedChallengeTape_complete (shape) bs len
    have fit := fit_maskedSession h
    rw [← eq,recordMaskedTape,verifyMaskedTape_eq _ _ _ _ _ fit,maskedTapeVerifier_eq _ _ _ _ _ fit]
    exact checkMaskedProverBits_eq C s least limit p _ fit
  · cases p <;> simp [recordMaskedTape,verifyMaskedTape,maskedTapeVerifier,len,incoming,connect,
      sentValues,runAgainst,fromInputs]

theorem maskedTapeVerifier_delivers {A : Type} (bs : Message) (p : Endpoint Party Bool A) :
    let v := maskedTapeVerifier C s least limit bs
    let seen := incoming prover verifier p v
    seen <+: bs ∧ (∀ rest, runAgainst verifier prover v p = some (true,rest) → seen = bs) := by
  by_cases len : bs.length = widthV
  · have sends := projectedMaskedSession_sends (shape) limit
    rw [← len] at sends
    rw [maskedTapeVerifier,ite_eq_left len]
    exact sends.verdict_delivers verifier_ne_prover p bs (fun ms => ms.any (verifyMaskedMessages setup s bs)) rfl
  · cases p <;> simp [maskedTapeVerifier,len,incoming,connect,sentValues,runAgainst]

theorem maskedTapeVerifier_prefix (bs : Message) (len : bs.length = widthV)
    (n : Nat) (few : n < widthV) :
    limitSends false (maskedTapeVerifier C s least limit bs) n =
      (supply none (request) (bs.take n) >>= fun _ => .done false) := by
  rw [maskedTapeVerifier,ite_eq_left len]
  exact (projectedMaskedSession_sends (shape) limit).verdict_prefix
    (fun ms => ms.any (verifyMaskedMessages setup s bs)) rfl bs n few

/-- Even conditioning on the endpoint through its first n sends, the
next k bits are uniform. This includes all possible prover replies. -/
theorem maskedTapeVerifier_fresh (n k : Nat) (space : n+k ≤ widthV)
    (event : Endpoint Party Bool Bool → Prop)
    (guess : Endpoint Party Bool Bool → Message) (width : ∀ p, (guess p).length = k) :
    let past := fun bs => limitSends false (maskedTapeVerifier C s least limit bs) n
    let tapes := seqs [false,true] (widthV)
    2^k * hits tapes (fun bs => event (past bs) ∧ (bs.drop n).take k = guess (past bs)) =
      hits tapes (fun bs => event (past bs)) := by
  intro past tapes
  refine hits_predict n k _ space past ?_ event guess width
  intro xs ys hx hy same
  by_cases few : n < widthV
  · unfold past
    rw [maskedTapeVerifier_prefix C s least limit xs hx n few,maskedTapeVerifier_prefix C s least limit ys hy n few,same]
  · rw [List.take_of_length_le (by omega : xs.length ≤ n),List.take_of_length_le (by omega : ys.length ≤ n)] at same
    rw [same]

end Constructions.FlockTyped.Deployed
