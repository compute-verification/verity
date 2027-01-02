module

public import Proofs.Constructions.FlockTyped.RawTape
public import security.Proofs.Endpoint.Prefix
public import Proofs.Constructions.FlockTyped.SessionTablesLaw
public import Proofs.Constructions.FlockTyped.RequestLayout
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import security.Proofs.Endpoint.Framing

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

namespace Deployed
open Verity.Security Common
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

/-- Agreement on successful parses suffices for equality of decisions. -/
theorem any_parsed {T : Type} (x : Option T) (f g : T → Bool)
    (eq : ∀ m, x = some m → f m = g m) : x.any f = x.any g := by
  cases x with
  | none => rfl
  | some m => exact eq m rfl

theorem guarded_tables (sch : List Level) (S : Constraints) (cap : List (ByteDigest 64))
    (basis : BasisSums F128) (fs : List (Fold (ByteDigest 64) F128))
    (last : List (Said F128)) (word : List F128) (c : OpeningCoins F128)
    (o : Openings (ByteDigest 64)) (start : Carried F128 F128)
    (width : Nat → Level → Nat) (sent : Bool) :
    let ok := (checkFrom omega packing.pack low sch S cap basis fs last word c o start).2.1
    (ok && sent && opened sizedNode sizedLeaf 1536 width
      (sch.zip ((cap :: fs.map (·.cap)).zip ((requests (levelChallenges sch c)).map Prod.snd))) o) =
    (ok && opened sizedNode sizedLeaf 1536 width (checkedLevels low sch cap (fs.map (·.cap)) c) o && sent) := by
  dsimp only
  cases h : (checkFrom omega packing.pack low sch S cap basis fs last word c o start).2.1 with
  | false => rfl
  | true =>
    obtain ⟨rf,cf,_⟩ := checkFrom_shapes omega low packing.pack sch S cap basis fs last word c o start h
    rw [scheduled_levels sch cap _ c cf (by simp [rf,cf])]
    ac_rfl

theorem replayMessages_eq {S : Constraints} {ms : List Message} {m}
    (h : Replies.all (Format.session numberCodec 128 digestCodec 512 S).parse ms = some m) (c : SessionCoins F128 S) :
    replayMessages S ms m c =
      Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c := by
  rw [replayMessages, circuitLagrange_eq, circuitSkip_eq, circuitPacking_eq, Link.claims_eq mul_zero mul_one add_zero]
  simp only [Plain.replay, Plain.replayWith, finishTables_eq, Bool.and_true,
    Plain.checkWith, checkOpeningWith,
    Lanes.move_eq, Lanes.finish_eq, checkFrom_levels, checkPlainTables_eq h, (show (1 : Fin 2) ≠ 0 by decide),
    Fin.isValue, ↓reduceIte, guarded_tables]

section
variable (S : Constraints)

/-- The public request determines the challenge budget of reply i.
The contents of the i preceding replies are irrelevant. -/
def challengeBitsBefore (i : Nat) : Nat :=
  (((sessionRequest S (zeroCoins S)).repliesTo (List.replicate i [])).flatMap Prod.snd).length

/-- Exactly the available challenge bits after any given replies,
including when those replies are malformed. -/
theorem challenges_before (c : SessionCoins F128 S) (fit : c.Fit) (xs : List Message) :
    ((sessionRequest S c).repliesTo xs).flatMap Prod.snd =
      (challengeTape S c).take (challengeBitsBefore S xs.length) := by
  exact (Network.request_layout numberCodec 128 number_length S (zeroCoins_fit S) fit).repliesTo_take
    (Network.request_nonadaptive _ _ _ _) (xs := List.replicate xs.length []) (List.length_replicate ..)

/-- The initial table is fixed before any challenge. Later tables can
depend on exactly the bits released before their commitment frame. -/
def capHistory (S : Constraints) (w : Fin 2) : Nat → SessionCoins F128 S → Message
  | 0, _ => []
  | i+1, c => (challengeTape S c).take (challengeBitsBefore S (capFrame S w i))

theorem capHistory_released {S : Constraints} (w : Fin 2) (i : Nat) (c : SessionCoins F128 S)
    (fit : c.Fit) {xs : List Message} (len : xs.length = capFrame S w i) :
    ((sessionRequest S c).repliesTo xs).flatMap Prod.snd = capHistory S w (i+1) c := by
  rw [challenges_before _ _ fit,len,capHistory]

theorem checkBits_eq (c : SessionCoins F128 S) (ms : Option (List Message)) :
    checkBits S (c,ms) =
      (ms.bind (Replies.all (Format.session numberCodec 128 digestCodec 512 S).parse)).any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c := by
  rw [checkBits,wireNumber_eq,wireDigest_eq]
  dsimp only
  cases ms with
  | none => rfl
  | some xs =>
    simp only [Option.any_some,Option.bind_some]
    refine any_parsed _ _ _ fun m h => ?_
    exact replayMessages_eq h c

theorem projectedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 S) :
    (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst =
      checkBits S (c,projectedReplies S limit p c) := by
  rw [projectedVerifier,Endpoint.runAgainst_bind,projectedReplies]
  cases Endpoint.runAgainst verifier prover (projectedSession S limit c) p <;> rfl

/-- Parse the frames delivered by projection, consuming the full list. -/
def projectedExchange {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 S) :=
  (projectedReplies S limit p c).bind
    (Replies.all (Format.session numberCodec 128 digestCodec 512 S).parse)

/-- Replay is exact before introducing any tables or cryptographic assumptions. -/
theorem projectedVerifier_replay {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 S) :
    (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst =
      (projectedExchange S limit p c).any fun m =>
        Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c := by
  rw [projectedVerifier_record,checkBits_eq,projectedExchange]

/-- Changing the public budget can only remove a transcript containing
an oversized reply. Neither the challenges nor the peer need be honest. -/
theorem projectedReplies_budget {A : Type} (k n : Nat) (le : k ≤ n)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 S) (ms : List Message) :
    projectedReplies S k p c = some ms ↔
      projectedReplies S n p c = some ms ∧ ∀ m ∈ ms, m.length ≤ k := by
  exact (plainFraming S).budget verifier prover (sessionRequest S c) k n le p ms

/-- Against any bit prover, failed transport and failed parsing reject.
For a parsed reply the additional tests beyond the IOP are precisely the
two authentications, provided direct reads agree on the addressed rows.
This equality alone does not extract tables fixed before the challenges. -/
theorem projectedVerifier_iop {A : Type} (limit : Nat)
    (p : Endpoint Party Bool A) (c : SessionCoins F128 S)
    (initial : IOP.Codeword) (left right : Nat → IOP.Codeword)
    (same : ∀ m, projectedExchange S limit p c = some m →
      IOP.ReadsFrom low initial left m.first c.first m.openings.1 ∧
      IOP.ReadsFrom low initial right m.second c.second m.openings.2) :
    (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst =
      (projectedExchange S limit p c).any fun m =>
        let auth := IOP.authenticates low sizedNode sizedLeaf 1536 (schedule S.m) m.root
        IOP.accepts lagrange skip pinned packing omega low S
          ⟨initial,IOP.interpret left m.first,IOP.interpret right m.second⟩ c &&
        auth (m.first.opening.folds.map (·.cap)) c.first.opening m.openings.1 &&
        auth (m.second.opening.folds.map (·.cap)) c.second.opening m.openings.2 := by
  rw [projectedVerifier_replay S limit p c]
  refine any_parsed _ _ _ fun m h => ?_
  obtain ⟨first,second⟩ := same m h
  exact IOP.replay_eq_of_reads omega low lagrange skip pinned packing sizedNode sizedLeaf 1536
    m c initial left right first second

theorem verifier_schedule {A : Type} (p : Endpoint Party Bool A) (v : Endpoint Party Bool Bool) :
    (Endpoint.runAgainst verifier prover v p).any Prod.fst = true ↔
      ∃ (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool),
        (Endpoint.executePrefix (Endpoint.peers verifier_ne_prover.symm p v) ss guard).2 verifier =
          .done true := by
  let net := Endpoint.peers verifier_ne_prover.symm p v
  have idle : ∀ l, l ≠ verifier → l ≠ prover → ∃ x, net l = .done x :=
    fun l hv hp => Endpoint.peers_idle verifier_ne_prover.symm _ _ l hp hv
  rw [← Endpoint.runAgainst_return_iff idle]
  change _ ↔ (Endpoint.runAgainst verifier prover v p).map Prod.fst = some true
  cases Endpoint.runAgainst verifier prover v p <;> simp

/-- Acceptance in the extraction experiment is equivalent to reaching a
positive verifier return under some runtime schedule. Refusal can prevent
a return, but no choice of permissions can create a new positive return. -/
theorem projectedVerifier_schedule {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 S) :
    checkBits S (c,projectedReplies S limit p c) = true ↔
      ∃ (ss : List Party) (guard : Endpoint.Delivery Party Bool → Bool),
        (Endpoint.executePrefix (Endpoint.peers verifier_ne_prover.symm p (projectedVerifier S limit c)) ss guard).2 verifier =
          .done true := by
  rw [← projectedVerifier_record]
  exact verifier_schedule _ _

end

end Deployed
end Constructions.FlockTyped
