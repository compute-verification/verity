module

public import Proofs.Constructions.FlockTyped.RawTape
public import security.Proofs.Endpoint.Prefix
public import Proofs.Constructions.FlockTyped.SessionTablesLaw
public import Proofs.Constructions.FlockTyped.ChallengeTape

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

private theorem zip_positions {I F C L D P : Type} (cap : F → D) (pos : I × F × C → P)
    (last : P) (is : List I) (fs : List F) (cs : List C) (sch : List L) (root : D) :
    let steps := is.zip (fs.zip cs)
    let levels := sch.zip ((root :: steps.map (fun x => cap x.2.1)).zip (steps.map pos ++ [last]))
    sch.zip ((root :: fs.map cap).zip (levels.map (·.2.2))) = levels := by
  induction is generalizing fs cs sch root with
  | nil => cases sch <;> simp
  | cons i is ih =>
    cases sch with
    | nil => simp
    | cons l sch =>
      cases fs with
      | nil => simp
      | cons f fs =>
        cases cs with
        | nil => simp
        | cons c cs =>
          simpa only [List.zip_cons_cons, List.map_cons, List.cons_append, List.cons.injEq, true_and]
            using congrArg (List.cons (l, root, pos (i,f,c))) (ih fs cs sch (cap f))

theorem checkedLevels_positions {E A D : Type} (low : E → Nat) (sch : List Level)
    (root : List D) (fs : List (Fold D A)) (c : OpeningCoins E) :
    sch.zip ((root :: fs.map (·.cap)).zip ((checkedLevels low sch root fs c).map (·.2.2))) =
      checkedLevels low sch root fs c :=
  zip_positions (fun f => f.cap) (fun z => positions low (sch.getD z.1 noLevel) z.2.2.query.queries)
    (positions low (sch.getD (sch.length - 1) noLevel) c.query.queries)
    (List.range (sch.length - 1)) fs c.folds sch root

namespace Deployed
open Verity.Security Rounds.Execution Common
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

/-- Agreement on successful parses suffices for equality of decisions. -/
theorem any_parsed {T : Type} (x : Option T) (f g : T → Bool)
    (eq : ∀ m, x = some m → f m = g m) : x.any f = x.any g := by
  cases x with
  | none => rfl
  | some m => exact eq m rfl

theorem scheduled_levels (sch : List Level) (cap : List (ByteDigest 64))
    (fs : List (Fold (ByteDigest 64) F128)) (c : OpeningCoins F128)
    (rf : fs.length = sch.length - 1) (cf : c.folds.length = sch.length - 1) :
    sch.zip ((cap :: fs.map (·.cap)).zip ((requests (levelChallenges sch c)).map Prod.snd)) =
      checkedLevels low sch cap fs c := by
  rw [requests_positions sch cap fs c rf cf, checkedLevels_positions]

theorem guarded_tables (sch : List Level) (S : Constraints) (cap : List (ByteDigest 64))
    (basis : BasisSums F128) (fs : List (Fold (ByteDigest 64) F128))
    (last : List (Said F128)) (word : List F128) (c : OpeningCoins F128)
    (o : Openings (ByteDigest 64)) (start : Carried F128 F128)
    (width : Nat → Level → Nat) (sent : Bool) :
    let ok := (checkFrom omega packing.pack low sch S cap basis fs last word c o start).2.1
    (ok && sent && opened sizedNode sizedLeaf 1536 width
      (sch.zip ((cap :: fs.map (·.cap)).zip ((requests (levelChallenges sch c)).map Prod.snd))) o) =
    (ok && opened sizedNode sizedLeaf 1536 width (checkedLevels low sch cap fs c) o && sent) := by
  dsimp only
  cases h : (checkFrom omega packing.pack low sch S cap basis fs last word c o start).2.1 with
  | false => rfl
  | true =>
    obtain ⟨rf,cf,_⟩ := checkFrom_shapes omega low packing.pack sch S cap basis fs last word c o start h
    rw [scheduled_levels sch cap fs c rf cf]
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

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

/-- Both repetitions use the arithmetic programs and the same
path verifier as masked Flock. The readers are shared, so the equality
also covers interrupted exchanges and malformed draws or replies. -/
theorem plain_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyPlain constraints s pathProgram =
    decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      sizedNode sizedLeaf 1536 low s := by
  have same (m c) := Plain.replay_authenticate lagrange skip pinned packing omega sizedNode sizedLeaf
    1536 low (constraints s) m c (schedule (constraints s).m) pathProgram_agrees
  simp only [verifyPlain, ← Replies.session_eq, same, Plain.flock_eq lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low constraints s,
    decideSession]

/-- Running the framing circuits and both table checks on the delivered bits
agrees with ordinary message replay, even for malformed tapes or replies. -/
theorem verifyMessages_eq :
    verifyMessages (constraints s) = verifyPlain constraints s pathProgram := by
  funext drawn ms
  unfold verifyMessages verifyPlain
  rw [wireNumber_eq,wireDigest_eq]
  apply decideFramed_eq (plain_width _) (plainFraming _).correct
  intro m h c
  rw [replayMessages_eq h, Plain.replay_authenticate lagrange skip pinned packing omega sizedNode sizedLeaf
    1536 low (constraints s) m c (schedule (constraints s).m) pathProgram_agrees]

section
variable (S : Constraints)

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

/-- The standalone reader receives a separate challenge string. On
well-shaped challenges its verdict agrees on arbitrary reply bytes. -/
theorem checkBits_wire (c : SessionCoins F128 S) (fit : c.Fit) (ms : Option (List Message)) :
    checkBits S (c,ms) =
      ms.any (verifyMessages S (challengeTape S c)) := by
  cases ms with
  | none => rfl
  | some xs =>
    simp only [checkBits,Option.any_some,verifyMessages,wireNumber_eq,wireDigest_eq]
    exact (decideFramed_of_read (plain_width _) (plainFraming _).correct
      (decode_challengeTape S c fit) xs (replayMessages S xs)).symm

theorem projectedVerifier_record {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 S) :
    (Endpoint.runAgainst verifier prover (projectedVerifier S limit c) p).any Prod.fst =
      checkBits S (c,projectedReplies S limit p c) := by
  rw [projectedVerifier,Endpoint.runAgainst_bind,projectedReplies]
  cases Endpoint.runAgainst verifier prover (projectedSession S limit c) p <;> rfl

/-- Replay the delivered messages with the native verifier. The peer may
stop at any bit or produce malformed replies. -/
theorem projectedVerifier_native {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 (constraints s)) (fit : c.Fit) :
    (Endpoint.runAgainst verifier prover (projectedVerifier (constraints s) limit c) p).any Prod.fst =
      (projectedReplies (constraints s) limit p c).any
        (verifyPlain constraints s nativePath (challengeTape (constraints s) c)) := by
  rw [projectedVerifier_record,checkBits_wire _ c fit,verifyMessages_eq constraints s,pathProgram_eq]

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
        let links := fun i => (link S c.points i).lift (A := F128)
        let auth := IOP.authenticates omega low lagrange skip pinned packing sizedNode sizedLeaf 1536 m.root links
        IOP.accepts lagrange skip pinned packing omega low S
          ⟨initial,IOP.interpret left m.first,IOP.interpret right m.second⟩ c &&
        auth m.first c.first m.openings.1 && auth m.second c.second m.openings.2 := by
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
