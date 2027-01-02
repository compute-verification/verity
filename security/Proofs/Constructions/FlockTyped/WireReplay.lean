module

public import Proofs.Constructions.FlockTyped.RawTape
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
open Verity.Security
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

theorem native_plain_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyPlain constraints s =
    decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      sizedNode sizedLeaf 1536 low s := by
  simpa only [pathProgram_eq] using plain_decision D commit constraints s

theorem messages_decision :
    verifyMessages (constraints s) =
      decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega sizedNode sizedLeaf 1536 low s := by
  funext drawn ms
  unfold verifyMessages decideSession
  rw [wireNumber_eq,wireDigest_eq,Replies.session_eq]
  apply decideFramed_eq (plain_width _) (plainFraming _).correct
  intro m h c
  rw [replayMessages_eq h, Plain.flock_eq lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low constraints s]

end Deployed
end Constructions.FlockTyped
