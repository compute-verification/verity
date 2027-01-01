module

public import Proofs.Constructions.FlockTyped.FieldSlices
public import Proofs.Constructions.FlockTyped.WireEquations
public import Proofs.Constructions.FlockTyped.ChallengeWidth
public import Proofs.Constructions.FlockTyped.OpeningLayout
public import Proofs.Constructions.FlockTyped.SessionChecks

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

def plainTableProgram (S : Constraints) (ms : List Message) (w : Fin 2) (ls : List (Level × Nat)) :=
  let (folds,reply) := plainIndices S ms w
  tableCheck (messageWidth ms) (ms.map List.length) false ls folds reply

def finishPlain (S : Constraints) (ms : List Message) (c : SessionCoins F128 S)
    (first second : Bool) (es : List (Equation F128)) :=
  let a := levelChallenges (schedule S.m) c.first.opening
  let b := levelChallenges (schedule S.m) c.second.opening
  let p := decision (es.length + es.length + 2)
    (plainTableProgram S ms 0 (queryLayout a)) (plainTableProgram S ms 1 (queryLayout b))
  let x := Sum.elim (equationInput first second es)
    (Sum.elim (Common.Word64.bit ∘ Frame.transcriptBits ms) (Sum.elim (queryWords a) (queryWords b)))
  Common.Word64.run p x 0 != 0

theorem finishPlain_eq (S : Constraints) (ms : List Message) (c : SessionCoins F128 S)
    (first second : Bool) (es : List (Equation F128)) :
    finishPlain S ms c first second es =
      sessionDecision (first && checkPlainTables S ms 0 (schedule S.m) c.first.opening)
        (second && checkPlainTables S ms 1 (schedule S.m) c.second.opening) es := by
  unfold finishPlain
  rw [decision_eq]
  change (checkEquations first second es &&
    checkPlainTables S ms 0 (schedule S.m) c.first.opening &&
    checkPlainTables S ms 1 (schedule S.m) c.second.opening) = _
  rw [checkEquations_eq]
  unfold sessionDecision
  ac_rfl

/-- Defer both table checks to finishPlain, where they share the transcript. -/
def replayMessages (S : Constraints) (ms : List Message)
    (m : SessionResponse (ByteDigest 64) F128 F128 S) (c : SessionCoins F128 S) :=
  Plain.replayWith lagrange skip pinned circuitPacking omega low S m c (schedule S.m)
    (finishPlain S ms c) (fun _ _ _ => true)

theorem replayMessages_eq {S : Constraints} {ms : List Message} {m}
    (h : (readSession numberCodec 128 digestCodec 512 S).all ms = some m) (c : SessionCoins F128 S) :
    replayMessages S ms m c =
      Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c := by
  rw [replayMessages, circuitPacking_eq]
  simp only [Plain.replay, Plain.replayWith, finishPlain_eq, Bool.and_true,
    Plain.checkWith, checkOpeningWith,
    Lanes.move_eq, Lanes.finish_eq, checkFrom_levels, checkPlainTables_eq h, (show (1 : Fin 2) ≠ 0 by decide),
    Fin.isValue, ↓reduceIte, guarded_tables]

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

def verifyMessages (drawn : Message) (ms : List Message) : Bool :=
  let S := constraints s
  decideFramed (sessionPhase wireNumber 128 wireDigest 512 S) (sessionChecks S).tests
    (replayMessages S ms) drawn ms

theorem messages_decision :
    verifyMessages constraints s =
      decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega sizedNode sizedLeaf 1536 low s := by
  funext drawn ms
  unfold verifyMessages decideSession
  rw [wireNumber_eq, wireDigest_eq]
  apply decideFramed_eq (session_exact (constraints s)) (sessionChecks (constraints s))
  intro m h c
  rw [replayMessages_eq h, Plain.flock_eq lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low constraints s]

end Deployed
end Constructions.FlockTyped
