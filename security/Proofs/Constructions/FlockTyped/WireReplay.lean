module

public import Proofs.Constructions.FlockTyped.WireEquations
public import Proofs.Constructions.FlockTyped.OpeningLayout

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

theorem decideBy_congr {C R : Type} {draws : Draws C} {replies : Replies R}
    {f g : R → C → Bool} {drawn : Message} {ms : List Message}
    (same : ∀ r, replies.all ms = some r → ∀ c, f r c = g r c) :
    decideBy draws replies f drawn ms = decideBy draws replies g drawn ms := by
  unfold decideBy
  cases draws.all drawn with
  | none => rfl
  | some c =>
    cases h : replies.all ms with
    | none => rfl
    | some r => exact same r h c

namespace Deployed
open Verity.Security
open _root_.Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

def replayMessages (S : Constraints) (ms : List Message)
    (m : SessionResponse (ByteDigest 64) F128 F128 S) (c : SessionCoins F128 S) :=
  Plain.replayWith lagrange skip pinned packing omega low S m c (schedule S.m) checkEquations
    fun w _ levels => checkPlainTables S ms w (schedule S.m) (levels.map (·.2.2))

theorem replayMessages_eq {S : Constraints} {ms : List Message} {m}
    (h : (readSession numberCodec 128 digestCodec 512 S).all ms = some m) (c : SessionCoins F128 S) :
    replayMessages S ms m c =
      Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low S m c := by
  simp only [replayMessages, Plain.replay, Plain.replayWith, Arithmetic.reload, checkEquations_eq,
    Circuit.Program.deserialize_serialize, Plain.checkWith, checkOpeningWith,
    Lanes.move_eq, Lanes.finish_eq, checkFrom_levels, checkPlainTables_eq h, (show (1 : Fin 2) ≠ 0 by decide),
    Fin.isValue, ↓reduceIte, checkedLevels_positions]

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

def verifyMessages (drawn : Message) (ms : List Message) : Bool :=
  let S := constraints s
  decideBy (readSessionCoins numberCodec 128 S) (readSession numberCodec 128 digestCodec 512 S)
    (fun m c => (replayMessages S ms m c).getD false) drawn ms

theorem messages_decision :
    verifyMessages constraints s =
      decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing
        omega sizedNode sizedLeaf 1536 low s := by
  funext drawn ms
  unfold verifyMessages decideSession
  apply decideBy_congr
  intro m h c
  rw [replayMessages_eq h, Plain.flock_eq lagrange skip pinned packing omega sizedNode
    sizedLeaf 1536 low constraints s]
  rfl

end Deployed
end Constructions.FlockTyped
