module

public import Proofs.Constructions.FlockTyped.QueryBatch
public import Proofs.Constructions.FlockTyped.WireCaps
import Mathlib.Data.List.Forall2

/-! Authenticate all levels while retaining the suffix for the masked opening. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Circuit Rounds Constructions.FlockTyped.Frame

variable {n : Nat}

def SameLevel (raw : Level × Block n × List Nat)
    (typed : Level × List (ByteDigest 64) × List Nat) : Prop :=
  raw.1 = typed.1 ∧ raw.2.2 = typed.2.2 ∧
  SameCap (n := n) raw.2.1 typed.2.1

/-- Use the schedule and challenge positions computed by checkFrom for
both representations. No equality of their lengths is needed. -/
theorem SameLevel.zip {caps : List (Block n)} {roots : List (List (ByteDigest 64))}
    (matchCaps : List.Forall₂ (SameCap (n := n)) caps roots)
    (schedule : List Level) (positions : List (List Nat)) :
    List.Forall₂ (SameLevel (n := n))
      (schedule.zip (caps.zip positions)) (schedule.zip (roots.zip positions)) := by
  induction matchCaps generalizing schedule positions with
  | nil => simp
  | cons h _ ih =>
    cases schedule with
    | nil => exact .nil
    | cons lv rest =>
      cases positions with
      | nil => exact .nil
      | cons ps tail => exact .cons ⟨rfl,rfl,h⟩ (ih rest tail)


/-- Match the default empty answer of opened. The opening shape check
independently requires the scheduled number of levels. -/
def checkLevel (width : Nat → Level → Nat) (j count : Nat)
    (level : Level × Block n × List Nat) (reply : (buffer n).Pos → Bool) : Bool :=
  let (lv,roots,pos) := level
  if j < count then
    if h : j ≤ n then
      let s := (seek j h (Frame.queried 512 n)).run @BoolGate.eval id reply
      (remaining s).any (batchDecision (n := n) lv (width j lv) pos roots)
    else false
  else fieldCount n (buffer n) roots == some (2^lv.cap) && pos.isEmpty

theorem checkLevel_eq (width : Nat → Level → Nat) (j : Nat)
    {raw : Level × Block n × List Nat} {typed : Level × List (ByteDigest 64) × List Nat}
    (same : SameLevel (n := n) raw typed) (m : Message) (fit : m.length ≤ n)
    (o : Openings (ByteDigest 64)) (t : Message)
    (ok : (Format.queries digestCodec 512).read m = some (o,t)) :
    checkLevel (n := n) width j o.length raw (delivered n m) =
      pathsAt sizedNode sizedLeaf 1536 (width j typed.1) typed.1 typed.2.1 typed.2.2
        (o.getD j ⟨[],[],[]⟩) := by
  obtain ⟨lv,roots,pos⟩ := typed
  obtain ⟨l,c,is⟩ := raw
  obtain ⟨rfl,rfl,cap,hc,rfl,capOk⟩ := same
  rw [Format.queries_eq] at ok
  by_cases hj : j < o.length
  · have le := (Format.listSize_eq m fit o t ok).2
    have bound : j ≤ n := by omega
    obtain ⟨b,u,hb,read,eq⟩ := (Format.suffix_queried Format.suffix_digest).seek
      (advances_queried 512 n) m fit o t ok j bound o[j] (List.getElem?_eq_getElem hj)
    simp only [checkLevel, hj, ↓reduceIte, bound, eq, Option.any_some,
      List.getD_eq_getElem?_getD, List.getElem?_eq_getElem hj, Option.getD_some]
    exact (batchProgram_eq _ _ _ _ _).trans (checkBatch_eq _ _ _ cap b hc hb roots [] capOk o[j] u read)
  · have count : fieldCount n (buffer n) (fields n 512 (delivered n cap)) = some roots.length := by
      rw [Format.fixedList, Format.fields_eq] at capOk
      unfold fields
      rw [Format.suffix_digest.fieldCount _ cap hc, capOk]
      rfl
    simp only [checkLevel, hj, ↓reduceIte, count, List.getD_eq_getElem?_getD,
      List.getElem?_eq_none (Nat.le_of_not_gt hj), Option.getD_none]
    cases is <;> simp [pathsAt]

end Constructions.FlockTyped.Deployed
