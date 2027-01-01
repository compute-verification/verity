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

variable (width : Nat → Level → Nat) (raw : List (Level × Block n × List Nat))
    (typed : List (Level × List (ByteDigest 64) × List Nat))

def checkLevels (reply : (buffer n).Pos → Bool) :
    Option (Bool × ((buffer n).Pos → Bool)) := do
  let rest ← remaining ((Frame.queries 512 n).run @BoolGate.eval id reply)
  let count ← listSize n reply
  return (raw.zipIdx.all fun (l,j) => checkLevel (n := n) width j count l reply, rest)

theorem checkLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) :
    checkLevels (n := n) width raw (delivered n m) =
      ((Format.queries digestCodec 512).read m).map fun (o,t) =>
        (opened sizedNode sizedLeaf 1536 width typed o, delivered n t) := by
  have eq := (advances_queries 512 n m fit).1
  rw [← Format.suffix_queries Format.suffix_digest m] at eq
  unfold checkLevels
  rw [eq]
  cases ok : (Format.queries digestCodec 512).read m with
  | none => rfl
  | some pair =>
    obtain ⟨o,t⟩ := pair
    have read := ok
    rw [Format.queries_eq] at read
    rw [(Format.listSize_eq m fit o t read).1]
    have checks :
        raw.zipIdx.map (fun (l,j) => checkLevel (n := n) width j o.length l (delivered n m)) =
        typed.zipIdx.map (fun ((lv,cp,ps),j) => pathsAt sizedNode sizedLeaf 1536 (width j lv)
          lv cp ps (o.getD j ⟨[],[],[]⟩)) := by
      refine List.ext_getElem (by simp [same.length_eq]) ?_
      intro j hj hk
      simp only [List.length_map, List.length_zipIdx] at hj hk
      simp only [List.getElem_map, List.getElem_zipIdx, Nat.zero_add]
      exact checkLevel_eq width j (same.get hj hk) m fit o t ok
    have all := congrArg (fun xs : List Bool => xs.all id) checks
    simp only [List.all_map, Function.comp_def,id_eq] at all
    simp [all, opened]

private theorem rest_fits (m : Message) (fit : m.length ≤ n)
    (o : Openings (ByteDigest 64)) (t : Message)
    (ok : (Format.queries digestCodec 512).read m = some (o,t)) : t.length ≤ n := by
  apply (advances_queries 512 n m fit).2
  rw [← Format.suffix_queries Format.suffix_digest m, ok]
  rfl

/-- A plain reply must end here. No trailing bit, even zero, is padding. -/
def plainLevels (reply : (buffer n).Pos → Bool) : Bool :=
  (checkLevels (n := n) width raw reply).any fun (pass,t) =>
    pass && exhausted n t

theorem plainLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) :
    plainLevels (n := n) width raw (delivered n m) =
      ((Format.queries digestCodec 512).codec.decode m).any
        (fun o => opened sizedNode sizedLeaf 1536 width typed o) := by
  dsimp only [plainLevels, Format.codec]
  rw [checkLevels_eq width raw typed same m fit]
  cases ok : (Format.queries digestCodec 512).read m with
  | none => rfl
  | some pair =>
    obtain ⟨o,t⟩ := pair
    have ht := rest_fits m fit o t ok
    simp only [Option.map_some, Option.any_some, exhausted_eq t ht]
    cases t <;> simp

/-- This checks table authentication and the framing of the inner reply.
The inner algebra and the pad openings have their own checks. -/
def maskedLevels (reply : (buffer n).Pos → Bool) : Bool :=
  (checkLevels (n := n) width raw reply).any fun (pass,t) =>
    pass && (complete (innerReply 128 512 n)).run @BoolGate.eval id t 0

theorem maskedLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) :
    maskedLevels (n := n) width raw (delivered n m) =
      ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode m).any
        (fun o => opened sizedNode sizedLeaf 1536 width typed o.table) := by
  have parse := Format.masked_opening_parse m fit
  rw [show Frame.maskedReply 128 512 n = Program.seq (Frame.queries 512 n)
      (Frame.next (innerReply 128 512 n)) from rfl,
    ((advances_queries 512 n).seq (advances_inner 128 512 n)).complete m fit,
    ← Format.suffix_queries Format.suffix_digest m] at parse
  unfold maskedLevels
  rw [checkLevels_eq width raw typed same m fit]
  cases ok : (Format.queries digestCodec 512).read m with
  | none =>
    rw [ok] at parse
    simp at parse
    rw [parse]
    rfl
  | some pair =>
    obtain ⟨o,t⟩ := pair
    have ht := rest_fits m fit o t ok
    rw [ok] at parse
    simp only [Option.map_some, Option.bind_some] at parse
    simp only [Option.map_some, Option.any_some, (advances_inner 128 512 n).complete t ht, parse]
    cases hd : (Format.maskedReply numberCodec 128 digestCodec 512).codec.decode m with
    | none => simp
    | some y =>
      have e : y.table = o := by
        rw [Format.maskedReply_eq] at hd
        simp only [Format.codec, Format.maskedOpenings, Format.map, Format.pair, ok,
          Option.bind_some] at hd
        split at hd
        · rename_i z hz
          obtain ⟨_,pair,eq⟩ := Option.map_eq_some_iff.mp hz
          obtain ⟨_,_,ep⟩ := Option.map_eq_some_iff.mp pair
          cases ep
          cases hd
          exact congrArg (fun a => a.1.table) eq.symm
        · contradiction
      simp [e]

end Constructions.FlockTyped.Deployed
