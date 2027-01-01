module

public import Proofs.Constructions.FlockTyped.Authenticate
import Mathlib.Data.List.Forall2

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Rounds Common Verity.Circuit Word64 Constructions.FlockTyped.Frame
open scoped Program

variable {n : Nat} (width : Nat → Level → Nat) (raw : List (LevelData n))
    (typed : List (Level × List (ByteDigest 64) × List Nat))

def tableProgram (n : Nat) (masked : Bool) (width : Nat → Level → Nat)
    (ps : List (CapReader n)) (ls : List (Level × Nat)) :
    Code ((levelPorts n ps.length ls).sum (buffer n)) Limb :=
  let reader := if masked then Frame.maskedReply 128 512 n else Frame.queries 512 n
  guardBits (.ret (.right _ (.id _)) ≫ complete reader) (levelsProgram n width 0 ps ls)

def tableDecision (masked : Bool) (width : Nat → Level → Nat) (ms : List (CapMessage n))
    (rs : List (Level × List Nat)) (reply : (buffer n).Pos → Bool) : Bool :=
  Word64.run (tableProgram n masked width (ms.map Prod.fst) (tableLayout rs))
    (Word64.bit ∘ Sum.elim (levelBits ms rs) reply) 0 != 0

def parsedTables (masked : Bool) (width : Nat → Level → Nat) (raw : List (LevelData n))
    (m : Message) : Bool :=
  let reader := if masked then Frame.maskedReply 128 512 n else Frame.queries 512 n
  (complete reader).run @BoolGate.eval id (delivered n m) 0 &&
    (raw.zipIdx.all fun (l,k) => checkLevel (n := n) width k (Frame.ones m) l (delivered n m))

theorem tableDecision_eq (masked : Bool) (ms : List (CapMessage n))
    (sch : List Level) (pos : List (List Nat)) (m : Message) (fit : m.length ≤ n) :
    tableDecision masked width ms (sch.zip pos) (delivered n m) =
      (parseCaps ms).any fun cs => parsedTables (n := n) masked width (sch.zip (cs.zip pos)) m := by
  unfold tableDecision tableProgram
  rw [guardBits_eq, Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id,
    levelsProgram_eq width 0 ms _ m fit]
  cases parseCaps ms <;> simp only [Sum.elim_inr, Option.any_none, Option.any_some,
    Bool.and_false, attachCaps_zip, parsedTables]

theorem checkLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) (o : Openings (ByteDigest 64)) (t : Message)
    (ok : (Format.queries digestCodec 512).read m = some (o,t)) :
    (raw.zipIdx.all fun (l,k) => checkLevel (n := n) width k (Frame.ones m) l (delivered n m)) =
      opened sizedNode sizedLeaf 1536 width typed o := by
  have read := ok
  rw [Format.queries_eq] at read
  have len := (Format.listSize_eq m fit o t read).1
  dsimp only [Frame.listSize, Frame.delivered] at len
  rw [Frame.withLength_read _ _ fit, Frame.read_eq] at len
  split at len
  · simp only [Option.map_some, Option.some.injEq] at len
    rw [len]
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
  · contradiction

theorem plainLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) :
    parsedTables (n := n) false width raw m =
      ((Format.queries digestCodec 512).codec.decode m).any
        (fun o => opened sizedNode sizedLeaf 1536 width typed o) := by
  simp only [parsedTables, Bool.false_eq_true, ↓reduceIte, Format.plain_opening_parse m fit,
    Format.codec]
  cases ok : (Format.queries digestCodec 512).read m with
  | none => rfl
  | some pair =>
    obtain ⟨o,t⟩ := pair
    rw [checkLevels_eq width raw typed same m fit o t ok]
    cases t <;> simp

theorem maskedLevels_eq (same : List.Forall₂ (SameLevel (n := n)) raw typed)
    (m : Message) (fit : m.length ≤ n) :
    parsedTables (n := n) true width raw m =
      ((Format.maskedReply numberCodec 128 digestCodec 512).codec.decode m).any
        (fun o => opened sizedNode sizedLeaf 1536 width typed o.table) := by
  simp only [parsedTables, ↓reduceIte, Format.masked_opening_parse m fit]
  cases hd : (Format.maskedReply numberCodec 128 digestCodec 512).codec.decode m with
  | none => rfl
  | some y =>
    rw [Format.maskedReply_eq] at hd
    simp only [Format.codec, Format.maskedOpenings, Format.map, Format.pair] at hd
    split at hd
    · rename_i z hz
      obtain ⟨_,pair,eq⟩ := Option.map_eq_some_iff.mp hz
      obtain ⟨⟨o,t⟩,ok,_⟩ := Option.bind_eq_some_iff.mp pair
      rw [checkLevels_eq width raw typed same m fit o t ok]
      simp only [ok, Option.bind_some] at pair
      obtain ⟨_,_,ep⟩ := Option.map_eq_some_iff.mp pair
      cases ep
      cases hd
      have e : y.table = o := congrArg (fun a => a.1.table) eq.symm
      simp [e]
    · contradiction

end Constructions.FlockTyped.Deployed
