module

public import Proofs.Constructions.FlockTyped.ChallengePath

/-! Select a row, its salt and its authentication path from the same reply. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds

namespace Frame
variable {n : Nat}

abbrev Block (n : Nat) := (fieldsOutput n (buffer n)).Pos → Bool

def fields (n w : Nat) (x : (buffer n).Pos → Bool) : Block n :=
  (withFields w (n := n) (O := buffer n) (.ret (.id _))).run @BoolGate.eval id x

def afterBlocks (n w : Nat) (x : (buffer n).Pos → Bool) :=
  remaining ((loop (block n w)).run @BoolGate.eval id x)

open scoped Program

def atBlock (w j : Nat) (hj : j ≤ n) :
    Program BoolGate (buffer n) (fieldsOutput n (buffer n)) :=
  seek j hj (block n w) ≫
    .branch (.inl 0) (.ret (.ofFn fun _ => .inl 0))
      (.ret (.right _ (.id _)) ≫ withFields w (.ret (.id _)))

variable {α : Type} {f : Format α} {w : Nat}

theorem splitBlocks (h : Format.Suffix f.read (skipBlock w))
    (m : Message) (fit : m.length ≤ n) (xs : List α) (t : Message)
    (ok : f.list.read m = some (xs,t)) :
    afterBlocks n w (delivered n m) = some (delivered n t) ∧ t.length ≤ n := by
  obtain ⟨eq,size⟩ := (advances_block n w).loop m fit
  rw [← h.list m, ok] at eq size
  exact ⟨eq,size t rfl⟩

theorem atBlock_eq (h : Format.Suffix f.read (skipBlock w))
    (m : Message) (fit : m.length ≤ n) (xs : List α) (t : Message)
    (ok : f.list.read m = some (xs,t)) (j : Nat) (hj : j ≤ n)
    (x : α) (atIndex : xs[j]? = some x) :
    ∃ u v, u.length ≤ n ∧ f.read u = some (x,v) ∧
      (atBlock w j hj).run @BoolGate.eval id (delivered n m) = fields n w (delivered n u) := by
  obtain ⟨u,v,hu,hv,eq⟩ := h.seek (advances_block n w) m fit xs t ok j hj x atIndex
  refine ⟨u,v,hu,hv,?_⟩
  unfold remaining at eq
  split at eq
  · contradiction
  · rename_i ok
    rw [atBlock, Program.run_seq, Program.run_branch, id_eq, ite_eq_right ok,
      Program.run_seq, Program.run_ret, Program.inputs_right, Program.inputs_id]
    rw [← Option.some.inj eq]
    rfl


theorem afterBlocks_eq (h : Format.Suffix f.read (skipBlock w))
    (m : Message) (fit : m.length ≤ n) :
    afterBlocks n w (delivered n m) = (f.list.read m).map (fun (_,t) => delivered n t) := by
  have eq := ((advances_block n w).loop m fit).1
  rw [← h.list m, Option.map_map] at eq
  exact eq

end Frame

namespace Deployed
open Constructions.FlockTyped.Frame

variable {n : Nat}

open Common Word64
open scoped Program

abbrev BatchEntry (n c k : Nat) :=
  Query c k (fieldsOutput n (buffer n)) (buffer n) (buffer n) (buffer n)

/-- The answer number selects three blocks in transmission order.
The address is a separate verifier input, so repeated queries are allowed. -/
def entryProgram (c d w j : Nat) (hj : j ≤ n) : Code (BatchEntry n c (d-c)) Limb :=
  let read := Program.parallel (.ret (.id (fieldsOutput n (buffer n))))
    (Program.parallel (.ret (.id (Limb.sum (.axis (c+(d-c))))))
      (((atBlock 128 j hj).parallel (atBlock 1 j hj)).parallel (atBlock 512 j hj)))
  read.expand @boolean ≫ pathFields n n n n (buffer n) (buffer n) (buffer n) (buffer n) c (d-c) w

def checkEntry (c d w i j : Nat) (hj : j ≤ n) (roots : Block n)
    (reply salts paths : (buffer n).Pos → Bool) : Bool :=
  let bits := queryBits (A := fieldsOutput n (buffer n)) (B := buffer n)
    (C := buffer n) (D := buffer n) c (d-c) i roots reply salts paths
  Word64.run (entryProgram c d w j hj) (Word64.bit ∘ bits) 0 != 0

theorem checkEntry_eq (c d w i j : Nat) (hj : j ≤ n) (roots : Block n)
    (reply salts paths : (buffer n).Pos → Bool) :
    checkEntry c d w i j hj roots reply salts paths =
      checkedPath (n := n) (O := buffer n) (a := n) (P := buffer n)
        (b := n) (Q := buffer n) (e := n) (S := buffer n) c d w i roots
        ((atBlock 128 j hj).run @BoolGate.eval id reply)
        ((atBlock 1 j hj).run @BoolGate.eval id salts)
        ((atBlock 512 j hj).run @BoolGate.eval id paths) := by
  rw [← pathFields_eq]
  dsimp only [checkEntry, entryProgram]
  unfold Word64.run
  simp only [Program.run_seq]
  have h := @expand_boolean
  unfold Word64.run at h
  rw [h]
  unfold queryBits
  simp -index only [Program.run_parallel, Program.run_ret, Program.inputs_id]

/-- Check all three counts, including when no positions were challenged. -/
def checkBatch (lv : Level) (w : Nat) (pos : List Nat) (roots : Block n)
    (reply : (buffer n).Pos → Bool) : Bool :=
  let result := do
    let salts ← afterBlocks n 128 reply
    let paths ← afterBlocks n 1 salts
    let _ ← afterBlocks n 512 paths
    guard (batchFits (n := n) (2^lv.cap) pos.length roots reply salts paths = true)
    return pos.zipIdx.all fun (i,j) =>
      if h : j ≤ n then checkEntry lv.cap lv.d w i j h roots reply salts paths else false
  result.getD false

private theorem suffixRows : Format.Suffix Format.words.read (skipBlock 128) := by
    rw [Format.words_eq]
    exact Format.suffix_word.block

private theorem suffixSalts : Format.Suffix Format.bits.read (skipBlock 1) := by
    rw [Format.bits_eq]
    exact Format.suffix_bit.block

theorem checkBatch_eq (lv : Level) (w : Nat) (pos : List Nat)
    (cap reply : Message) (hc : cap.length ≤ n) (fit : reply.length ≤ n)
    (roots : List (ByteDigest 64)) (tail : Message)
    (capOk : (Format.fixedList digestCodec 512).read cap = some (roots,tail))
    (o : Queried (ByteDigest 64)) (t : Message)
    (ok : (Format.queried (Format.paths digestCodec 512)).read reply = some (o,t)) :
    checkBatch (n := n) lv w pos (fields n 512 (delivered n cap)) (delivered n reply) =
      pathsAt sizedNode sizedLeaf 1536 w lv roots pos o := by
  simp only [Format.queried, Format.map, Format.pair, Format.rows_eq, Format.salts_eq,
    Format.paths_eq] at ok
  obtain ⟨⟨_,_⟩,h1,e⟩ := Option.map_eq_some_iff.mp ok
  obtain ⟨⟨rs,b⟩,rread,h2⟩ := Option.bind_eq_some_iff.mp h1
  obtain ⟨⟨_,_⟩,h3,e'⟩ := Option.map_eq_some_iff.mp h2
  cases e'
  obtain ⟨⟨ss,z⟩,sread,h4⟩ := Option.bind_eq_some_iff.mp h3
  obtain ⟨⟨ps,_⟩,pread,e''⟩ := Option.map_eq_some_iff.mp h4
  cases e''
  cases e
  obtain ⟨eb,hb⟩ := splitBlocks suffixRows reply fit rs b rread
  obtain ⟨ez,hz⟩ := splitBlocks suffixSalts b hb ss z sread
  obtain ⟨ep,_⟩ := splitBlocks Format.suffix_digestBlock z hz ps _ pread
  obtain ⟨er,le⟩ := Format.listSize_eq reply fit rs b rread
  have es := (Format.listSize_eq b hb ss z sread).1
  have et := (Format.listSize_eq z hz ps _ pread).1
  have count : fieldCount n (buffer n) (fields n 512 (delivered n cap)) = some roots.length := by
    rw [Format.fixedList,Format.fields_eq] at capOk
    unfold fields
    rw [Format.suffix_digest.fieldCount _ cap hc, capOk]
    rfl
  by_cases shape : roots.length = 2^lv.cap ∧ rs.length = pos.length ∧
      ss.length = pos.length ∧ ps.length = pos.length
  · obtain ⟨hc',hrs,hss,hps⟩ := shape
    have checks :
        pos.zipIdx.map (fun (i,j) =>
          if h : j ≤ n then checkEntry lv.cap lv.d w i j h
            (fields n 512 (delivered n cap)) (delivered n reply)
            (delivered n b) (delivered n z) else false) =
        (pos.zip (rs.zip (ss.zip ps))).map (fun (i,r,s,p) =>
          opens sizedNode sizedLeaf 1536 roots lv.cap lv.d w i r s p) := by
      refine List.ext_getElem (by simp [hrs,hss,hps]) ?_
      intro j hj _
      simp only [List.length_map, List.length_zipIdx] at hj
      simp only [List.getElem_map, List.getElem_zipIdx, List.getElem_zip, Nat.zero_add,
        dite_eq_left (show j ≤ n by omega)]
      obtain ⟨a,_,ha,ra,ea⟩ := atBlock_eq suffixRows reply fit rs b rread j (by omega)
        rs[j] (List.getElem?_eq_getElem (by omega))
      obtain ⟨l,_,hl,sl,el⟩ := atBlock_eq suffixSalts b hb ss z sread j (by omega)
        ss[j] (List.getElem?_eq_getElem (by omega))
      obtain ⟨y,_,hy,py,ey⟩ := atBlock_eq Format.suffix_digestBlock z hz ps _ pread j (by omega)
        ps[j] (List.getElem?_eq_getElem (by omega))
      rw [checkEntry_eq, ea, el, ey]
      unfold fields
      rw [checkedPath_eq _ _ _ _ _ _ _ _ cap a l y hc ha hl hy, capOk, ra, sl, py]
      simp [nativePath, hc']
    have all := congrArg (fun xs : List Bool => xs.all id) checks
    simp only [List.all_map, Function.comp_def, id_eq] at all
    simpa [checkBatch, batchFits_eq, eb, ez, ep, count, er, es, et, hc', hrs, hss, hps, pathsAt] using all
  · apply Bool.eq_iff_iff.mpr
    simp [checkBatch, batchFits_eq, eb, ez, ep, count, er, es, et, guard, shape, pathsAt, and_assoc]

/-- No well-formedness assumptions on either input. The rest of the
message after the selected level belongs to the next level. -/
theorem checkBatch_read (lv : Level) (w : Nat) (pos : List Nat)
    (cap reply : Message) (hc : cap.length ≤ n) (fit : reply.length ≤ n) :
    checkBatch (n := n) lv w pos (fields n 512 (delivered n cap)) (delivered n reply) =
      match (Format.fixedList digestCodec 512).read cap,
          (Format.queried (Format.paths digestCodec 512)).read reply with
      | some (roots,_), some (o,_) => pathsAt sizedNode sizedLeaf 1536 w lv roots pos o
      | _, _ => false := by
  cases h : (Format.fixedList digestCodec 512).read cap with
  | none =>
    have bad : fieldCount n (buffer n) (fields n 512 (delivered n cap)) = none := by
      rw [Format.fixedList,Format.fields_eq] at h
      unfold fields
      rw [Format.suffix_digest.fieldCount _ cap hc, h]
      rfl
    simp [checkBatch, batchFits_eq, bad, guard]
  | some rs =>
    obtain ⟨roots,tail⟩ := rs
    cases ok : (Format.queried (Format.paths digestCodec 512)).read reply with
    | some pair => exact checkBatch_eq lv w pos cap reply hc fit roots tail h pair.1 pair.2 ok
    | none =>
      simp only [Format.queried, Format.map, Format.pair, Format.rows_eq, Format.salts_eq,
        Format.paths_eq] at ok
      cases hr : Format.words.list.read reply with
      | none => simp [checkBatch, afterBlocks_eq suffixRows reply fit, hr]
      | some pair =>
        obtain ⟨rs,b⟩ := pair
        obtain ⟨eb,hb⟩ := splitBlocks suffixRows reply fit rs b hr
        cases hs : Format.bits.list.read b with
        | none => simp [checkBatch, eb, afterBlocks_eq suffixSalts b hb, hs]
        | some pair =>
          obtain ⟨ss,z⟩ := pair
          obtain ⟨ez,hz⟩ := splitBlocks suffixSalts b hb ss z hs
          cases hp : (Format.fixedList digestCodec 512).list.read z with
          | none => simp [checkBatch, eb, ez, afterBlocks_eq Format.suffix_digestBlock z hz, hp]
          | some pair => simp [hr,hs,hp] at ok

end Deployed
end Constructions.FlockTyped
