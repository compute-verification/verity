module

public import constructions.Common.MerkleProver
public import constructions.FlockTyped.Compile
public import Proofs.Constructions.FlockTyped.HashInput

/-! One prepared SHA-512 tree implements every legal batch of Flock queries. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity.Circuit Word64
open Shape (axis)

namespace TreeProgram

abbrev Record (w : Nat) := (axis (2*w)).sum Hm96.Salt

def packRecord (w : Nat) (r : List Word) (s : List Bool) : (Record w).Pos → UInt64 :=
  Sum.elim (Hm96.big (rowData r)) (Hm96.big (saltOf s))

def readRow (w : Nat) (x : (Record w).Pos → UInt64) : List Word × List Bool :=
  (List.ofFn (n := w) fun i j => Hm96.messageBit (x ∘ Sum.inl) (128*i.val+j.val),
   List.ofFn (n := 1536) fun j => Hm96.messageBit (x ∘ Sum.inr) j.val)

private theorem readRow_pack (w : Nat) (r : List Word) (s : List Bool)
    (hr : r.length = w) (hs : s.length = 1536) : readRow w (packRecord w r s) = (r,s) := by
  subst w
  apply Prod.ext
  · apply List.ext_getElem (by simp only [readRow,List.length_ofFn])
    intro i _ hi
    simp only [readRow,List.getElem_ofFn]
    funext j
    exact row_words r ⟨i,hi⟩ j
  · apply List.ext_getElem (by simp only [readRow,List.length_ofFn,hs])
    intro i _ hi
    simp only [readRow,List.getElem_ofFn]
    exact salt_words (k := 24) s hs ⟨i,by change i < s.length at hi; omega⟩

def readDigest (x : Fin 8 → UInt64) : ByteDigest 64 :=
  ⟨Sha512.unpack x,Array.size_ofFn⟩

def batch (w : Nat) (answer : Nat → ((Record w).Pos → UInt64) × List (ByteDigest 64))
    (is : List Nat) : Queried (ByteDigest 64) :=
  let xs := Oracle.gather (fun i =>
    let (x,path) := answer i
    let (r,s) := readRow w x
    (r,s,path)) is
  ⟨xs.map Prod.fst,xs.map (·.2.1),xs.map (·.2.2)⟩

private theorem batch_eq (lv : Level) (t : Committed (ByteDigest 64)) (w : Nat)
    (answer : Nat → ((Record w).Pos → UInt64) × List (ByteDigest 64)) (is : List Nat)
    (ok : ∀ i ∈ is, let (r,s,path) := t.answer (lv.d-lv.cap) i
      answer i = (packRecord w r s,path) ∧ r.length = w ∧ s.length = 1536) :
    batch w answer is = answersAt t lv is := by
  unfold batch answersAt Merkle.Tree.batch
  rw [Oracle.gather_eq,Oracle.gather_eq]
  suffices h : is.map (fun i =>
      let (x,path) := answer i
      let (r,s) := readRow w x
      (r,s,path)) = is.map (t.answer (lv.d-lv.cap)) by rw [h]
  apply List.map_congr_left
  intro i hi
  obtain ⟨h,hr,hs⟩ := ok i hi
  rw [h]
  dsimp only
  rw [readRow_pack w _ _ hr hs]
  rfl

end TreeProgram
open TreeProgram

def treeProgram (lv : Level) (rows : IOP.Codeword) (salts : List (List Bool)) :
    List (ByteDigest 64) × (List Nat → Queried (ByteDigest 64)) :=
  let w := 2^lv.lanes
  let p := Merkle.send eval (· != 0) (fun b => if b then 1 else 0)
    (Hm96.leaf Hm96.parameters (2*w)) (Sha512.node Hm96.parameters.k Hm96.parameters.iv)
    readDigest lv.cap (lv.d-lv.cap) fun i => packRecord w (rows.getD i default) (salts.getD i default)
  (p.1,batch w p.2)

theorem treeProgram_eq (lv : Level) (rows : IOP.Codeword) (salts : List (List Bool))
    (depth : lv.cap ≤ lv.d) (size : rows.length = 2^lv.d) (count : salts.length = rows.length)
    (width : ∀ r ∈ rows, r.length = 2^lv.lanes) (bits : ∀ s ∈ salts, s.length = 1536) :
    let t := IOP.prepareTree sizedNode sizedLeaf lv rows salts
    let p := treeProgram lv rows salts
    p.1 = t.cap ∧ ∀ is, (∀ i ∈ is, i < rows.length) → p.2 is = answersAt t lv is := by
  let w := 2^lv.lanes
  have valid (i : Nat) (hi : i < rows.length) :
      (rows.getD i default).length = w ∧ (salts.getD i default).length = 1536 := by
    have h : i < salts.length := by omega
    rw [List.getD_eq_getElem?_getD,List.getD_eq_getElem?_getD,List.getElem?_eq_getElem hi,
      List.getElem?_eq_getElem h]
    exact ⟨width _ (List.getElem_mem hi),bits _ (List.getElem_mem h)⟩
  have eq := Merkle.send_eq eval (· != 0) (fun b => if b then 1 else 0)
    (by intro b; cases b <;> decide)
    (Hm96.leaf Hm96.parameters (2*w)) (Sha512.node Hm96.parameters.k Hm96.parameters.iv)
    (fun d : ByteDigest 64 => Hm96.big d.val) sizedNode
    (fun x y => Sha512.node_words x.val y.val x.property y.property)
    sizedLeaf (packRecord w) readDigest (fun x => Subtype.ext (Sha512.unpack_words x.val x.property))
    lv.cap (lv.d-lv.cap) rows salts (by rw [Nat.add_sub_of_le depth,size]) (by
      intro i hi
      obtain ⟨hr,hs⟩ := valid i hi
      exact Hm96.leaf_words (2*w) _ _ (by rw [rowData_size,hr]; omega)
        (by simp only [saltOf,ByteArray.size,Array.size_ofFn,List.size_toArray,hs]))
  refine ⟨eq.1,?_⟩
  intro is safe
  refine TreeProgram.batch_eq lv (IOP.prepareTree sizedNode sizedLeaf lv rows salts) w _ is ?_
  intro i hi
  exact ⟨eq.2 i (safe i hi),valid i (safe i hi)⟩

end Constructions.FlockTyped.Deployed
