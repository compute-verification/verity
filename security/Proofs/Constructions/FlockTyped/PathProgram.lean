module

public import Proofs.Constructions.FlockTyped.DeployedOpeningHashes
public import Proofs.Constructions.FlockTyped.MerkleHash
public import Proofs.Flock.Verifier.Encode
public import constructions.FlockTyped.Authentication
public import Proofs.Constructions.FlockTyped.Verifier
public import Proofs.Constructions.FlockTyped.MaskedDrawsBack
public import Proofs.Constructions.FlockTyped.SessionTablesLaw
public import Proofs.Constructions.FlockTyped.ValueWires
public import Proofs.Constructions.FlockTyped.MaskedParameters
import all Init.Data.String.Defs

/-! Instantiate the path verifier on exactly the digests the message reader returns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Common Verity.Circuit Word64
open Shape (axis)
theorem digest_words {n : Nat} (d : ByteDigest (8*n)) (i : Fin (64*n)) :
    Hm96.messageBit (Hm96.big (n := n) d.val) i.val =
      digestBits d (i.cast (by omega)) := by
  rw [Hm96.messageBit_big _ _ _ i.isLt]
  have hi : i.val/8 < d.val.data.size := by
    have h := d.property
    change d.val.data.size = 8*n at h
    omega
  simp only [FlockSoundness.Discharge.Hm.bitL, List.getD, Array.getElem?_toList,
    Array.getElem?_eq_getElem hi, Option.getD, digestBits, Verity.Bits.ofBytes, Fin.val_cast,
    ByteArray.getElem_eq_getElem_data]
  rfl

theorem path_item {n : Nat} {O : Shape} (p : Program BoolGate (Frame.buffer n) O)
    (m : Rounds.Message) (fit : m.length ≤ n) (xs : List (ByteDigest 64))
    (t : Rounds.Message) (ok : (Format.fixedList digestCodec 512).read m = some (xs,t))
    (i : Nat) (x : ByteDigest 64) (atIndex : xs[i]? = some x) (j : Fin 512) :
    let reader := Frame.withFields 512 p
    Program.feed (Frame.item n 512 i O)
      (reader.run @BoolGate.eval id (Frame.delivered n m)) j =
        Hm96.messageBit (Hm96.big (n := 8) x.val) j.val := by
  exact (congrFun (digest_wires.item p m fit xs t ok i x atIndex) j).trans
    (digest_words (n := 8) x j).symm


def rowData (r : List Word) := Flock.MerkleScheme.rowBytes (r.map packing.pack).toArray

theorem rowData_size (r : List Word) : (rowData r).size = 16*r.length := by
  simp only [rowData,Flock.MerkleScheme.rowBytes,← Array.foldl_toList,
    Flock.rowBytes_size,List.length_map]

def pathProgram : CheckPath (ByteDigest 64) :=
  CheckPath.program (H := Sha512.Digest) (R := fun w => (axis (2*w)).sum Hm96.Salt)
    1536 eval (· != 0) (fun b => if b then 1 else 0) (fun w => Hm96.leaf Hm96.parameters (2*w))
    (Sha512.node Hm96.parameters.k Hm96.parameters.iv) (equal 8) (fun d => Hm96.big d.val)
    fun _ r s => Sum.elim (Hm96.big (rowData r)) (Hm96.big (saltOf s))

/-- Every row and path, including malformed ones, at the declared cap size.
This covers both the main table and the two-field pad columns. -/
theorem pathProgram_agrees : CheckPath.Agrees sizedNode sizedLeaf 1536 pathProgram := by
  unfold pathProgram
  apply CheckPath.program_agrees
  · intro b
    cases b <;> decide
  · intro x y
    change (run (equal 8) (Sum.elim x y) 0 != 0) = true ↔ _
    rw [equal_eq]
    split <;> simp_all
  · intro x y h
    exact Subtype.ext (Sha512.words_injective (n := 8) x.val y.val x.property y.property h)
  · intro x y
    exact Sha512.node_words x.val y.val x.property y.property
  · intro w r s hr hs
    have width : (rowData r).size = 8*(2*w) := by rw [rowData_size,hr]; omega
    have size : (saltOf s).size = 192 := by simp [saltOf,ByteArray.size,hs]
    exact Hm96.leaf_words (2*w) (rowData r) (saltOf s) width size

@[csimp] theorem pathProgram_eq : pathProgram = nativePath := by
  funext cap c d w i row salt path
  by_cases size : cap.length = 2^c
  · rw [pathProgram_agrees cap c size]
    simp [nativePath,size]
  · have fail : Verity.decodeExact (Merkle.count 1 c) cap = none :=
      Verity.decodeExact_eq_none_iff.mpr (by simpa [Merkle.count_eq] using size)
    apply Bool.eq_iff_iff.mpr
    simp [pathProgram,CheckPath.program,Merkle.checkList,Merkle.checkListWith,Merkle.checkInputs,nativePath,fail,size]

open Verity Verity.Security

/-- The scalar commitment hashes a short tagged string. Its framing
prepares a single SHA block. A bad salt length already fails before
this function is called, so retain the specification there. -/
def tauProgram (t : Word) (salt : List Bool) : ByteDigest 64 :=
  if salt.length = 1536 then
    let x := Flock.Zk.TAU_TAG ++ (packing.pack t).toBytes
    let block := Sha512.wordsAt (Flock.Sha512.padOnto x x.size) 0
    let words := run (Hm96.shortLeaf Hm96.parameters) (Sum.elim block (Hm96.big (saltOf salt)))
    ⟨Flock.Sha512.digestOf (Sha512.array words), Array.size_ofFn⟩
  else sizedTau t salt

@[csimp] theorem tauProgram_eq : tauProgram = sizedTau := by
  funext t salt
  unfold tauProgram
  split
  · rename_i h
    let x := Flock.Zk.TAU_TAG ++ (packing.pack t).toBytes
    have hx : x.size < 112 := by
      unfold x
      rw [ByteArray.size_append, Flock.F128.toBytes_size,
        show Flock.Zk.TAU_TAG.size = 23 by decide +kernel]
      decide
    have hs : (saltOf salt).size = 192 := by simp [saltOf,ByteArray.size,h]
    apply Subtype.ext
    apply Sha512.words_injective (n := 8) _ _ (by exact Array.size_ofFn) (sizedTau t salt).property
    funext i
    dsimp only
    rw [Sha512.digest_word,Hm96.shortLeaf_words x _ hx hs]
    rfl
  · rfl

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

/-- The optimized verifier and the mathematical one give the same answer
on all challenge bits and reply lists. No prover or validity premise. -/
theorem masked_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyMasked constraints s pathProgram tauProgram =
    decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s := by
  simp only [verifyMasked, tauProgram_eq, ← Draws.maskedSession_eq, ← Replies.maskedSession_eq]
  exact decideMaskedSession_tables lagrange skip pinned packing packing_facts omega sizedNode sizedLeaf 1536 low
    D commit constraints Flock.Zk.PAD_C sizedTau innerPoint s pathProgram_agrees numberCodec 128 digestCodec 512

theorem native_plain_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyPlain constraints s =
    decideSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      sizedNode sizedLeaf 1536 low s := by
  simpa only [pathProgram_eq] using plain_decision D commit constraints s

theorem native_decision {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op)
    (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
    (s : DecidedStatement D commit) :
    verifyMasked constraints s =
    decideMaskedSession numberCodec 128 digestCodec 512 D commit constraints lagrange skip pinned packing omega
      Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau 1536 innerPoint low s := by
  simpa only [pathProgram_eq,tauProgram_eq] using masked_decision D commit constraints s

end Constructions.FlockTyped.Deployed
