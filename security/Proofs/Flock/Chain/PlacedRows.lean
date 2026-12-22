import Proofs.Flock.Chain.PlacedTable
import Proofs.Flock.Recursive.InnerRows

/-!
# A row of the accepted statement opens its public commitment

The hashing half of `RowsOpen` (`Executable.lean`), for the statement `st` that `Stmt.setupHidden` accepts.
`row_commitment`: in a satisfying witness, the executable's row commitment (`rowCommitment`) of the bits at
row `q`'s message columns of instance `k`, under the bits at the row's salt columns, is the instance's public
digest of that row. It is the deployed `unit_commit`, read in the executable's bytes (`bytesOfBits_data`,
`commitString_data`).

What `RowsOpen` needs beyond this is which bits a port of the executable's table reads: `PortsRead`, that
each port is one row of one instance, its gates carrying the bits at the row's message columns. `rowsOpen` is
`RowsOpen` from it.
-/

set_option autoImplicit false

namespace FlockChain

open Flock FlockLevel3 FlockSoundness FlockSoundness.Model FlockSoundness.Discharge
open Verity Verity.Flock.Argument

/-- **The executable's bytes of a bit string are the deployed bytes**: byte `j`'s bit `t` is bit `8 j + t`. -/
theorem bytesOfBits_data {n N : ℕ} (hn : n = 8 * N) (b : Bits n) :
    (bytesOfBits b).data.toList =
      List.ofFn fun j : Fin N => Binding.byteOf fun t => b ⟨8 * j.val + t.val, by omega⟩ := by
  subst hn
  refine List.ext_getElem (by simp [bytesOfBits]; omega) fun j h1 h2 => ?_
  have hj : j < N := by simpa using h2
  simp only [bytesOfBits, Array.toList_ofFn, List.getElem_ofFn]
  rw [← Layout.byteOf_testBit (UInt8.ofBitVec _)]
  congr 1
  funext t
  rw [UInt8.toNat, BitVec.toNat_cast, BitVec.testBit_toNat, BitVec.getLsbD_ofBoolListLE]
  have ht := t.isLt
  simp only [List.getD_eq_getElem?_getD, List.getElem?_ofFn, ht, dite_true, Option.getD_some,
    show j * 8 + t.val < 8 * N by omega]
  exact congrArg b (Fin.ext (by show j * 8 + t.val = 8 * j + t.val; omega))

/-- The bytes at `col` of a block's bits, as the executable's bytes of the bit string that reads them. -/
theorem bytesOf_bits (f : ℕ → Bool) {n N : ℕ} (hn : n = 8 * N) (col : ℕ → ℕ → ℕ) (b : Bits n)
    (hb : ∀ j : Fin n, b j = f (col (j.val / 8) (j.val % 8))) :
    Hm.bytesOf f N col = (bytesOfBits b).data.toList := by
  rw [bytesOfBits_data hn]
  unfold Hm.bytesOf
  congr 1
  funext j
  congr 1
  funext t
  have ht := t.isLt
  rw [hb]
  congr 2 <;> dsimp only <;> omega

variable {tags : Tags} {cf pf : ByteArray} {coins : Flock.Coins} {tables : List (String × ByteArray)}
  {draw partition : Option Lean.Json} {program : Option ByteArray} {st : Stmt}

/-- **Word rows are rows the hidden statement's row lemmas cover.** -/
theorem rowsFitS (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks) :
    Hidden.Any.RowsFitS st.c := by
  have P := parse_facts (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  refine ⟨outRowsS ht hi h hv1, fun p hp => Or.inl ?_⟩
  have hw := P.portWords p hp (hv1 p hp).1
  exact ⟨P.v1Segs p hp (hv1 p hp).1, (hv1 p hp).2.1, by omega, by omega⟩

/-- **A row opens its public commitment.** In a satisfying witness of the accepted statement, the
executable's commitment of the bits at row `q`'s message columns of instance `k`, under the bits at its salt
columns, is the public digest of row `q` of instance `k`. -/
theorem row_commitment (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (L : FlockSoundness.Layout st) {z : Witness st.m} (hz : (L.model (Refine.regionsOf st)).Satisfies z)
    {k q : ℕ} (hk : k < st.pub.n) (hq : q < st.c.ports.size)
    (ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl) (slot : ℕ) {n : ℕ}
    (hn : n = 16 * st.c.ports[q]!.words) (value : Bits n) (salt : Bits 1536)
    (hval : ∀ j, value j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
      (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8)))
    (hsalt : ∀ j, salt j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
      (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) :
    rowCommitment slot value salt = bitsOf 1024 (st.pub.digest k q st.c.ports.size) := by
  subst hn
  have hrf := rowsFitS ht hi h hv1
  have P := parse_facts (HiddenExec.parse_untyped ht (HiddenExec.setupHidden_parseC hi h)).1
  have hp := Array.getElem_mem_toList hq
  rw [← getElem!_pos st.c.ports q hq] at hp
  have uc := InnerRows.unit_commit ht h hrf L hz hk hq
    (f := Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩) (fun _ _ _ => rfl)
  rw [bytesOf_bits _ (by omega) _ value hval, bytesOf_bits _ (N := 192) rfl _ salt hsalt,
    InnerRows.commitString_data] at uc
  refine congrArg (bitsOf 1024) ?_
  rw [← InnerRows.eq_of_data uc]
  show Hm96.Default512.commitString
    (Sha512.hash (HmRow.rowPrefix (16 * st.c.ports[q]!.words / 16) ++ bytesOfBits value)) (bytesOfBits salt) = _
  refine congrArg (fun m => Hm96.Default512.commitString (Sha512.hash m) (bytesOfBits salt)) ?_
  refine InnerRows.eq_of_data ?_
  have hpad : Hidden.Any.PadRow st.c.ports[q]! := (hrf.2 _ hp).elim id fun hseg => by
    have := P.v1Segs _ hp (hv1 _ hp).1
    rw [hseg.1] at this
    cases this
  unfold Hidden.Any.rowMsg Hidden.rowPre
  rw [Nat.mul_div_cancel_left _ (by decide), Refine.data_append, hpad.1, (hv1 _ hp).1]
  rfl

/-- **What the ports of a statement read**, for a table placed in the accepted statement: every port is one
row `q` of one instance `k` of the public file, with that row's public digest as its commitment; in every
satisfying witness its gates carry the bits at the row's message columns, and its salt addresses the bits at
the row's salt columns. -/
def PortsRead (L : FlockSoundness.Layout st) {t : Table} (p : Placed t (L.model (Refine.regionsOf st)))
    (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ (L.model (Refine.regionsOf st)).m)) : Prop :=
  ∀ i : Fin l.length, ∃ k q, k < st.pub.n ∧ q < st.c.ports.size ∧
    ∃ ho : k / st.c.g < 2 ^ (L.model (Refine.regionsOf st)).nbl,
      (l.get i).2 = bitsOf 1024 (st.pub.digest k q st.c.ports.size) ∧
        (l.get i).1.gates.length = 16 * st.c.ports[q]!.words ∧
        ∀ z : Witness (L.model (Refine.regionsOf st)).m, (L.model (Refine.regionsOf st)).Satisfies z →
          (∀ j, (l.get i).1.read (p.trace z) j = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
            (Typed.msgCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))) ∧
          ∀ j, FlockSoundness.bit (z (salt i j)) = Hm.chunkBit (L.model (Refine.regionsOf st)) z ⟨k / st.c.g, ho⟩
            (Hm.saltCol st.c (k % st.c.g) q (j.val / 8) (j.val % 8))

/-- **The rows open where the ports read their rows**: `RowsOpen` from `PortsRead`, by `row_commitment`. -/
theorem rowsOpen (ht : tags.typed = false) (hi : tags.isTmpl = false)
    (h : Stmt.setupHidden tags cf pf coins tables draw partition program = .ok st)
    (hv1 : ∀ p ∈ st.c.ports.toList, p.v2 = false ∧ p.bits = 16 * p.words ∧ 0 < p.chunks)
    (L : FlockSoundness.Layout st) {t : Table} (p : Placed t (L.model (Refine.regionsOf st)))
    (l : Security.Ports t.circuit.Gate 1024)
    (salt : Fin l.length → Fin 1536 → Fin (2 ^ (L.model (Refine.regionsOf st)).m))
    (hread : PortsRead L p l salt) : RowsOpen p l salt := by
  intro z hz i
  obtain ⟨k, q, hk, hq, ho, hdig, hlen, hbits⟩ := hread i
  obtain ⟨hval, hsalt⟩ := hbits z hz
  rw [hdig]
  exact row_commitment ht hi h hv1 L hz hk hq ho _ hlen _ _ hval hsalt

end FlockChain
