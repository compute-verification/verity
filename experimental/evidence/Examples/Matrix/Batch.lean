import evidence.Examples.Matrix.Circuit
import verity.Constructions.Rows
import verity.Semantics.SPOT

namespace Verity.Accounting

/-- The second tile wraps around from 3 to 0. -/
def pair (i : Fin 4) (j : Fin 2) : Fin 4 := if j = 0 then i else i + 1

@[simp] theorem pair_zero (i : Fin 4) : pair i 0 = i := rfl
@[simp] theorem pair_one (i : Fin 4) : pair i 1 = i + 1 := rfl

theorem pair_distinct (i : Fin 4) : pair i 0 ≠ pair i 1 := by
  revert i
  decide

end Verity.Accounting

namespace Verity.Matrix
open Accounting

abbrev Table := Vector (Rows.Row 8 8) 16
abbrev Payload := Bits (16*16)
abbrev Answer := Bits (12*16)

structure Declaration where
  salt : Bits 8
  roots : Payload

structure Request where
  declaration : Declaration
  start : Fin 4

def byte (v : Bits 8) : UInt8 :=
  UInt8.ofBitVec ((BitVec.ofBoolListLE (List.ofFn v)).cast (by simp))

def root (d : Declaration) : Gate → Bits 16 := word d.roots

/-- This particular encoding is transparent. Every declared root determines
    a value before sampling, even if no one later asks to open that gate. -/
def recover (d : Declaration) : Trace :=
  fun g => byte (Rows.decode (w := 8) (r := 8) (root d g)).value

def slot (j : Fin 2) (k : Fin 6) : Fin 12 := ⟨j.val*6+k.val,by omega⟩

def addr (i : Fin 4) (q : Fin 12) : Gate :=
  ports (pair i ⟨q.val/6,by omega⟩) ⟨q.val%6,by omega⟩

theorem addr_slot (i : Fin 4) (j : Fin 2) (k : Fin 6) :
    addr i (slot j k) = ports (pair i j) k := by
  have hj : (⟨(slot j k).val/6,by omega⟩ : Fin 2) = j := by ext; unfold slot; simp; omega
  have hk : (⟨(slot j k).val%6,by omega⟩ : Fin 6) = k := by ext; unfold slot; simp
  unfold addr
  rw [hj,hk]

/-- Materialize the requested words once before the proof reads any bits. -/
def answer (s : Request) (w : Table) : Message (12*16) :=
  Rows.publish Rows.encode (Rows.batch w.get (addr s.start))

def disclosed (a : Answer) (q : Fin 12) : Rows.Row 8 8 := Rows.decode (word a q)

/-- One child statement for both tiles. Neither the child nor the
    arithmetic routine chooses the sampled addresses. -/
def relation (s : Request) (a : Answer) : Bool :=
  let read := disclosed a
  Rows.check Rows.encode (root s.declaration) (addr s.start) read &&
    (List.finRange 2).all fun j =>
      Pearl.checkTile s.declaration.salt (pair s.start j)
        (fun k => byte (read (slot j k)).value)

def M (d : Declaration) (t : Fin 4) := ¬correct d.salt t (recover d)

/-- A tile outside M yields the ordinary inner product, regardless of salt. -/
theorem product {d : Declaration} {t : Fin 4} (ok : ¬M d t) :
    recover d (result t) =
      Pearl.dot (recover d (source t 0), recover d (source t 1))
        (recover d (source t 2), recover d (source t 3)) := by
  have h : correct d.salt t (recover d) := Classical.byContradiction ok
  exact Pearl.checkTile_correct ((check_iff d.salt t (recover d)).mpr h)

theorem selected {s : Request} {a : Answer} (ok : relation s a = true) (j : Fin 2) :
    correct s.declaration.salt (pair s.start j) (recover s.declaration) := by
  obtain ⟨opened,tiles⟩ := Bool.and_eq_true_iff.mp ok
  have reads (k : Fin 6) : (recover s.declaration ∘ ports (pair s.start j)) k =
      byte (disclosed a (slot j k)).value := by
    rw [Function.comp_apply, ← addr_slot]
    unfold recover
    rw [← (Rows.checked opened).1 (slot j k),Rows.roundtrip]
  apply (check_iff ..).mp
  rw [funext reads]
  exact List.all_eq_true.mp tiles j (List.mem_finRange _)

theorem sampled {s : Request} (ok : hasWitness relation s) :
    SPOT.sampled (pair s.start)
      (fun t τ => ∀ k, τ (ports t k) = recover s.declaration (ports t k))
      (correct s.declaration.salt) := by
  obtain ⟨_,h⟩ := ok
  exact ⟨recover s.declaration, fun j => ⟨fun _ => rfl,selected h j⟩⟩

end Verity.Matrix
