module

public import security.Proofs.Transfer.ProbedGroups
public import security.Proofs.Examples.Transfer.LongCircuit
public import security.Proofs.Examples.Transfer.LongTests

/-! The dependence on the coins and five tests for either mask distribution. The
    circuit, sampling rule and private task do not appear here. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
variable {V : Type} {t m n h : Nat}

/-- Each test can be forced by changing at most six seed bits independently
    of the length or width of a matrix. -/
structure Tests (u maxDegree : Nat) (Y : (V → Bool) → Cell t m × Slot n → Bool) : Prop where
  locality : Locality Y u maxDegree
  different : ∀ i j a b, (i,a) ≠ (j,b) → Forceable 6
    (fun z => Y z (i,a) ≠ Y z (j,b))
  zeros : ∀ i j, i ≠ j → ∀ a b, Forceable 6
    (fun z => Y z (i,a) = false ∧ Y z (j,b) = false)
  equal : ∀ i a b, a ≠ b → Forceable 6
    (fun z => Y z (i,a) = Y z (i,b))
  constant : ∀ i a b, Forceable 3 (fun z => Y z (i,a) ≠ b)
  single : ∀ i a v (f : Bool → Bool), Forceable 6
    (fun z => Y z (i,a) ≠ f (z v))

private theorem mask_test {k : Nat} {P : Tape t m n → Prop}
    (port : Layout t m n h) (x : Bits h) (test : Forceable k P) :
    Forceable k (fun z => P (applyMask port x z)) := by
  have same (z w : Tape t m n) (v) (e : z v = w v) :
      applyMask port x z v = applyMask port x w v := by simp [applyMask,e]
  obtain ⟨l,len,force⟩ := test
  refine ⟨l,len,?_⟩
  intro z
  obtain ⟨w,eq,ok⟩ := force (applyMask port x z)
  refine ⟨applyMask port x w,?_,by simpa only [cancel] using ok⟩
  intro v hv
  simpa only [cancel] using same _ _ v (eq v hv)

private def cells (m : Nat) (v : Fin t) :=
  (pairs (List.finRange m) (List.finRange m)).map (Prod.mk v)

private theorem local_independent (port : Layout t m n h) (x : Bits h) :
    Locality (fun z => T port (x,z)) 1 (m*m) := by
  refine ⟨by decide,Fin t,Prod.fst,fun i => [i.1],cells m,by simp,by simp [cells],?_,?_⟩
  · intro i v hv
    obtain rfl := List.mem_singleton.mp hv
    exact List.mem_map.mpr ⟨i.2,pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,rfl⟩
  intro i a z w eq
  apply inside
  intro v hv
  simp [applyMask,eq v (by simp [hv])]

theorem independent (port : Layout t m n h) (x : Bits h) :
    Tests 1 (m*m) (fun z => T port (x,z)) := by
  refine ⟨local_independent port x,fun i j a b ne => mask_test port x (different i j a b ne),
    fun i j ne a b => mask_test port x (zeros i j ne a b),
    fun i a b ne => mask_test port x (equal i a b ne),
    fun i a b => mask_test port x (constant i a b),?_⟩
  intro i a v f
  let read (y : Bool) := f (applyMask port x (fun _ => y) v)
  have orig (z : Tape t m n) : read (applyMask port x z v) = f (z v) := by
    rcases v with ⟨j,u|u⟩ <;> simp [read,applyMask]
  simpa only [T,orig] using mask_test port x (single i a v read)

end Verity.Transfer.LongDot
