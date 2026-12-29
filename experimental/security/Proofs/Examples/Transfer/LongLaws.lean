import security.Proofs.Examples.Transfer.LongCircuit
import security.Proofs.Examples.Transfer.LongTests

/-! The five local tests used for either mask distribution. The
    circuit, sampling rule and private task do not appear here. -/
set_option autoImplicit false
namespace Verity.Transfer.LongDot
open Verity Program Classical
variable {V : Type} {t m n h : Nat}

/-- Each test can be forced by changing at most six seed bits in
    the specified matrix instances. -/
structure Tests (group : V → Fin t) (Y : (V → Bool) → Cell t m × Slot n → Bool) : Prop where
  different : ∀ i j a b, (i,a) ≠ (j,b) → LocalTest group [i.1,j.1] 6
    (fun z => Y z (i,a) ≠ Y z (j,b))
  zeros : ∀ i j, i ≠ j → ∀ a b, LocalTest group [i.1,j.1] 6
    (fun z => Y z (i,a) = false ∧ Y z (j,b) = false)
  equal : ∀ i a b, a ≠ b → LocalTest group [i.1,i.1] 6
    (fun z => Y z (i,a) = Y z (i,b))
  constant : ∀ i a b, LocalTest group [i.1] 6 (fun z => Y z (i,a) ≠ b)
  single : ∀ i a v (f : Bool → Bool), LocalTest group [i.1,group v] 6
    (fun z => Y z (i,a) ≠ f (z v))

private theorem mask_test {P : Tape t m n → Prop} {s : List (Fin t)}
    (port : Layout t m n h) (x : Bits h) (test : LocalTest Prod.fst s 6 P) :
    LocalTest Prod.fst s 6 (fun z => P (applyMask port x z)) := by
  have same (z w : Tape t m n) (v) (e : z v = w v) :
      applyMask port x z v = applyMask port x w v := by simp [applyMask,e]
  obtain ⟨locality,l,len,sub,force⟩ := test
  refine ⟨fun z w hz => locality _ _ (fun v hv => same _ _ _ (hz v hv)),l,len,sub,?_⟩
  intro z
  obtain ⟨w,eq,ok⟩ := force (applyMask port x z)
  refine ⟨applyMask port x w,?_,by simpa only [cancel] using ok⟩
  intro v hv
  simpa only [cancel] using same _ _ v (eq v hv)

theorem independent (port : Layout t m n h) (x : Bits h) :
    Tests Prod.fst (fun z => T port (x,z)) := by
  refine ⟨fun i j a b ne => mask_test port x (different i j a b ne),
    fun i j ne a b => mask_test port x (zeros i j ne a b),
    fun i a b ne => mask_test port x (equal i a b ne),
    fun i a b => mask_test port x (constant i a b),?_⟩
  intro i a v f
  let read (y : Bool) := f (applyMask port x (fun _ => y) v)
  have orig (z : Tape t m n) : read (applyMask port x z v) = f (z v) := by
    rcases v with ⟨j,u|u⟩ <;> simp [read,applyMask]
  simpa only [T,orig] using mask_test port x (single i a v read)

end Verity.Transfer.LongDot
