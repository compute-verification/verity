module

public import Proofs.Constructions.FlockTyped.Deployed
public import Proofs.Constructions.FlockTyped.RingSwitchPhase
public import Proofs.Flock.Soundness.Refine.OpeningConverse

/-! The deployed packing of 128 bits into a word: its bits and monomials (`packing`), with the facts the ring switch's
law takes (`packing_facts`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open FlockSoundness FlockSoundness.Refine
open _root_.Flock (F128)

/-- **The deployed packing**: bit v of a word, its byte j, and the monomial x^v. -/
def packing : Packing F128 where
  bit e v := e.bit v.val
  byte e j := ⟨e.byte j.val, e.byte_lt j.val⟩
  byte_bit e j k := e.testBit_byte j.isLt k.isLt
  basis v := F128.monomial v.val

theorem unpack_bit (a : F128) (u : Fin 128) :
    FlockLevel3.unpack (read a) u = if a.bit u.val then 1 else 0 := unpack_fOf a u

theorem packing_facts : PackingFacts packing where
  bit_add a b u := by
    have h := congrFun (map_add FlockLevel3.unpackHom (read a) (read b)) u
    rw [← map_add read] at h
    change FlockLevel3.unpack (read (a + b)) u = FlockLevel3.unpack (read a) u + FlockLevel3.unpack (read b) u at h
    rw [unpack_bit, unpack_bit, unpack_bit] at h
    change (a + b).bit u.val = (a.bit u.val ^^ b.bit u.val)
    generalize (a + b).bit u.val = x at h ⊢
    generalize a.bit u.val = y at h ⊢
    generalize b.bit u.val = w at h ⊢
    revert h x y w
    decide
  bit_pack b u := by
    have e : read (packing.pack b) = FlockLevel3.pack fun v => if b v then 1 else 0 := by
      rw [pack_eq, map_sum, pack_eq_sum]
      refine Finset.sum_congr rfl fun v _ => ?_
      cases b v
      · simp only [Bool.false_eq_true, ↓reduceIte]; exact map_zero read
      · simp only [↓reduceIte, packing]; rfl
    have h := congrFun (congrArg FlockLevel3.unpack e) u
    rw [unpack_bit, FlockLevel3.unpack_pack] at h
    change (packing.pack b).bit u.val = b u
    cases hb : b u <;> cases hp : (packing.pack b).bit u.val <;> simp_all
  pack_bit e := by
    apply read.injective
    rw [pack_eq, map_sum, ← FlockLevel3.pack_unpack (read e), pack_eq_sum]
    refine Finset.sum_congr rfl fun v _ => ?_
    rw [unpack_bit]
    change read (if e.bit v.val then F128.monomial v.val else 0) = _
    cases e.bit v.val
    · simp only [Bool.false_eq_true, ↓reduceIte, zero_ne_one]; exact map_zero read
    · simp only [↓reduceIte]; rfl

end Constructions.FlockTyped.Deployed
