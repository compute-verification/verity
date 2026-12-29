import security.Proofs.Examples.Transfer.SameInputs
import security.Proofs.Examples.Transfer.ConditionalPairs

/-! The same two computations admit another proof. The three matched
    products are shared. After supplying every checked value, the other
    six products still require additional gates. -/
set_option autoImplicit false
namespace Verity.Transfer.SameInputs
open Verity Program FullHash EdgeExample Classical

variable {t : Nat} {xs : List (Data t)} {C : CircuitDescription BitOp}

def unequal : List (Fin 3 × Fin 3) := [(0,1),(0,2),(1,0),(1,2),(2,0),(2,1)]

theorem off : ∀ i j : Fin 3, (i,j) ∈ unequal ↔ i ≠ j := by decide

def extra (t : Nat) : List (Private t) := pairs (List.finRange t) unequal

theorem count : (extra t).length = 6*t := by
  rw [extra,pairs_length,List.length_finRange,show unequal.length = 6 from rfl,Nat.mul_comm]

theorem mem (i : Private t) : i ∈ extra t ↔ i.2.1 ≠ i.2.2 := by
  rw [extra,pairs_mem,off]
  simp

abbrev discount := 4*(11*64-1)*3

set_option exponentiation.threshold 1000 in
/-- Conditional hardness counts only the six additional outputs. -/
theorem conditional (u : Uniform xs) :
    SourceBound xs (Complexity.joint id T) (PairTask.values left right)
      (6*t-discount) 1 (2^64) := by
  have tail : 2^64 * 15^(11*64) ≤ 1 * 16^(11*64) := by
    rw [Nat.pow_mul,Nat.pow_mul,← Nat.mul_pow,Nat.one_mul]
    exact Nat.pow_le_pow_left (by decide) _
  rw [← count]
  apply PairTask.conditional_sources (d := 11*64-1) left right _ distinct incident
    degree covers (extra t) (pairs_unique (List.nodup_finRange _) (by decide)) _ u.patterns tail
  intro i hi p
  have diff := (mem i).mp hi
  rcases p with v|⟨j,k⟩
  · refine ⟨[v],by simp,?_,fun w z eq => eq v (by simp)⟩
    simp only [List.mem_singleton]
    exact fun h => apart i (h.1.trans h.2.symm)
  refine ⟨[row j,col j],by simp,?_,?_⟩
  · simp [row,col,left,right]
    grind
  intro w z same
  change T w (j,k) = T z (j,k)
  simp [T,XorBlocks.values,same (row j) (by simp),same (col j) (by simp)]

/-- The cost of producing both vectors is at most 18t. No second copy
    of the first NAND of any XOR is needed. -/
theorem together (pos : 0 < t) :
    (id : Data t → Data t) ⟶[BitOp.eval,fun _ => True,18*t]
      Complexity.joint T (PairTask.values left right) := by
  let Extra := {j // j ∈ extra t}
  letI : Listed Extra := ⟨(extra t).attach,List.mem_attach _⟩
  let a (j : Extra) : V t ⊕ Checked t := .inl (left j.val)
  let b (j : Extra) : V t ⊕ Checked t := .inl (right j.val)
  let out (j : Private t) : Extra ⊕ V t ⊕ Checked t :=
    if h : j ∈ extra t then .inl ⟨j,h⟩ else .inr (.inr ((j.1,j.2.1),0))
  let pick : Checked t ⊕ Private t → Extra ⊕ V t ⊕ Checked t :=
    Sum.elim (Sum.inr ∘ Sum.inr) out
  have joint := Complexity.compose_direct BitOp.eval _ (checked_simple pos).fits
    (parallel _ a b)
  obtain ⟨D,g,f,p,ok⟩ := select joint pick
  have e : width Extra = 6*t := by
    change (extra t).attach.length = _
    simp [count]
  rw [e] at g
  refine ⟨D,by omega,f,p,?_⟩
  intro w hw
  rw [ok w hw]
  funext i
  rcases i with j|⟨i,j,k⟩
  · rfl
  change appendNand (Complexity.joint id T) a b w (out (i,j,k)) =
    PairTask.values left right w (i,j,k)
  by_cases h : (i,j,k) ∈ extra t
  · unfold out
    rw [dite_eq_left h]
    rfl
  have eq : j = k := by simpa [mem] using h
  unfold out
  rw [dite_eq_right h,eq]
  rfl

/-- Same experiment as SameInputs.security. A larger gate cap suffices
    under the direct conditional lower bound. -/
theorem by_additional_gates {hs : List ((Checked t → Bool) → Bits 128)}
    (pos : 0 < t) (u : Uniform xs) (tables : Uniform hs)
    (room : max (12*t) C.computedGates.length + loss + discount < 18*t)
    (feed : Bits 128 → C.Gate → V t) (pin : Bits 128 → Checked t → C.Gate)
    (out : Bits 128 → Private t → C.Gate) (query : Data t → Checked t → Bool)
    (before : ∀ z w, trace C (feed z) id w ∘ pin z = query w)
    (reply : Data t → Bits 128 → Bits 128) :
    Task.Joint (pairs xs hs) Prod.fst
      (fun p => reply p.1 (p.2 (query p.1)) = p.2 (T p.1))
      (fun p => let z := p.2 (query p.1)
                trace C (feed z) id p.1 ∘ out z)
      Q (2^128+2^64) (2^64*2^128) := by
  have : Nonempty (V t) := ⟨⟨0,pos⟩,false,0⟩
  have corr := vector_correspondence (C := C) xs id T tables query reply feed pin before
  let B := C.computedGates.length - (12*t-loss)
  have hard := (conditional u).hardness.task_bound (B := B) (by unfold B; unfold loss discount at *; omega)
  have h := corr.conditional (α := 1) out hard (fun z agree large =>
    (checked_sources u).residual (C := C) (feed := feed z) agree large (by unfold B; omega))
  rw [Nat.max_self,Nat.one_mul] at h
  exact h

end Verity.Transfer.SameInputs
