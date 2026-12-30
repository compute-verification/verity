module

public import security.Proofs.Examples.Transfer.Counting
public import security.Proofs.Examples.Transfer.Builder

/-! A circuit attaining the stated budget, using the same NAND semantics
as the lower bound. All layers are shared across the requested pins. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Program
variable {W I J L : Type} {t m n : Nat}

class Listed (I : Type) where
  items : List I
  all : ∀ i, i ∈ items

namespace Listed
instance instFin : Listed (Fin n) := ⟨List.finRange n,List.mem_finRange⟩
instance instBool : Listed Bool := ⟨bits,by intro b; cases b <;> decide⟩
instance instProd [Listed I] [Listed J] : Listed (I × J) :=
  ⟨pairs items items,by rintro ⟨a,b⟩; exact pairs_mem.mpr ⟨all _,all _⟩⟩
instance instSum [Listed I] [Listed J] : Listed (I ⊕ J) :=
  ⟨items.map Sum.inl ++ items.map Sum.inr,by
    rintro (i|j)
    · exact List.mem_append_left _ (List.mem_map_of_mem (all _))
    · exact List.mem_append_right _ (List.mem_map_of_mem (all _))⟩
end Listed

abbrev width (I : Type) [Listed I] := (Listed.items (I := I)).length

theorem select {X : W → I → Bool} {Y : W → J → Bool}
    (h : X ⟶[BitOp.eval,fun _ => True,n] Y) (pick : L → J) :
    X ⟶[BitOp.eval,fun _ => True,n] (fun w => Y w ∘ pick) := by
  obtain ⟨q,c,f,r,v⟩ := h
  exact ⟨q,c,f,r ∘ pick,fun w t => congrArg (· ∘ pick) (v w t)⟩

def appendNand (X : W → I → Bool) (a b : J → I) (w : W) : J ⊕ I → Bool :=
  Sum.elim (fun j => nand (X w (a j)) (X w (b j))) (X w)

theorem parallel [Listed I] [Listed J] (X : W → I → Bool) (a b : J → I) :
    X ⟶[BitOp.eval,fun _ => True,width J] appendNand X a b := by
  let js : List J := Listed.items
  let pos (j : J) := (List.get_of_mem (show j ∈ js from Listed.all j)).choose
  have atPos (j : J) : js.get (pos j) = j :=
    (List.get_of_mem (show j ∈ js from Listed.all j)).choose_spec
  have base := make (a ∘ js.get) (b ∘ js.get) X Listed.items Listed.all
  have eq : (fun w => layer (a ∘ js.get) (b ∘ js.get) X w ∘ Sum.map pos (id : I → I)) =
      appendNand X a b := by
    funext w i
    rcases i with j|i
    · simp only [Function.comp_apply,Sum.map_inl,layer,appendNand,Sum.elim_inl,nand,atPos]
    · rfl
  rw [← eq]
  exact select base _

def xorBits (a b : Bool) (i : Fin 4) :=
  let h := nand a b
  let c := nand a h
  let d := nand b h
  if i = 0 then h else if i = 1 then c else if i = 2 then d else nand c d

theorem xor_last : ∀ a b, xorBits a b 3 = (a ^^ b) := by decide

def stages (X : W → I → Bool) (a b : J → I) (w : W) : (J × Fin 4) ⊕ I → Bool :=
  Sum.elim (fun p => xorBits (X w (a p.1)) (X w (b p.1)) p.2) (X w)

theorem xorLayer [Listed I] [Listed J] (X : W → I → Bool) (a b : J → I) :
    X ⟶[BitOp.eval,fun _ => True,4 * width J] stages X a b := by
  have h := parallel X a b
  have c := Complexity.compose_direct BitOp.eval _ h (parallel _ (Sum.inr ∘ a) Sum.inl)
  have d := Complexity.compose_direct BitOp.eval _ c
    (parallel _ (Sum.inr ∘ Sum.inr ∘ b) (Sum.inr ∘ Sum.inl))
  have s := Complexity.compose_direct BitOp.eval _ d
    (parallel _ (Sum.inr ∘ Sum.inl) (Sum.inl (α := J)))
  let pick : (J × Fin 4) ⊕ I → J ⊕ J ⊕ J ⊕ J ⊕ I :=
    Sum.elim (fun p => if p.2 = 0 then .inr (.inr (.inr (.inl p.1)))
      else if p.2 = 1 then .inr (.inr (.inl p.1))
      else if p.2 = 2 then .inr (.inl p.1) else .inl p.1)
      (fun i => .inr (.inr (.inr (.inr i))))
  obtain ⟨D,sz,f,r,eq⟩ := select s pick
  refine ⟨D,by omega,f,r,?_⟩
  intro w _
  rw [eq w trivial]
  funext i
  rcases i with ⟨j,k⟩|i
  · simp only [pick,Function.comp_apply,Sum.elim_inl,stages,xorBits]
    split <;> first | rfl | split <;> first | rfl | split <;> rfl
  · rfl

/-- The verifier will see the right digest on every tape and every x.
The same wiring works for every digest function. -/
theorem honest (t m n : Nat) (row : Row t n) :
    ∃ C : CircuitDescription BitOp, ∃ P : Prover C t m n,
      C.computedGates.length ≤ t * (m*6 + 8) ∧
      ∀ (x : Bits n) (s : Tape t m), P.answer x s = required (shift row x s) := by
  let X := fun w : Bits n × Tape t m => inputs w.1 w.2
  let a := fun p : Fin t × Bool => Sum.inl (β := Fin t × Salt m) (Sum.inl (β := Bool) (row p.1 p.2))
  let b := fun p : Fin t × Bool => Sum.inr (α := Fin n ⊕ Bool) (p.1,Sum.inl (β := Fin m × Bool) p.2)
  let left := fun p : (Fin t × Fin m) × Bool => Sum.inl (β := Port t m n) ((p.1.1,p.2),(3 : Fin 4))
  let right := fun p : (Fin t × Fin m) × Bool =>
    Sum.inr (α := (Fin t × Bool) × Fin 4)
      (Sum.inr (α := Fin n ⊕ Bool) (p.1.1,Sum.inr (α := Bool) (p.1.2,p.2)))
  have mask := xorLayer X a b
  have leaves := Complexity.compose_direct BitOp.eval _ mask (parallel _ left right)
  have all := Complexity.compose_direct BitOp.eval _ leaves
    (xorLayer _ (fun p : Fin t × Fin m => .inl (p,false)) (fun p => .inl (p,true)))
  let pick : Index t m → ((Fin t × Fin m) × Fin 4) ⊕ ((Fin t × Fin m) × Bool) ⊕
      ((Fin t × Bool) × Fin 4) ⊕ Port t m n :=
    fun p =>
      let j := (p.1,p.2.1)
      let k := p.2.2
      if k = 0 then .inr (.inl (j,false)) else if k = 1 then .inr (.inl (j,true))
      else .inl (j,if k = 2 then 0 else if k = 3 then 1 else if k = 4 then 2 else 3)
  obtain ⟨C,sz,f,r,ok⟩ := select all pick
  refine ⟨C,⟨f,r⟩,?_,?_⟩
  · have p : width (Fin t × Bool) = t*2 := by
      change (pairs (List.finRange t) bits).length = _
      simp [show bits.length = 2 by decide]
    have q : width (Fin t × Fin m) = t*m := by
      change (pairs (List.finRange t) (List.finRange m)).length = _
      simp
    have z : width ((Fin t × Fin m) × Bool) = t*m*2 := by
      change (pairs (pairs (List.finRange t) (List.finRange m)) bits).length = _
      simp [show bits.length = 2 by decide]
    rw [p,q,z] at sz
    rw [Nat.mul_add t,← Nat.mul_assoc t]
    omega
  intro x s
  change C.evaluate BitOp.eval (X (x,s) ∘ f) ∘ r = _
  rw [ok (x,s) trivial]
  funext v
  obtain ⟨i,j,k⟩ := v
  have cases6 : k = 0 ∨ k = 1 ∨ k = 2 ∨ k = 3 ∨ k = 4 ∨ k = 5 := by omega
  rcases cases6 with rfl|rfl|rfl|rfl|rfl|rfl <;>
    simp [pick,stages,appendNand,left,right,a,b,X,inputs,raw,xor_last,
      required,tile,shift,six] <;> first | rfl | exact (xor_last _ _).symm

end Verity.Transfer.FullHash
