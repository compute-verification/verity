module

public import security.Proofs.Examples.Transfer.RowMasks

/-! A cell reads only four vectors, two per axis. If a vector is
    fixed, at most b rows (or columns) use it since the other label
    distinguishes them. This is the only property of the code used
    to count how many cells are lost. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical

variable {t m n b h : Nat} (code : Code m b)

abbrev Tag (t b : Nat) := Fin t × Bool × Bool × Fin b

def tag (i : Cell t m) (s d : Bool) : Tag t b :=
  (i.1,s,d,code (axis i s) d)

def scope (i : Cell t m) :=
  [tag code i false false,tag code i false true,tag code i true false,tag code i true true]

def group (v : Source t n b) : Tag t b := (v.1,v.2.1,v.2.2.1,v.2.2.2.1)

private theorem reads (port : Layout t m n h) (x : Bits h) (i : Cell t m)
    (a : Slot n) (z w : Seed t n b)
    (eq : ∀ v, group v ∈ scope code i → z v = w v) :
    output code port (x,z) (i,a) = output code port (x,w) (i,a) := by
  have same s d k : z (i.1,s,d,code (axis i s) d,k) = w (i.1,s,d,code (axis i s) d,k) :=
    eq _ (by cases s <;> cases d <;> simp [group,scope,tag])
  have line_eq s k : line code z i.1 s (axis i s) k = line code w i.1 s (axis i s) k := by
    unfold line
    rw [same,same]
  have l (k : Fin n) : tape code port x z (left i k) = tape code port x w (left i k) :=
    congrArg (_ ^^ ·) (line_eq false (.inl k))
  have r (k : Fin n) : tape code port x z (right i k) = tape code port x w (right i k) :=
    congrArg (_ ^^ ·) (line_eq true (.inl k))
  have prior := sum_eq (i := i) a.1.val (fun k _ => ⟨l k,r k⟩)
  have bias_eq : tape code port x z (bias i) = tape code port x w (bias i) :=
    by
      change startBit code z i = startBit code w i
      have left : line code z i.1 false i.2.1 (.inr ()) = _ := line_eq false (.inr ())
      have right : line code z i.1 true i.2.2 (.inr ()) = _ := line_eq true (.inr ())
      unfold startBit
      rw [left,right]
      rfl
  change value _ i a = value _ i a
  unfold value state prod
  rw [prior,bias_eq,l,r]

private noncomputable def complete (d : Bool) (u v : Fin b) (fallback : Fin m) :=
  if h : ∃ p, code p d = u ∧ code p (!d) = v then h.choose else fallback

private theorem found (inj : Function.Injective code) (d : Bool) (p q : Fin m) :
    complete code d (code p d) (code p (!d)) q = p := by
  have ex : ∃ r, code r d = code p d ∧ code r (!d) = code p (!d) := ⟨p,rfl,rfl⟩
  simp only [complete,ex,dite_true]
  apply inj
  funext a
  by_cases h : a = d
  · exact h.symm ▸ ex.choose_spec.1
  rw [show a = !d from Bool.eq_not_of_ne h]
  exact ex.choose_spec.2

private noncomputable def affected (v : Tag t b) : List (Cell t m) :=
  (pairs (List.finRange b) (List.finRange m)).map fun p =>
    let i := complete code v.2.2.1 v.2.2.2 p.1 p.2
    (v.1,if v.2.1 then (p.2,i) else (i,p.2))

private theorem covers (inj : Function.Injective code) (i : Cell t m) (s d : Bool) :
    i ∈ affected code (tag code i s d) := by
  refine List.mem_map.mpr ⟨(code (axis i s) (!d),axis i (!s)),
    pairs_mem.mpr ⟨List.mem_finRange _,List.mem_finRange _⟩,?_⟩
  cases s <;> simp [tag,axis,found code inj]

theorem locality (inj : Function.Injective code) (port : Layout t m n h) (x : Bits h) :
    Locality (fun z => output code port (x,z)) 4 (b*m) := by
  refine ⟨by decide,Tag t b,group,scope code,affected code,fun _ => Nat.le_refl 4,
    by simp [affected],?_,reads code port x⟩
  intro i v hv
  simp [scope] at hv
  rcases hv with rfl|rfl|rfl|rfl <;> exact covers code inj _ _ _

end Verity.Transfer.LongDot.Shared
