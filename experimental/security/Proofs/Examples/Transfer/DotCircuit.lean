module

public import security.Proofs.Examples.Transfer.DotCheckpoints
public import security.Proofs.Examples.Transfer.OneBlock
public import security.Proofs.Examples.Transfer.Parity

/-! A single block producing all five checked vectors, including the
normal output. A private answer may use any q wires of the actual circuit. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.DotCheckpoints
open Verity Program FullHash

variable {m n : Nat}

private def arg (r : Fin 6) (b : Fin 2) : Bool ⊕ Fin 6 :=
  if r = 0 then .inl false
  else if r = 1 then .inl true
  else if r = 2 then .inr (if b = 0 then 0 else 1)
  else if r = 3 then .inr (if b = 0 then 0 else 2)
  else if r = 4 then .inr (if b = 0 then 1 else 2)
  else .inr (if b = 0 then 3 else 4)

private def values (a b c d : Bool) (r : Fin 6) :=
  let p := !(a && b)
  let q := !(c && d)
  let h := !(p && q)
  let u := !(p && h)
  let v := !(q && h)
  if r = 0 then p else if r = 1 then q else if r = 2 then h
  else if r = 3 then u else if r = 4 then v else !(u && v)

private def source (a b c d : Bool) (r : Fin 6) (i : Fin 2) :=
  Sum.elim (fun k => if i = 0 then (if k then c else a) else (if k then d else b))
    (values a b c d) (arg r i)

private theorem step : ∀ a b c d r, values a b c d r =
    !(source a b c d r 0 && source a b c d r 1) := by decide

private def left (w : W m n) (i : Cell m) (b : Bool) := w (.inr (i.1,false,b))
private def right (w : W m n) (i : Cell m) (b : Bool) := w (.inr (i.2,true,b))
private def eval (w : W m n) (i : Cell m × Fin 6) :=
  values (left w i.1 false) (right w i.1 false) (left w i.1 true) (right w i.1 true) i.2

theorem build (m n : Nat) :
    Low (6*(m*m)) (4*m) (@X m n) (Complexity.joint (Complexity.joint X inputs) answer)
      (6*(m*m)) (4*m) := by
  let ports : List (I m n) := (Listed.items (I := Fin m × Bool × Bool)).map
    (fun p => .inl (.inr p))
  have length : ports.length = 4*m := by
    change ((pairs (List.finRange m) (pairs bits bits)).map _).length = _
    simp [show bits.length = 2 by decide]; omega
  let rank (i : Cell m × Fin 6) := addr (addr i.1.1 i.1.2) i.2
  have inj : Function.Injective rank := by
    rintro ⟨⟨a,b⟩,r⟩ ⟨⟨c,d⟩,s⟩ eq
    obtain ⟨p,h⟩ := addr_eq (show addr (addr a b) r = addr (addr c d) s from eq)
    obtain ⟨e,f⟩ := addr_eq p
    rw [e,f,h]
  let first (i : Cell m) (b : Fin 2) (k : Bool) : I m n :=
    .inl (.inr (if b = 0 then (i.1,false,k) else (i.2,true,k)))
  let get (i : Cell m × Fin 6) (b : Fin 2) : I m n ⊕ Cell m × Fin 6 :=
    Sum.map (first i.1 b) (Prod.mk i.1) (arg i.2 b)
  have earlier : ∀ i b, Sum.elim (fun j => j ∈ ports)
       (fun j => (rank j).val < (rank i).val) (get i b) := by
    rintro ⟨i,r⟩ b
    have lt : ∀ r b, Sum.elim (fun _ => true) (fun j => decide (j.val < r.val)) (arg r b) = true := by decide
    have h := lt r b
    simp only [get]
    cases e : arg r b with
    | inl k =>
      let a := if b = 0 then (i.1,false,k) else (i.2,true,k)
      exact List.mem_map_of_mem (f := fun p => Sum.inl (β := Bool)
        (Sum.inr (α := Fin n) p)) (Listed.all a)
    | inr k =>
      rw [e] at h
      exact Nat.add_lt_add_right (show k.val < r.val from of_decide_eq_true h) _
  have law (w : W m n) (i : Cell m × Fin 6) : eval w i =
      !(Complexity.joint X eval w (get i 0) && Complexity.joint X eval w (get i 1)) := by
    have port (b) : Complexity.joint X eval w (get i b) =
        source (left w i.1 false) (right w i.1 false) (left w i.1 true) (right w i.1 true) i.2 b := by
      unfold get source
      cases arg i.2 b with
      | inl k => cases k <;> by_cases h : b = 0 <;>
          simp [Complexity.joint,first,X,h,left,right]
      | inr k => rfl
    rw [port,port]; exact step _ _ _ _ _
  have built := oneBlock X eval ports rank inj get earlier law
  rw [length] at built
  let pick : (I m n ⊕ R m) ⊕ Cell m → I m n ⊕ Cell m × Fin 6 :=
    Sum.elim (Sum.elim Sum.inl (fun p => .inr (p.1,p.2.castLE (by decide))))
      (fun i => .inr (i,5))
  have eq : Complexity.joint (Complexity.joint (@X m n) inputs) answer =
      fun w => Complexity.joint X eval w ∘ pick := by
    funext w p
    rcases p with (p|⟨i,r⟩)|i
    · rfl
    · have eq : ∀ a b c d (r : Fin 4), slot (a && b) (c && d) r =
          values a b c d (r.castLE (by decide)) := by decide
      exact eq (left w i false) (right w i false) (left w i true) (right w i true) r
    · have eq : ∀ a b c d, ((a && b) ^^ (c && d)) = values a b c d 5 := by decide
      exact eq (left w i false) (right w i false) (left w i true) (right w i true)
  rw [eq]; exact built.select pick

theorem transfer {C : CircuitDescription BitOp} {s q : Nat} (hm : 0 < m)
    (feed : C.Gate → I m n) (first : R m → C.Gate) (last : Cell m → C.Gate)
    (read : Fin q → C.Gate)
    (agree : ∀ w, trace C feed X w ∘ first = inputs w)
    (out : ∀ w, trace C feed X w ∘ last = answer w)
    (cap : C.computedGates.length ≤ 6*(m*m)+s) :
    6*(m*m) ≤ C.computedGates.length ∧
    ∃ r, r ≤ 4*s+q ∧ Low (6*(m*m)) (4*m) X (fun w => trace C feed X w ∘ read)
      (6*(m*m)+r) (4*m+2*r) :=
  five feed first last read agree out cap (by have := Nat.mul_pos hm hm; omega)
    (by omega) (build m n)
end Verity.Transfer.DotCheckpoints
