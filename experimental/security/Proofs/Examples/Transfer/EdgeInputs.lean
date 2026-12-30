module

public import security.Proofs.Transfer.ProductInputs
public import security.Proofs.Examples.Transfer.EdgeProducts

/-! One block after sampling the effective operands. The complete trace
    is recovered on agreement, with arbitrary task input distribution.
    In particular no term depends on the length of the private answer. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.EdgeProducts
open Verity Program InputComplexity FullHash Parents Classical

variable {V J : Type} [Listed V] {n d maxDegree s num den : Nat} {b : Cost}
    {xs : List (Bits n)} {rs : List (V → Bool)}
    {C : CircuitDescription BitOp} {feed : C.Gate → Ports V n}
    {E : Draw V n → Prop}

theorem whole (port : V → Fin n ⊕ Bool) (left right : J → V)
    (apart : ∀ i, left i ≠ right i)
    (distinct : ∀ i j, (left j = left i ∨ left j = right i) →
      (right j = left i ∨ right j = right i) → j = i)
    (incident : V → List J) (degree : ∀ v, (incident v).length ≤ maxDegree)
    (covers : ∀ j v, left j = v ∨ right j = v → j ∈ incident v)
    (js : List J) (nd : js.Nodup)
    (coins : Uniform rs) (data : 0 < xs.length)
    (tail : den * 31^(d+1) ≤ num * 32^(d+1))
    (agree : Matches E (trace C feed X) (T port left right) (fun _ => True) (fun j => j ∈ js))
    (large : num * (pairs xs rs).length < den * hits (pairs xs rs) E)
    (room : C.computedGates.length ≤ 2*(js.length-5*d*maxDegree)+s)
    (hc : 1 ≤ b.cLoc) (hk : 2 ≤ b.kLoc)
    (localWork : js.length+s ≤ b.cLoc) (localBits : 2*s+width V ≤ b.kLoc)
    (work : width V+js.length+s ≤ b.cTot) (bits : 3*width V+2*s ≤ b.kTot) :
    DistributionalComm (pairs xs rs) Prod.fst xs raw b E (trace C feed X) := by
  obtain ⟨l,F,uniq,stay,count,sub,fixed,tests⟩ :=
    probes port left right apart distinct incident degree covers js nd coins tail large
  have small := uniq.length_le_of_subset stay
  let pos := List.length_pos_of_mem (coins.full (fun _ => false))
  let J' := {j // j ∈ l}
  have matched : Matches E (trace C feed X) (fun w (j : J') => T port left right w j.val)
      (fun _ => True) (fun _ => True) := fun j _ => agree j.val (stay j.property)
  obtain ⟨pin,ok⟩ := pins (C := C) (feed := feed) (X := X) matched
  have test w hw := ok w (sub w hw)
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pin) tests.toTests test
  refine ⟨_,rs,draw port,by rw [pairs_length]; exact Nat.mul_pos pos data,draw_law port coins,?_⟩
  intro r
  let expected (j : J') := r (left j.val) && r (right j.val)
  have same (x) (hx : E (draw port r x)) : trace C feed X (draw port r x) ∘ pin = expected := by
    rw [ok _ hx]
    funext j
    simp [T,draw,expected,cancel]
  let extra := (Listed.items (I := V)).map (Sum.inr (α := Fin n ⊕ Bool))
  have split : ∀ p, (∀ w z, F w → F z → X w p = X z p) ∨ p ∈ extra ∨
      ∀ x y, X (draw port r x) p = X (draw port r y) p := by
    rintro (i|v)
    · exact .inl (fun w z hw hz => by simp [X,fixed w z hw hz])
    · exact .inr (.inl (List.mem_map_of_mem (Listed.all v)))
  have len : l.attach.length = l.length := List.length_attach
  obtain ⟨out,⟨g,K,lo,ki,h⟩,eq⟩ := a.input_bound (s := s) (B := width V) tests test
    l.attach (attach_nd uniq) (by omega) (draw port r) (E ∘ draw port r) expected same extra
    (by simp [extra,width]) split (c := b.cLoc) (by omega) localBits
  change g ≤ l.attach.length+s at lo
  change K ≤ 2*s+width V at ki
  exact ⟨fun _ => rfl,out,⟨_,_,by omega,by omega,(seed port hc hk r).seq h⟩,eq⟩

end Verity.Transfer.EdgeProducts
