module

public import security.Proofs.Examples.Transfer.OnDemand

/-! Exact responses to every sampled parity, with one circuit per
    inspection. All other inputs remain unknown at circuit selection. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.LongDot.Shared
open Verity Program Classical SPOT
open FullHash (Listed width wires xor_two select)
open EdgeProducts (X)

private theorem parity_cost {W I J K : Type} [Listed I] [Listed K]
    (A : W → I → Bool) (base : I) (zero : ∀ w, A w base = false)
    (idx : K → J → I) (mask : J → Bool) (js : List J) :
    A ⟶[BitOp.eval,fun _ => True,js.length * (4*width K)]
      (fun w k => Batch.dot js mask (A w ∘ idx k)) := by
  induction js with
  | nil =>
    rw [List.length_nil,Nat.zero_mul]
    obtain ⟨C,size,f,r,ok⟩ := wires A (fun _ : K => base)
    exact ⟨C,size,f,r,fun w h => by
      rw [ok w h]
      funext k
      exact zero w⟩
  | cons j js ih =>
    obtain ⟨C,size,f,r,ok⟩ := xor_two (wires A (fun k => if mask j then idx k j else base)) ih
    refine ⟨C,by rw [List.length_cons,Nat.succ_mul]; omega,f,r,?_⟩
    intro w h
    rw [ok w h]
    funext k
    cases a : mask j <;> cases b : A w (idx k j) <;>
      simp [a,b,Batch.dot,zero,ShortMasks.parity]

variable {t n m b h q : Nat} (code : Code m b) (port : Layout t m n h)

def parityCost (n q : Nat) := queryCost n q + q*(4*(n*5)) + (n*5)*4

theorem one_answer (z : Batch.Query (Cell t m) (Slot n) q) (len : z.1.length = q) :
    X ⟶[BitOp.eval,fun _ => True,parityCost n q] (fun w (_ : Unit) =>
      Batch.answer (pairs (List.finRange n) (List.finRange 5)) (output code port w) z) := by
  let pick (i : Fin q) := z.1[i.val]'(by omega)
  let F (w : Event t n b h) := Sum.elim
    (fun p : Fin q × Slot n => output code port w (pick p.1,p.2)) (id : Bool → Bool)
  let G (w : Event t n b h) := Sum.elim (fun j : Slot n =>
    Batch.dot (List.finRange q) z.2.1 (fun i => output code port w (pick i,j))) (id : Bool → Bool)
  have a : X ⟶[BitOp.eval,fun _ => True,queryCost n q] F := by
    have key := Complexity.together BitOp.eval _ (on_demand code port pick)
      (wires X (fun bit : Bool => .inl (.inr bit)))
    rwa [Nat.add_zero] at key
  have size : width (Slot n) = n*5 := by
    change (pairs (List.finRange n) (List.finRange 5)).length = _
    simp
  have c : F ⟶[BitOp.eval,fun _ => True,q*(4*(n*5))] G := by
    have p := parity_cost F (.inr false) (fun _ => rfl)
      (fun j i => .inl (i,j)) z.2.1 (List.finRange q)
    have key := Complexity.together BitOp.eval _ p (wires F Sum.inr)
    rwa [Nat.add_zero,List.length_finRange,size] at key
  have d := parity_cost G (.inr false) (fun _ => rfl) (fun (_ : Unit) => Sum.inl)
    z.2.2 (pairs (List.finRange n) (List.finRange 5))
  rw [show width Unit = 1 by rfl,pairs_length,List.length_finRange,List.length_finRange] at d
  obtain ⟨C,le,f,r,ok⟩ := Complexity.compose_direct BitOp.eval _
    (Complexity.compose_direct BitOp.eval _ a c) d
  refine ⟨C,le,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  have eq (j : Slot n) : (fun i => Batch.slice (output code port w) z.1 (r := q) i j) =
      (fun i : Fin q => output code port w (pick i,j)) := by
    funext i
    simp [Batch.slice,List.getElem?_eq_getElem (show i.val < z.1.length by omega),pick]
  simp only [Batch.answer,Batch.parity2,eq]
  rfl


/-- One fixed set of probes, exact answers to every probe. -/
theorem all_answers (zs : List (Batch.Query (Cell t m) (Slot n) q))
    (valid : ∀ z ∈ zs, z.1.length = q) :
    X ⟶[BitOp.eval,fun _ => True,zs.length * parityCost n q]
      (fun w (z : {z // z ∈ zs}) => Batch.answer
        (pairs (List.finRange n) (List.finRange 5)) (output code port w) z.val) := by
  induction zs with
  | nil =>
    have void (i : {z : Batch.Query (Cell t m) (Slot n) q // z ∈ ([] : List _)}) : False :=
      List.not_mem_nil i.property
    obtain ⟨C,size,f,r,ok⟩ := wires (@X (Source t n b) h) (fun z => False.elim (void z))
    exact ⟨C,by simpa using size,f,r,fun _ _ => funext fun z => (void z).elim⟩
  | cons z zs ih =>
    let which (i : {a // a ∈ z :: zs}) : Unit ⊕ {a // a ∈ zs} :=
      if e : i.val = z then .inl () else .inr ⟨i.val,(List.mem_cons.mp i.property).resolve_left e⟩
    have point := one_answer code port z (valid z (List.mem_cons_self ..))
    have rest := ih (fun a ha => valid a (List.mem_cons_of_mem _ ha))
    obtain ⟨C,size,f,r,ok⟩ := select (Complexity.together BitOp.eval _ point rest) which
    refine ⟨C,by rw [List.length_cons,Nat.succ_mul]; omega,f,r,?_⟩
    intro w _
    rw [ok w trivial]
    funext i
    by_cases e : i.val = z <;> simp [which,Complexity.joint,e]

namespace Example

theorem count_draws {I : Type} {ids xs : List I} {n : Nat}
    (h : xs ∈ draws ids n) : xs.length = n := by
  induction n generalizing xs with
  | zero => simp [draws] at h; simp [h]
  | succ n ih =>
    obtain ⟨i,_,m⟩ := List.mem_flatMap.mp h
    obtain ⟨ys,u,rfl⟩ := List.mem_map.mp m
    exact congrArg Nat.succ (ih u)

abbrev post := 333 * parityCost terms rate

theorem costs : post = 137009562624 ∧
    post * 5000000 < cap ∧ (post+extra) * 5 < cap := by decide

theorem disclosed {as : List (Bits rate)} {bs : List (S → Bool)}
    {zs : List Probe} (mem : zs ∈ batches as bs) (key : Key) :
    (@X V inputBits) ⟶[BitOp.eval,fun _ => True,post+extra]
      Complexity.joint (fun w (z : {z // z ∈ zs}) =>
        Batch.answer slots (output (label grid) (Raw.port key) w) z.val)
        (fun w => Raw.target key w.1) := by
  have valid (z : Probe) (h : z ∈ zs) : z.1.length = rate := by
    have here {I : Type} {l v : List I} {x : I} {n : Nat}
        (p : v ∈ draws l n) (u : x ∈ v) : x ∈ l := by
      induction n generalizing v with
      | zero => simp [draws] at p; simp [p] at u
      | succ n ih =>
        obtain ⟨i,m,k⟩ := List.mem_flatMap.mp p
        obtain ⟨ys,r,rfl⟩ := List.mem_map.mp k
        rcases List.mem_cons.mp u with rfl|s
        · exact m
        · exact ih r s
    exact Offsets.size (k := 15) (shift := offset) (ids := Positive.ids tiles side) (pairs_mem.mp (here mem h)).1
  have a := all_answers (label grid) (Raw.port key) zs valid
  rw [show zs.length = 333 from count_draws mem] at a
  exact Complexity.together BitOp.eval _ a (unmasked key)

end Example
end Verity.Transfer.LongDot.Shared
