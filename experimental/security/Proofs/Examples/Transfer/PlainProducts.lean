module

public import security.Proofs.Examples.Transfer.Implication
public import security.Proofs.Transfer.ProductInputs

/-! Replace implication with AND at exactly the same circuit budget.
    The prover may choose any wiring, including its private output wires. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash Parents
variable {m d s num den : Nat} {rs : List (R m)}
  {C : CircuitDescription BitOp} {feed : C.Gate → Port m}

def product (w : W m) (i : Fin m) := w.2 (i,false) && w.2 (i,true)

theorem honest_product : (@X m) ⟶[BitOp.eval,fun _ => True,2*m] product := by
  let first := parallel (@X m) (fun i => .inr (i,false)) (fun i => .inr (i,true))
  have both := Complexity.compose_direct BitOp.eval _ first (parallel _ Sum.inl Sum.inl)
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at both
  rw [Nat.two_mul]
  obtain ⟨C,size,f,r,ok⟩ := select both Sum.inl
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext i
  simp [appendNand,X,FixedGates.inputs,nand,product]

abbrev budget (m s : Nat) : Cost := ⟨m+s+1,2*s+2,m+s,2*s⟩

theorem independent_probes {E : W m → Prop} (coins : Uniform rs) (x : Fin m)
    (high : 31^(d+1) * (rs.map (Prod.mk x)).length <
      32^(d+1) * hits (rs.map (Prod.mk x)) (fun w => E w ∧ w.1 = x)) :
    ∃ (l : List (Fin m)) (F : W m → Prop), l.Nodup ∧ m ≤ l.length + 5*d ∧
      (∀ w, F w → E w ∧ w.1 = x) ∧
      Probes X (fun w (j : {i // i ∈ l}) => product w j.val) F := by
  let good (w : W m) := E w ∧ w.1 = x
  let left (i : Fin m) := (i,false)
  let right (i : Fin m) := (i,true)
  have dep : ∀ _ : Fin m, ∀ p, ∃ v, ∀ w z : W m, good w → good z → w.2 v = z.2 v →
      X w p = X z p := by
    rintro i (q|v)
    · exact ⟨left i,fun w z a b _ => by simp [X,FixedGates.inputs,a.2,b.2]⟩
    exact ⟨v,fun _ _ _ _ h => h⟩
  let flip (v : Fin m × Bool) (w : W m) :=
    (w.1,fun i => if i = v then !w.2 i else w.2 i)
  have permutation v : ((rs.map (Prod.mk x)).map (flip v)).Perm (rs.map (Prod.mk x)) := by
    let f (r : R m) (i) := if i = v then !r i else r i
    have inv := coins.perm f (fun r => funext fun i => by by_cases e : i = v <;> simp [f,e])
    simpa [Function.comp_def,f,flip] using inv.map (Prod.mk x)
  obtain ⟨l,F,uniq,_,count,sub,tests⟩ := dense_products (T := product) (X := X)
    (d := d) Prod.snd flip permutation (by intros; simp [flip]) left right (by simp [left,right])
    (by simp [left,right]) (fun _ _ _ => rfl) dep
    (fun v => [v.1]) (maxDegree := 1) (by simp) (by rintro j v (rfl|rfl) <;> simp [left,right])
    _ (List.nodup_finRange m) high
  exact ⟨l,F,uniq,by simpa using count,sub,tests⟩

/-- No task-distribution assumption. The fixed challenge and all
    products are literals in the comparison. -/
theorem product_transfer {E : W m → Prop}
    (coins : Uniform rs) (tail : den*31^(d+1) ≤ num*32^(d+1))
    (room : C.computedGates.length ≤ 2*(m-5*d)+s)
    (pin : Fin m → C.Gate)
    (agree : ∀ w, E w → trace C feed X w ∘ pin = product w)
    (large : num*(pairs (List.finRange m) rs).length <
      den*hits (pairs (List.finRange m) rs) E) :
    DistributionalComm (pairs (List.finRange m) rs) Prod.fst (List.finRange m)
      (FixedGates.data u) (budget m s) E (trace C feed X) := by
  obtain ⟨x,high⟩ := large_fiber (Nat.pow_pos (by decide : 0 < 32)) tail large
  obtain ⟨l,F,uniq,count,sub,tests⟩ := independent_probes (E := E) coins x high
  have upper := uniq.length_le_of_subset (show l ⊆ List.finRange m from fun _ _ => List.mem_finRange _)
  rw [List.length_finRange] at upper
  let pick (j : {i // i ∈ l}) := pin j.val
  have checked : ∀ w, F w → trace C feed X w ∘ pick =
      fun i => product w i.val := fun w h =>
    funext fun i => congrFun (agree w (sub w h).1) i.val
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pick) tests.toTests checked
  have pos := List.length_pos_of_mem (coins.full (fun _ => false))
  refine ⟨_,rs,fun r y => (y,r),?_,?_,?_⟩
  · rw [pairs_length,List.length_finRange]
    exact Nat.mul_pos pos (Nat.lt_of_le_of_lt (Nat.zero_le x.val) x.isLt)
  · intro P
    rw [swap rs _ _]
    simp [Nat.mul_comm]
  intro r
  let D := FixedGates.data (@u m)
  let bank (y) := Sum.elim (X (y,r)) (id : Bool → Bool)
  have cheap : Low (m+s+1) (2*s+2) D bank 0 0 := by
    let layout : Port m ⊕ Bool → Fin m ⊕ Bool :=
      Sum.elim (Sum.elim id (fun v => .inr (r v))) Sum.inr
    have h := make (n := 0) Fin.elim0 Fin.elim0 D Listed.items Listed.all
    have eq : (fun y => layer Fin.elim0 Fin.elim0 D y ∘ Sum.inr ∘ layout) = bank := by
      funext y p
      rcases p with (i|v)|b <;> rfl
    have g := select h (Sum.inr ∘ layout)
    rw [eq] at g
    exact Low.of_gates (by omega) (by omega) g
  have len : l.attach.length = l.length := List.length_attach
  obtain ⟨out,⟨g,K,lo,ki,h⟩,eq⟩ := a.input_bound (s := s) tests checked
    l.attach (attach_nd uniq) (by omega) (fun y => (y,r)) (fun y => E (y,r))
    (fun i => product (x,r) i.val) (fun y h => funext fun i => congrFun (agree _ h) i.val)
    [] (Nat.le_refl 0) (by
      rintro (p|v)
      · exact .inl (fun w z hw hz => by simp [X,FixedGates.inputs,(sub w hw).2,(sub z hz).2])
      exact .inr (.inr (fun _ _ => rfl))) (c := m+s+1) (k := 2*s+2) (by omega) (by omega)
  change g ≤ l.attach.length+s at lo
  change K ≤ 2*s+0 at ki
  refine ⟨fun _ => rfl,out,⟨_,_,?_,?_,cheap.seq h⟩,eq⟩ <;> simp <;> omega

/-- Compare OneCold.joint. Change just the binary function. The task,
    challenges, cap and unrestricted choice of private wires stay the same. -/
theorem contrast {m : Nat} (large : 256*3503 ≤ m) {rs : List (R m)}
    (coins : Uniform rs) (cap : C.computedGates.length ≤ 2*m)
    (feed : C.Gate → Port m) (pin : Fin m → C.Gate) (read : Cell m 2 → C.Gate) :
    Task.Joint (pairs (List.finRange m) rs) Prod.fst
      (fun w => trace C feed X w ∘ pin = product w)
      (fun w => trace C feed X w ∘ read) Q 1 256 := by
  have h : Task.Hard (List.finRange m) (Comm (FixedGates.data u) · (budget m 1750))
      (@Q m 2) 1 256 := by
    intro Y fits
    have small := low (k := 2) Y fits
    rw [List.length_finRange] at small ⊢
    rw [Nat.mul_comm _ m] at small
    have := Nat.le_of_mul_le_mul_left small (by omega : 0 < m)
    simp at this
    omega
  exact on_matches (α := 1) (den := 256) (out := fun w => trace C feed X w ∘ read)
    (task := Prod.fst) (E := fun w => trace C feed X w ∘ pin = product w)
    h (fun often => (product_transfer (d := 175) (den := 256) (s := 1750) (feed := feed) coins
      (by decide) (by omega) pin (fun _ h => h) often).select read)

end Verity.Transfer.OneCold
