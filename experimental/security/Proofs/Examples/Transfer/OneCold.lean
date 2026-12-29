module

public import security.Proofs.Transfer.FixedGates
public import security.Proofs.Transfer.External
public import security.Proofs.Transfer.Bound
public import security.Proofs.Examples.Transfer.Honest
public import security.Proofs.Transfer.DenseProducts

/-! A test of the distribution assumption in FixedGates. The private
    input has exactly one zero. Locate it by returning a matrix with
    exactly one all-ones row. Direct outputs may expose raw input bits. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash
variable {m k : Nat} {cost : Cost}

abbrev Cell (m k : Nat) := Fin m × Fin k

def u (x i : Fin m) := decide (i ≠ x)

def Q (x : Fin m) (y : Cell m k → Bool) :=
  ∀ i, (∀ j, y (i,j) = true) ↔ i = x

private def coords (l : List (Fin m ⊕ Bool)) :=
  l.filterMap (Sum.elim some fun _ => none)

private theorem outside {x y : Fin m} {l : List (Fin m ⊕ Bool)}
    (hx : x ∉ coords l) (hy : y ∉ coords l) :
    ∀ i ∈ l, FixedGates.data u x i = FixedGates.data u y i := by
  rintro (i|b) hi
  · have mem : i ∈ coords l := List.mem_filterMap.mpr ⟨.inl i,hi,rfl⟩
    have n : i ≠ x := fun e => hx (e ▸ mem)
    have t : i ≠ y := fun e => hy (e ▸ mem)
    simp [FixedGates.data,u,n,t]
  · rfl

/-- K inputs used by gates can distinguish at most K positions.
    At most k further positions can be distinguished by raw outputs
    in the first successful row outside those K. -/
theorem low : Task.Hard (List.finRange m) (Within (FixedGates.data u) · cost)
    (@Q m k) (cost.kTot + k + 1) m := by
  rintro Y ⟨_,_,_,le,h⟩
  obtain ⟨base,length,direct⟩ := h.external
  let ok := (List.finRange m).filter fun x => decide (Q x (Y x))
  have nd : ok.Nodup := (List.nodup_finRange m).filter _
  have pass : ∀ x ∈ ok, Q x (Y x) :=
    fun _ mem => of_decide_eq_true (List.mem_filter.mp mem).2
  rw [List.length_finRange,Nat.mul_comm m]
  apply Nat.mul_le_mul_right
  rw [hits,List.countP_eq_length_filter]
  change ok.length ≤ _
  have bl : (coords base).length ≤ base.length := List.length_filterMap_le _ _
  by_cases sub : ok ⊆ coords base
  · have := nd.length_le_of_subset sub
    omega
  have witness : ∃ x ∈ ok, x ∉ coords base := Classical.byContradiction (fun h =>
    sub (fun z hz => Classical.byContradiction (fun nz => h ⟨z,hz,nz⟩)))
  obtain ⟨x,hx,nx⟩ := witness
  let row := (List.finRange k).map (Prod.mk x)
  obtain ⟨extra,el,wires,same⟩ := direct row
  have top : ∀ j, Y x (x,j) = true := (pass x hx x).mpr rfl
  have missing : x ∉ coords extra := by
    intro mem
    obtain ⟨i,hi,eq⟩ := List.mem_filterMap.mp mem
    obtain ⟨j,hj,read⟩ := wires i hi
    obtain ⟨a,_,rfl⟩ := List.mem_map.mp hj
    have := read x
    cases i <;> simp [top,FixedGates.data,u] at *
    grind
  have all : ok ⊆ coords base ++ coords extra ++ [x] := by
    intro y hy
    simp only [List.mem_append,List.mem_singleton]
    by_cases p : y ∈ coords base
    · exact .inl (.inl p)
    by_cases q : y ∈ coords extra
    · exact .inl (.inr q)
    right
    apply Eq.symm
    apply (pass y hy x).mp
    intro j
    exact (same y x (outside p nx) (outside q missing) _
      (List.mem_map.mpr ⟨j,List.mem_finRange _,rfl⟩)).trans (top j)
  have upper := nd.length_le_of_subset all
  have small : (coords extra).length ≤ extra.length := List.length_filterMap_le _ _
  simp [row] at upper el
  omega

abbrev R (m : Nat) := (Fin m × Bool) → Bool

def T (r : R m) (i : Fin m) := r (i,false) || !r (i,true)
def X := FixedGates.inputs (@u m) (id : R m → _)

/-- Turn one input into an inverter. The forced operation is implication
    on two independent challenge bits. Its result does not depend on x. -/
theorem hard {d num den : Nat} {rs : List (R m)} (coins : Uniform rs)
    (tail : den * 63^(d+1) ≤ num * 64^(d+1)) (x : Fin m) :
    ComputationalHardness rs (fun r => X (x,r)) T (2*(m-6*d)) num den := by
  rintro E g ⟨C,size,feed,pin,correct⟩ small
  apply Nat.le_of_not_lt
  intro large
  obtain ⟨s,F,len,sub,fixed,rich⟩ :=
    rich_at (k := 6) (d := d) coins.patterns tail large
  obtain ⟨l,nd,_,count,free⟩ := Parents.remove_incident _ (List.nodup_finRange m)
    s (fun v => [v.1]) (Δ := 1) (by simp)
  let J := {i // i ∈ l}
  have live (i : J) (b : Bool) : (i.val,b) ∉ s :=
    fun h => free i.val i.property _ h (by simp)
  have set (i j k : J) (f : Fin m × Bool → Bool) :
      ∃ r, F r ∧ (∀ b, r (i.val,b) = f (i.val,b)) ∧
        (∀ b, r (j.val,b) = f (j.val,b)) ∧ ∀ b, r (k.val,b) = f (k.val,b) := by
    obtain ⟨r,hr,yes⟩ := rich.realize (u := id)
      [(i.val,false),(i.val,true),(j.val,false),(j.val,true),(k.val,false),(k.val,true)]
      (by simp [live]) (by simp) f
    exact ⟨r,hr,fun b => yes _ (by cases b <;> simp),fun b => yes _ (by cases b <;> simp),
      fun b => yes _ (by cases b <;> simp)⟩
  have same (i : J) (v : Fin m × Bool) (diff : v.1 ≠ i.val) (r : R m) (hr : F r) :
      ∃ z, F z ∧ z v = r v ∧ T z i.val = false := by
    obtain ⟨z,hz,eq,on⟩ := rich.preserve (u := id) fixed [(i.val,false),(i.val,true)]
      (by simp [live]) (by simp) v (by
        simp
        exact ⟨fun e => diff (congrArg Prod.fst e),fun e => diff (congrArg Prod.fst e)⟩)
      r hr Prod.snd
    exact ⟨z,hz,eq,by simp [T,show z (i.val,false) = false from on _ (by simp),
      show z (i.val,true) = true from on _ (by simp)]⟩
  have off (i j : J) : ∃ r, F r ∧ T r i.val = false ∧ T r j.val = false := by
    obtain ⟨r,hr,a,b,_⟩ := set i j j Prod.snd
    exact ⟨r,hr,by simp [T,a],by simp [T,b]⟩
  let pulse (i : J) (r : R m) := r (i.val,true) = true
  have tests : Parents.Tests (fun r => X (x,r)) (fun r (i : J) => T r i.val) F pulse := by
    refine ⟨?_,off,?_,?_⟩
    · intro i a
      obtain ⟨r,hr,h,_,_⟩ := set i i i (fun _ => false)
      have on : T r i.val = true := by simp [T,h]
      by_cases diff : T r i.val = X (x,r) a
      · rw [on] at diff
        cases a with
        | inl p =>
          obtain ⟨z,hz,zero,_⟩ := off i i
          exact ⟨z,hz,by rw [zero]; exact Bool.false_ne_true ∘ (Eq.trans · diff.symm)⟩
        | inr v =>
          change true = r v at diff
          by_cases col : v.1 = i.val
          · obtain ⟨p,b⟩ := v
            change p = i.val at col
            subst p
            simp [h] at diff
          obtain ⟨z,hz,e,zero⟩ := same i v col r hr
          exact ⟨z,hz,by change T z i.val ≠ z v; rw [zero,e,←diff]; decide⟩
      exact ⟨r,hr,diff⟩
    · intro i j k
      let f (p : Fin m × Bool) := p.2 || decide (p.1 = i.val)
      obtain ⟨r,hr,a,b,c⟩ := set i j k f
      refine ⟨r,hr,by simp [pulse,a,f],by simp [T,a,f],?_,?_⟩
      · by_cases h : j.val = i.val
        · exact .inl (Subtype.ext h)
        · exact .inr (by simp [T,b,f,h])
      · by_cases h : k.val = i.val
        · exact .inl (Subtype.ext h)
        · exact .inr (by simp [T,c,f,h])
    · rintro i a ⟨r,hr,hi,z⟩
      cases a with
      | inl p =>
        obtain ⟨s,hs,zero,_⟩ := off i i
        exact ⟨s,hs,z,zero⟩
      | inr v =>
        change r v = false at z
        by_cases col : v.1 = i.val
        · obtain ⟨p,b⟩ := v
          change p = i.val at col
          subst p
          cases b
          · exact ⟨r,hr,z,by simp [T,z,show r (i.val,true) = true from hi]⟩
          · exact False.elim (by simp [pulse,z] at hi)
        obtain ⟨s,hs,eq,zero⟩ := same i v col r hr
        exact ⟨s,hs,eq.trans z,zero⟩
  let pick (i : J) := pin i.val
  obtain ⟨a⟩ := Parents.allocate (C := C) (feed := feed) (pin := pick) tests
    (fun r h => funext fun i => congrFun (correct r (sub r h)) i.val)
  have lower := (a.count l.attach (Parents.attach_nd nd)).1
  rw [List.length_attach] at lower
  rw [List.length_finRange] at count
  omega

end Verity.Transfer.OneCold
