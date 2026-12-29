import security.Proofs.Examples.Transfer.PlainProducts
import security.Proofs.Transfer.Literals

/-! Bound the success of every circuit as a function of its spare gates.
    Pay for each recovered position only at the best conditional success
    rate. This avoids losing a factor logarithmic in the input length. -/
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program InputComplexity Classical FullHash Parents
variable {m d s : Nat} {rs : List (R m)}
  {C : CircuitDescription BitOp} {feed : C.Gate → Port m}

private def index (p : Port m) : Option (Fin m) :=
  match p with
  | .inl (.inl i) => some i
  | _ => none

/-- Find the *same* exceptional set of positions for every challenge.
    Restricting to its complement and the agreement event, all computed
    gates are constant for each fixed challenge. Direct outputs remain. -/
private theorem common {E : W m → Prop} (coins : Uniform rs)
    (x : Fin m) (high : 31^(d+1)*rs.length < 32^(d+1)*hits rs (fun r => E (x,r)))
    (room : C.computedGates.length ≤ 2*m+s)
    (pin : Fin m → C.Gate) (agree : ∀ w, E w → trace C feed X w ∘ pin = product w) :
    ∃ bad : List (Fin m), bad.length ≤ 2*s+20*d ∧ ∀ r,
      Reproducible (FixedGates.data u) ⟨0,0,0,0⟩ (fun y => E (y,r) ∧ y ∉ bad)
        (fun y => trace C feed X (y,r)) := by
  obtain ⟨l,F,nd,count,sub,tests⟩ := independent_probes (d := d) (E := E) coins x
    (by simpa [hits,List.countP_map,Function.comp_def] using high)
  let pick (j : {i // i ∈ l}) := pin j.val
  have checked : ∀ w, F w → trace C feed X w ∘ pick =
      fun i => product w i.val := fun w h =>
    funext fun i => congrFun (agree w (sub w h).1) i.val
  obtain ⟨a⟩ := allocate (C := C) (feed := feed) (pin := pick) tests.toTests checked
  obtain ⟨ports,len,all⟩ := a.support (s := s+10*d) tests checked l.attach (attach_nd nd)
    (by rw [List.length_attach]; omega)
  let bad := ports.filterMap index
  have bl : bad.length ≤ ports.length := List.length_filterMap_le _ _
  refine ⟨bad,by omega,?_⟩
  intro r
  apply FixedGates.literals
  intro y z hy hz
  apply all
  · rintro ((i|b)|v) mem
    · have h : i ∈ bad := List.mem_filterMap.mpr ⟨.inl (.inl i),mem (fun w t hw ht =>
        by simp [X,FixedGates.inputs,(sub w hw).2,(sub t ht).2]),rfl⟩
      have iy : i ≠ y := fun e => hy.2 (e ▸ h)
      have iz : i ≠ z := fun e => hz.2 (e ▸ h)
      simp [X,FixedGates.inputs,FixedGates.data,u,iy,iz]
    · rfl
    · rfl
  · exact funext fun i => (congrFun (agree _ hy.1) i.val).trans (congrFun (agree _ hz.1) i.val).symm

set_option maxRecDepth 4096 in
private theorem peak (d : Nat) : d * 31^d ≤ 12 * 32^d := by
  induction d with
  | zero => simp
  | succ d ih =>
    by_cases e : d < 31
    · have finite : ∀ i : Fin 32, i.val * 31^i.val ≤ 12*32^i.val := by decide
      exact finite ⟨d+1,by omega⟩
    rw [Nat.pow_succ,Nat.pow_succ,← Nat.mul_assoc,← Nat.mul_assoc]
    have h := Nat.mul_le_mul_right 32 ih
    have b := Nat.mul_le_mul_right (31^d) (show (d+1)*31 ≤ d*32 by omega)
    rw [Nat.mul_right_comm _ 31, Nat.mul_right_comm d 32] at b
    exact Nat.le_trans b h

private theorem combine {E : W m → Prop}
    (maxRow : ∀ x, 32^d*hits rs (fun r => E (x,r)) ≤ 31^d*rs.length)
    (bad : List (Fin m)) (len : bad.length ≤ 2*s+20*d)
    (output : W m → Cell m 2 → Bool)
    (cheap : ∀ r, Reproducible (FixedGates.data u) ⟨0,0,0,0⟩
      (fun y => E (y,r) ∧ y ∉ bad) (fun y => output (y,r))) :
    hits (pairs (List.finRange m) rs) (fun w => E w ∧ Q w.1 (output w)) ≤
      (2*s+243)*rs.length := by
  let inside (w : W m) := E w ∧ w.1 ∈ bad
  let outside (w : W m) := (E w ∧ w.1 ∉ bad) ∧ Q w.1 (output w)
  have n : hits (List.finRange m) (· ∈ bad) ≤ bad.length := by
    rw [hits,List.countP_eq_length_filter]
    have nd : ((List.finRange m).filter (fun i => @decide (i ∈ bad) (Classical.propDecidable _))).Nodup :=
      (List.nodup_finRange _).filter _
    apply nd.length_le_of_subset
    intro i h
    simpa using (List.mem_filter.mp h).2
  have i := bound_rows (List.finRange m) rs inside (· ∈ bad) (32^d) (31^d*rs.length) (by
    intro x _
    by_cases e : x ∈ bad
    · simpa [inside,e] using maxRow x
    · simp [inside,e,hits])
  have small : hits (pairs (List.finRange m) rs) inside ≤ (2*s+240)*rs.length := by
    apply Nat.le_of_mul_le_mul_left (c := 32^d) _ (Nat.pow_pos (by decide : 0 < 32))
    refine Nat.le_trans i ?_
    rw [← Nat.mul_assoc,← Nat.mul_assoc]
    apply Nat.mul_le_mul_right
    apply Nat.le_trans (Nat.mul_le_mul_right _ (Nat.le_trans n len))
    rw [Nat.add_mul,Nat.mul_assoc 20,Nat.mul_add]
    apply Nat.add_le_add
    · rw [Nat.mul_comm]
      exact Nat.mul_le_mul_right _ (Nat.pow_le_pow_left (by decide) _)
    · rw [Nat.mul_comm (32^d)]
      simpa [← Nat.mul_assoc] using Nat.mul_le_mul_left 20 (peak d)
  have ext : hits (pairs (List.finRange m) rs) outside ≤ 3*rs.length := by
    by_cases positive : 0 < m
    · have each (r) : hits (List.finRange m) (fun x => outside (x,r)) ≤ 3 := by
        have h := (cheap r).bound low
        rw [List.length_finRange,Nat.mul_comm _ m] at h
        exact Nat.le_of_mul_le_mul_left h positive
      rw [swap]
      have bound := bound_rows rs (List.finRange m) (fun p => outside p.swap) (fun _ => True)
        1 3 (by intro r _; simpa using each r)
      simpa [hits,Nat.mul_comm] using bound
    · have : m = 0 := by omega
      subst m; simp [pairs,hits]
  have split := hits.split (pairs (List.finRange m) rs)
    (a := fun w => E w ∧ Q w.1 (output w)) (b := inside) (c := outside)
    (fun w h => if e : w.1 ∈ bad then .inl ⟨h.1,e⟩ else .inr ⟨⟨h.1,e⟩,h.2⟩)
  rw [show 2*s+243 = 2*s+240+3 by omega,Nat.add_mul]
  exact Nat.le_trans split (Nat.add_le_add small ext)

/-- An upper bound valid for any number of positions and any slack. -/
theorem scaling (coins : Uniform rs) (cap : C.computedGates.length ≤ 2*m+s)
    (feed : C.Gate → Port m) (pin : Fin m → C.Gate) (read : Cell m 2 → C.Gate) :
    Task.Joint (pairs (List.finRange m) rs) Prod.fst
      (fun w => trace C feed X w ∘ pin = product w)
      (fun w => trace C feed X w ∘ read) Q (2*s+243) m := by
  let E (w : W m) := trace C feed X w ∘ pin = product w
  let output (w : W m) := trace C feed X w ∘ read
  let win (w : W m) := E w ∧ Q w.1 (output w)
  have bound (n d : Nat) (size : d+n = m)
      (maxRow : ∀ x, 32^d*hits rs (fun r => E (x,r)) ≤ 31^d*rs.length) :
      hits (pairs (List.finRange m) rs) win ≤ (2*s+243)*rs.length := by
    induction n generalizing d with
    | zero =>
      have eq : d = m := by omega
      subst d
      have b := bound_rows (List.finRange m) rs win (fun _ => True)
        (32^m) (31^m*rs.length) (by
          intro x _
          rw [ite_true]
          exact Nat.le_trans (Nat.mul_le_mul_left _ (hits.mono rs (fun _ h => h.1))) (maxRow x))
      apply Nat.le_of_mul_le_mul_left (c := 32^m) _ (Nat.pow_pos (by decide : 0 < 32))
      apply Nat.le_trans b
      simp only [hits,decide_true,List.countP_true,List.length_finRange]
      rw [← Nat.mul_assoc,← Nat.mul_assoc,Nat.mul_comm (32^m)]
      exact Nat.mul_le_mul_right _ (Nat.le_trans (peak m) (Nat.mul_le_mul_right _ (by omega)))
    | succ n ih =>
      by_cases step : ∀ x, 32^(d+1)*hits rs (fun r => E (x,r)) ≤ 31^(d+1)*rs.length
      · exact ih (d+1) (by omega) step
      obtain ⟨x,h⟩ := Classical.not_forall.mp step
      obtain ⟨bad,len,cheap⟩ := common (d := d) (feed := feed) (E := E) coins x
        (Nat.lt_of_not_ge h) cap pin (fun _ h => h)
      exact combine maxRow bad len output (fun r => (cheap r).select read)
  have h := bound m 0 (by simp) (fun x => by
    simp only [Nat.pow_zero,Nat.one_mul]
    exact List.countP_le_length)
  change m*hits (pairs (List.finRange m) rs) win ≤ _
  rw [pairs_length,List.length_finRange,Nat.mul_left_comm (2*s+243)]
  exact Nat.mul_le_mul_left _ h

/-- Spend one extra NAND to mark each of the first s possible
    positions. The remaining rows are zero. -/
def marks (s : Nat) (w : W m) (p : Cell m 2) := decide (p.1.val < s ∧ p.1 = w.1)

theorem attainable (le : s ≤ m) :
    (@X m) ⟶[BitOp.eval,fun _ => True,2*m+s] Complexity.joint product (marks s) := by
  let a (i : Fin m) : Port m := .inr (i,false)
  let b (i : Fin m) : Port m := .inr (i,true)
  let c (i : Fin s) : Fin m ⊕ (Fin m ⊕ Port m) := .inr (.inr (.inl (.inl (i.castLE le))))
  let pick (p : Cell m 2) : Fin s ⊕ (Fin m ⊕ (Fin m ⊕ Port m)) :=
    if h : p.1.val < s then .inl ⟨p.1.val,h⟩ else .inr (.inr (.inr (.inl (.inr false))))
  have first := Complexity.compose_direct BitOp.eval _ (parallel X a b)
    (parallel _ Sum.inl Sum.inl)
  have all := Complexity.compose_direct BitOp.eval _ first (parallel _ c c)
  have len (n : Nat) : width (Fin n) = n := List.length_finRange
  rw [len,len,← Nat.two_mul] at all
  obtain ⟨C,size,f,r,ok⟩ := select all (Sum.elim (Sum.inr ∘ Sum.inl) pick)
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext p
  rcases p with i|p
  · simp [appendNand,X,FixedGates.inputs,nand,product,Complexity.joint,a,b]
  · by_cases h : p.1.val < s
    · simp [pick,h,Complexity.joint,appendNand,X,FixedGates.inputs,FixedGates.data,c,nand,u,marks]
    · simp [pick,h,Complexity.joint,appendNand,X,FixedGates.inputs,FixedGates.data,marks]

theorem attained (le : s ≤ m) (rs : List (R m)) :
    hits (pairs (List.finRange m) rs) (fun w => Q w.1 (marks s w)) = s * rs.length := by
  have eq (w : W m) : Q w.1 (marks s w) ↔ w.1.val < s := by
    constructor
    · intro h
      simpa [marks] using (h w.1).mpr rfl 0
    intro hit i
    constructor
    · exact fun h => (of_decide_eq_true (h 0)).2
    · intro yes j
      simp [marks,yes,hit]
  simp only [eq]
  rw [swap,count_rows]
  have num : hits (List.finRange m) (fun i => i.val < s) = s := by
    let small := (List.finRange m).filter (fun i => @decide (i.val < s) (Classical.propDecidable _))
    have nd : small.Nodup := (List.nodup_finRange _).filter _
    have uniq : ((List.finRange s).map (Fin.castLE le)).Nodup :=
      List.pairwise_map.mpr ((List.nodup_finRange s).imp (fun ne e =>
        ne (Fin.ext (congrArg (@Fin.val m) e))))
    have same (i) : i ∈ small ↔ i ∈ (List.finRange s).map (Fin.castLE le) := by
      simp [small]
      constructor
      · exact fun h => ⟨⟨i.val,h⟩,rfl⟩
      · rintro ⟨j,rfl⟩; exact j.isLt
    rw [hits,List.countP_eq_length_filter]
    change small.length = _
    have len := Nat.le_antisymm (nd.length_le_of_subset (fun i => (same i).mp))
      (uniq.length_le_of_subset (fun i => (same i).mpr))
    simpa using len
  simp only [Prod.swap,num,List.map_const',List.sum_replicate_nat,Nat.mul_comm]

end Verity.Transfer.OneCold
