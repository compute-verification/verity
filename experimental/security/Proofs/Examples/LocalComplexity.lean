module

public import security.Proofs.LocalComplexity

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

set_option autoImplicit false
namespace Verity.Example.LocalComplexity
open Program Verity.LocalComplexity

private def sharedResult : Description :=
  ⟨[(2,.result [0]), (2,.result [1])],
    .input (.nand 2 2 (.cond 2 1 0 [3,1] (.output 4 (.output 4 (.result [])))))⟩

/-- One NAND, one conditional and two outputs. Neither control flow
    nor repeated output adds a gate to the realized circuit. -/
theorem shared :
    ((sharedResult.run [true]).map fun t => (t.2.trace,t.2.sent,t.2.workWithOutputs)) =
      some ([false,true,true,false],[false,false],4) ∧
    ((sharedResult.run [false]).map fun t => t.2.sent) = some [true,true] := by decide

private def left : List Span := [⟨0,[false]⟩]
private def right : List Span := [⟨1,[true]⟩]
private def τ := [false,true]

private def a := [false,true,false,false,false]
private def b := [true,false,false,true,false,false]

theorem format : encode left = a ∧ ∀ d, encode [⟨1,[d]⟩] = b ++ [d] := by
  simp [encode,number,left,a,b]

theorem malformed : ¬valid τ (left ++ right) ∧ ¬valid τ (left ++ left) ∧
    ¬valid τ [⟨1,[false]⟩] ∧ ¬valid τ [⟨2,[true]⟩] ∧ ¬valid τ [⟨0,[]⟩] := by
  simp [valid,left,right,τ,List.extract]

private def write (rest : Body) : List Bool → Body
  | [] => rest
  | v :: vs => .output (if v then 1 else 0) (write rest vs)

/-- Input 0 emits position zero with value false. Input 1d emits
    position one with value d. The address and length count as output. -/
private def F : Description :=
  ⟨[(2,.input (write (.output 2 (.result [])) b)), (2,write (.result []) a)],
    .input (.cond 2 1 0 [0,1] (.result []))⟩

private theorem first : valid τ left ∧ K_le F 8 (encode left) 1 := by
  refine ⟨by simp [valid,τ,left,List.extract],?_⟩
  rw [format.1]
  exact ⟨[false],by decide, (F.run [false]).get (by decide),rfl,by decide,rfl⟩

private theorem second : valid τ right ∧ K_le F 8 (encode right) 2 := by
  refine ⟨by simp [valid,τ,right,List.extract],?_⟩
  rw [right,format.2]
  exact ⟨[true,true],by decide,(F.run [true,true]).get (by decide),rfl,by decide,rfl⟩

theorem two_blocks : N_le F 8 2 τ 2 := by
  apply combine (S := [0]) (T := [1]) (m := 1) (n := 1)
  · exact ⟨[(left,1)],⟨by decide,by simpa using first⟩,by simp,by decide⟩
  · exact ⟨[(right,2)],⟨by decide,by simpa using second⟩,by simp,by decide⟩
  · decide

private def report (x : List Bool) :=
  (F.run x).map fun t => (t.2.workWithOutputs, t.2.sent)

private theorem report_spec (x : List Bool) : report x =
    match x with
    | [false] => some (6,a)
    | [true,d] => some (8,b ++ [d])
    | _ => none := by
  match x with
  | [] | [true] | false :: _ :: _ | true :: _ :: _ :: _ | [false] | [true,_] => rfl

private theorem choices {p : List Span} {c k : Nat} (h : K_le F c (encode p) k) :
    (positions p = [0] ∧ 1 ≤ k ∧ 6 ≤ c) ∨ (positions p = [1] ∧ 2 ≤ k ∧ 8 ≤ c) := by
  obtain ⟨x,bits,t,ok,cost,out⟩ := h
  have eq := report_spec x
  rw [report,ok,Option.map_some,out] at eq
  clear ok out
  match x with
  | [] | [true] | false :: _ :: _ | true :: _ :: _ :: _ => contradiction
  | [false] =>
    obtain ⟨work,word⟩ := Prod.mk.inj (Option.some.inj eq)
    rw [encode_injective (word.trans format.1.symm)]
    exact .inl ⟨rfl,bits,work ▸ cost⟩
  | [true,d] =>
    obtain ⟨work,word⟩ := Prod.mk.inj (Option.some.inj eq)
    rw [encode_injective (word.trans (format.2 d).symm)]
    exact .inr ⟨rfl,bits,work ▸ cost⟩

private theorem necessary {ps : Cover} {c : Nat} (h : Covers F c τ (List.range τ.length) ps) :
    3 ≤ (ps.map Prod.snd).sum ∧ 2 ≤ ps.length ∧ 8 ≤ c ∧ ∃ q ∈ ps, 2 ≤ q.2 := by
  obtain ⟨p,hp,i⟩ := List.mem_flatMap.mp (h.1 (show 0 ∈ List.range τ.length by decide))
  obtain ⟨q,hq,j⟩ := List.mem_flatMap.mp (h.1 (show 1 ∈ List.range τ.length by decide))
  rcases choices (h.2 p hp).2 with ⟨l,bp,_⟩ | ⟨l,_⟩
  · rcases choices (h.2 q hq).2 with ⟨r,_⟩ | ⟨r,bq,work⟩
    · simp [r] at j
    refine ⟨?_,?_,work,q,hq,bq⟩
    all_goals
      have ne : q ≠ p := by intro e; rw [e,l] at r; contradiction
      obtain ⟨s,t,rfl⟩ := List.append_of_mem hp
      simp [ne] at hq
      rcases hq with hq | hq <;> obtain ⟨u,v,rfl⟩ := List.append_of_mem hq <;>
        simp [List.sum_append] <;> omega
  · simp [l] at i

theorem exact_costs : sumK F 8 τ = some 3 ∧ N F 8 2 τ = some 2 ∧
    N F 8 1 τ = none ∧ N F 7 2 τ = none := by
  have total : sumK_le F 8 τ 3 := by
    refine ⟨[(left,1),(right,2)],⟨by decide,?_⟩,by decide⟩
    simpa using And.intro first second
  refine ⟨minimum_some.mpr ⟨total,?_⟩, minimum_some.mpr ⟨two_blocks,?_⟩,
    minimum_none.mpr ?_, minimum_none.mpr ?_⟩
  · rintro _ ⟨_,h,b⟩
    exact Nat.le_trans (necessary h).1 b
  · rintro _ ⟨_,h,_,n⟩
    exact Nat.le_trans (necessary h).2.1 n
  · rintro _ ⟨_,h,cap,_⟩
    obtain ⟨q,hq,b⟩ := (necessary h).2.2.2
    exact (by decide : ¬2 ≤ 1) (Nat.le_trans b (cap q hq))
  · rintro _ ⟨_,h,_,_⟩
    exact (by decide : ¬8 ≤ 7) (necessary h).2.2.1

end Verity.Example.LocalComplexity
