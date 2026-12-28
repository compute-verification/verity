import security.Proofs.LocalComplexity

set_option autoImplicit false
namespace Verity.Example.LocalComplexity
open Program Verity.LocalComplexity

private def selectTwice : Boolean :=
  .receive .external (.compute .nand (fun _ => 2)
    (.compute .select (fun i => if i == 0 then 2 else if i == 1 then 3 else 1)
      (.send 4 (.send 4 .halt))))

/-- The NAND and selection each cost one gate. Two reads share the
    selected bit, while both outputs are charged. -/
theorem shared :
    ((selectTwice.run [true]).map fun t => (t.2.trace,t.2.sent,t.2.operations)) =
      some ([false,true,true,false,false,false,false],[false,false],4) ∧
    ((selectTwice.run [false]).map fun t => t.2.sent) = some [true,true] := by decide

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

private def write {n : Nat} (rest : Program BitOp (n+2)) : List Bool → Program BitOp (n+2)
  | [] => rest
  | v :: vs => .send (if v then 1 else 0) (write rest vs)

/-- Input 0 emits position zero with value false. Input 1d emits
    position one with value d. The address and length count as output. -/
private def F : Boolean :=
  .receive .external (.branch 2 (.receive .external (write (.send 3 .halt) b)) (write .halt a))

private theorem first : valid τ left ∧ K_le F 8 (encode left) 1 := by
  refine ⟨by simp [valid,τ,left,List.extract],?_⟩
  rw [format.1]
  exact ⟨[false],by decide, (F.run [false]).get (by decide),rfl,by decide,rfl⟩

private theorem second : valid τ right ∧ K_le F 8 (encode right) 2 := by
  refine ⟨by simp [valid,τ,right,List.extract],?_⟩
  rw [right,format.2]
  exact ⟨[true,true],by decide,(F.run [true,true]).get (by decide),rfl,by decide,rfl⟩

theorem two_calls : N_le F 8 2 τ 2 := by
  apply combine (S := [0]) (T := [1]) (m := 1) (n := 1)
  · exact ⟨[(left,1)],⟨by decide,by simpa using first⟩,by simp,by decide⟩
  · exact ⟨[(right,2)],⟨by decide,by simpa using second⟩,by simp,by decide⟩
  · decide

private theorem choices {p : List Span} {c k : Nat} (h : K_le F c (encode p) k) :
    (positions p = [0] ∧ 1 ≤ k ∧ 6 ≤ c) ∨ (positions p = [1] ∧ 2 ≤ k ∧ 8 ≤ c) := by
  obtain ⟨x,bits,t,ok,cost,out⟩ := h
  match x with
  | [] | [true] | false :: _ :: _ | true :: _ :: _ :: _ =>
    change none = some t at ok
    contradiction
  | [false] =>
    rw [show F.run [false] = some ((F.run [false]).get (by decide)) from rfl] at ok
    cases Option.some.inj ok
    rw [encode_injective (out.symm.trans format.1.symm)]
    exact .inl ⟨rfl,bits,cost⟩
  | [true,d] =>
    rw [show F.run [true,d] = some ((F.run [true,d]).get (by rfl)) from rfl] at ok
    cases Option.some.inj ok
    rw [encode_injective (out.symm.trans (format.2 d).symm)]
    exact .inr ⟨rfl,bits,cost⟩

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

theorem exact_costs : B F 8 τ = some 3 ∧ N F 8 2 τ = some 2 ∧
    N F 8 1 τ = none ∧ N F 7 2 τ = none := by
  have total : B_le F 8 τ 3 := by
    refine ⟨[(left,1),(right,2)],⟨by decide,?_⟩,by decide⟩
    simpa using And.intro first second
  refine ⟨Complexity.minimum_some.mpr ⟨total,?_⟩, Complexity.minimum_some.mpr ⟨two_calls,?_⟩,
    Complexity.minimum_none.mpr ?_, Complexity.minimum_none.mpr ?_⟩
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
