module

public import security.Proofs.Examples.Transfer.Implication

/-! Exact loss in the trace split for implications. The lower bound
    holds already on the event where the actual prover is correct. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.OneCold
open Verity Program Classical FullHash
variable {m g Δ : Nat}

private theorem other (n : 2 ≤ m) (i : Fin m) : ∃ j : Fin m, j ≠ i := by
  by_cases z : i.val = 0
  · exact ⟨⟨1,by omega⟩,fun e => by have := congrArg Fin.val e; simp [z] at this⟩
  exact ⟨⟨0,by omega⟩,fun e => z (congrArg Fin.val e.symm)⟩

/-- Even restricting to successful draws, each reported implication
    needs two distinct gates. -/
theorem exact_cost (n : 2 ≤ m)
    (sol : (@X m) ⟶[BitOp.eval,agrees,g] target) : 2*m ≤ g := by
  let off (x) : W m := (x,Prod.snd)
  let on (x) : W m := (x,fun _ => false)
  have yes (x) : agrees (off x) := (pass_iff _).mpr (by simp [off])
  have yes' (x) : agrees (on x) := (pass_iff _).mpr (by simp [on])
  let pulse (i : Fin m) (w : W m) := w.2 (i,true) = true
  have tests : Parents.Tests X target agrees pulse := by
    refine ⟨?_,fun i j => ⟨off i,yes i,rfl,rfl⟩,?_,?_⟩
    · rintro i ((p|b)|v)
      · exact ⟨on p,yes' p,by simp [X,FixedGates.inputs,FixedGates.data,u,on,T,target]⟩
      · cases b
        · exact ⟨on i,yes' i,by exact Ne.symm Bool.false_ne_true⟩
        · exact ⟨off i,yes i,by exact Bool.false_ne_true⟩
      · exact ⟨on i,yes' i,by exact Ne.symm Bool.false_ne_true⟩
    · intro i j k
      obtain ⟨x,diff⟩ := other n i
      let w : W m := (x,fun p => p.2 || decide (p.1 = i))
      have match' : agrees w := (pass_iff _).mpr (by simp [w,diff])
      have sep (y) : y = i ∨ target w y = false := by
        by_cases e : y = i
        · exact .inl e
        · exact .inr (by simp [target,T,w,e])
      exact ⟨w,match',rfl,by simp [target,T,w],sep j,sep k⟩
    · rintro i (p|⟨j,b⟩) ⟨w,_,hi,hp⟩
      · exact ⟨off w.1,yes _,hp,rfl⟩
      change w.2 (j,b) = false at hp
      change w.2 (i,true) = true at hi
      let z : W m := (i,fun p => decide (p = (i,true)))
      have pass : agrees z := (pass_iff _).mpr (by simp [z])
      have ne : (j,b) ≠ (i,true) := fun eq => by rw [eq,hi] at hp; contradiction
      exact ⟨z,pass,by change decide ((j,b) = (i,true)) = false; simp [ne],
        by simp [z,target,T]⟩
  obtain ⟨C,size,f,p,ok⟩ := sol
  obtain ⟨a⟩ := Parents.allocate (C := C) (feed := f) (pin := p) tests ok
  have lower := (a.count _ (List.nodup_finRange m)).1
  rw [List.length_finRange] at lower
  omega

/-- Set every r to one and every s to zero. The checked result is now
    constant, while the first gates return the complements of all task bits. -/
theorem private_cost (n : 3 ≤ m)
    (sol : Complexity.joint (@X m) target ⟶[BitOp.eval,agrees,g] answer) : m ≤ g := by
  obtain ⟨C,size,f,p,ok⟩ := sol
  let special (x) : W m := (x,fun v => !v.2)
  have pass (x) : agrees (special x) := (pass_iff _).mpr (by simp [special])
  let cols := (List.finRange m).map (fun i => (i,(1 : Fin 2)))
  have nd : cols.Nodup :=
    List.pairwise_map.mpr ((List.nodup_finRange m).imp fun ne e => ne (congrArg Prod.fst e))
  have value (x i) : answer (special x) (i,1) = decide (i = x) := by
    simp [special,answer,first,u,nand]
  have bound := count_sources (C := C) (feed := f) (pin := p)
    (X := Complexity.joint X target) (T := answer) (E := agrees) (F := agrees)
    ok (fun _ a => a) cols nd (by
      intro i hi j hj eq
      obtain ⟨a,_,rfl⟩ := List.mem_map.mp hi
      obtain ⟨b,_,rfl⟩ := List.mem_map.mp hj
      have := eq _ (pass a)
      simp [value] at this
      rw [this]) (by
      intro i hi port eq
      obtain ⟨a,_,rfl⟩ := List.mem_map.mp hi
      obtain ⟨b,ne⟩ := other (by omega) a
      have one := eq _ (pass a)
      have zero := eq _ (pass b)
      have diff := Ne.symm ne
      rw [value] at one zero
      rcases port with ((j|c)|v)|p
      · have third : ∃ z : Fin m, a ≠ z ∧ j ≠ z := by
          apply byContradiction
          intro no
          have sub : List.finRange m ⊆ [a,j] := by
            intro z _
            simp
            exact byContradiction fun h => no ⟨z,by grind⟩
          have := (List.nodup_finRange m).length_le_of_subset sub
          simp at this
          omega
        obtain ⟨z,az,jz⟩ := third
        have := eq _ (pass z)
        rw [value] at this
        simp [Complexity.joint,X,FixedGates.inputs,FixedGates.data,special,u,az,jz] at this
      all_goals simp [Complexity.joint,X,target,T,FixedGates.inputs,FixedGates.data,special,diff] at one zero
      all_goals grind)
  have length : (used C p).length ≤ C.computedGates.length := List.length_filter_le _ _
  simp [cols] at bound
  omega

/-- The checked work costs 2m and the hidden work still costs m when
    the answers are supplied. Both together take only 2m gates. -/
theorem loss (n : 3 ≤ m) (lim : LimitedReuse (@X m) target Δ) : m ≤ Δ := by
  obtain ⟨C,size,feed,read,ok⟩ := @actual m
  have match' : Matches agrees (trace C feed X) target (fun _ => True) (fun _ => True) := by
    intro i _
    refine ⟨read (.inl i),trivial,fun w hw => ?_⟩
    exact (congrFun (ok w trivial) (.inl i)).trans (congrFun hw i)
  obtain ⟨a,b,price,sol,D,sz,f,p,eq⟩ := limited_iff_trace.mp lim C feed agrees match'
  have first := exact_cost (by omega) sol
  have second : m ≤ b := by
    apply private_cost n
    refine ⟨D,sz,f,p ∘ read ∘ Sum.inr,?_⟩
    intro w hw
    funext i
    exact (congrFun (eq w hw) (read (.inr i))).trans (congrFun (ok w trivial) (.inr i))
  omega

/-- One ordinary inverter followed by one NAND for each implication. -/
theorem honest : (@X m) ⟶[BitOp.eval,fun _ => True,2*m] target := by
  let a (i : Fin m) : Port m := .inr (i,false)
  let b (i : Fin m) : Port m := .inr (i,true)
  have both := Complexity.compose_direct BitOp.eval _ (parallel X a a)
    (parallel _ Sum.inl (Sum.inr ∘ b))
  have len : width (Fin m) = m := List.length_finRange
  rw [len] at both
  rw [Nat.two_mul]
  obtain ⟨C,size,f,r,ok⟩ := select both Sum.inl
  refine ⟨C,size,f,r,?_⟩
  intro w _
  rw [ok w trivial]
  funext i
  simp [appendNand,X,FixedGates.inputs,nand,a,b,target,T,Bool.not_and]

/-- Splice all outputs from the reference implementation. Only its
    inverters can remain. Thus the loss above is exact. -/
theorem tight (m : Nat) : LimitedReuse (@X m) target m := by
  obtain ⟨C,size,f,p,ok⟩ := @honest m
  have usedAll : m ≤ (used C p).length := by
    have bound := count_sources (X := X) (T := target) (C := C) (feed := f) (pin := p)
      (E := fun _ => True) (F := fun _ => True) ok (fun _ h => h) _ (List.nodup_finRange m)
    rw [List.length_finRange] at bound
    apply bound
    · intro i _ j _ eq
      have := eq (i,fun v => v.2 || decide (v.1 = i)) trivial
      simpa [target,T,eq_comm] using this
    · intro i _ port eq
      rcases port with (p|b)|v
      · have := eq (p,fun _ => false) trivial
        simp [X,target,T,FixedGates.inputs,FixedGates.data,u] at this
      · have low := eq (i,Prod.snd) trivial
        have high := eq (i,fun _ => false) trivial
        simp [X,target,T,FixedGates.inputs,FixedGates.data] at low high
        grind
      · have := eq (i,fun _ => false) trivial
        simp [X,target,T,FixedGates.inputs] at this
  haveI : Nonempty (Port m) := ⟨.inl (.inr false)⟩
  apply limited_of_trace C f p (fun w => ok w trivial)
  obtain ⟨D,b,g,r,good⟩ := splice C f p X target (fun _ => True) ok id
  exact ⟨D,by omega,g,r,good⟩

end Verity.Transfer.OneCold
