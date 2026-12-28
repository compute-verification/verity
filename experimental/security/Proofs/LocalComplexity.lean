import security.Definitions.LocalComplexity
import security.Proofs.Unroll

set_option autoImplicit false
namespace Verity.Program
/-- The same execution gives the actual circuit, trace, replies and work. -/
theorem Description.circuit {p : Description}
    {x : List Bool} {h : Snapshot BitOp}
    (ok : p.run x = some h) :
    h.2.trace = List.ofFn (h.2.assigned.trace BitOp.eval) ∧
    h.2.sent = List.ofFn (h.2.assigned.trace BitOp.eval ∘ h.2.circuit.output) ∧
    h.2.work = h.2.assigned.work := by
  unfold Description.run at ok
  split at ok
  · contradiction
  have valid := closed_valid ok
  exact ⟨congrArg List.ofFn (h.2.evaluates _ valid).symm,
    (h.2.execution _ valid).symm, h.2.work_eq⟩

end Verity.Program

namespace Verity.LocalComplexity
open Program

private theorem least {P : Nat → Prop} {b : Nat} (h : P b) :
    ∃ k, P k ∧ ∀ j, P j → k ≤ j := by
  classical
  induction b using Nat.strongRecOn with
  | ind b ih =>
    by_cases l : ∃ j, j < b ∧ P j
    · obtain ⟨j,lt,pj⟩ := l
      exact ih j lt pj
    · exact ⟨b,h,fun j pj => Nat.le_of_not_lt fun lt => l ⟨j,lt,pj⟩⟩

theorem minimum_none {p : Nat → Prop} : minimum p = none ↔ ∀ b, ¬ p b := by
  simp [minimum]

theorem minimum_some {p : Nat → Prop} {b : Nat} :
    minimum p = some b ↔ p b ∧ ∀ j, p j → b ≤ j := by
  constructor
  · intro h
    unfold minimum at h
    split at h
    · rename_i possible
      obtain ⟨_,feasible⟩ := possible
      cases Option.some.inj h
      exact Classical.epsilon_spec (least feasible)
    · contradiction
  · rintro ⟨ok,low⟩
    have best := Classical.epsilon_spec (least ok)
    exact (ite_eq_left (show ∃ j, p j from ⟨b,ok⟩)).trans
      (congrArg some (Nat.le_antisymm (best.2 b ok) (low _ best.1)))

theorem minimum_le {p : Nat → Prop} {b : Nat} (h : p b) :
    ∃ j, minimum p = some j ∧ j ≤ b := by
  cases eq : minimum p with
  | none => exact (minimum_none.mp eq _ h).elim
  | some j => exact ⟨j,rfl,(minimum_some.mp eq).2 _ h⟩

private theorem number_unique {a b : Nat} {x y : List Bool}
    (h : number a ++ x = number b ++ y) : a = b ∧ x = y := by
  induction a using Nat.strongRecOn generalizing b with
  | ind a ih =>
    cases a <;> cases b <;> simp only [number,List.cons_append,List.nil_append,
      List.cons.injEq, Bool.false_eq_true, Bool.true_eq_false, false_and,true_and] at h
    · exact ⟨rfl,h⟩
    · rename_i i j
      obtain ⟨eq,tail⟩ := ih (i / 2) (by omega) h.2
      have same : i % 2 = 1 ↔ j % 2 = 1 := by simpa using congrArg (· = true) h.1
      exact ⟨by omega, tail⟩

/-- Equality of the output bits fixes all positions, lengths and values. -/
theorem encode_injective {p q : List Span} (h : encode p = encode q) : p = q := by
  induction p generalizing q with
  | nil =>
    cases q with
    | nil => rfl
    | cons s _ => cases e : s.start <;> simp [encode,e,number] at h
  | cons s p ih =>
    cases q with
    | nil => cases e : s.start <;> simp [encode,e,number] at h
    | cons t q =>
      simp only [encode,List.flatMap_cons,List.append_assoc] at h
      obtain ⟨a,h⟩ := number_unique h
      obtain ⟨l,h⟩ := number_unique h
      obtain ⟨b,r⟩ := List.append_inj h l
      have eq : s = t := by cases s; cases t; cases a; cases b; rfl
      rw [eq,ih (q := q) (by simpa only [encode,List.append_assoc] using r)]

private theorem payload (p : List Span) : (positions p).length ≤ (encode p).length := by
  induction p with
  | nil => exact Nat.le_refl _
  | cons s p ih =>
    simp only [positions,encode,List.flatMap_cons,List.length_append,List.length_range'] at *
    omega

variable {F : Description} {τ y : List Bool} {c k n b m : Nat} {S T : List Nat} {ps qs : Cover}

/-- Fix the program bits once. The varying input pays k, while the
    computation recorded by the executor must meet the work bound c. -/
theorem K_le_iff_U : K_le F c y k ↔
    ∃ x : List Bool, x.length ≤ k ∧ ∃ h, U F.encode x = some h ∧
      h.2.assigned.work ≤ c ∧
      List.ofFn (h.2.assigned.trace BitOp.eval ∘ h.2.circuit.output) = y := by
  simp only [U_encode]
  constructor
  · rintro ⟨x,bits,h,ok,cost,out⟩
    obtain ⟨_,sent,work⟩ := Description.circuit ok
    exact ⟨x,bits,h,ok,work ▸ cost,sent.symm.trans out⟩
  · rintro ⟨x,bits,h,ok,cost,out⟩
    obtain ⟨_,sent,work⟩ := Description.circuit ok
    exact ⟨x,bits,h,ok,work.symm ▸ cost,sent.trans out⟩

theorem K_le.output (h : K_le F c y k) : y.length ≤ c := by
  obtain ⟨_,_,⟨_,_⟩,_,work,rfl⟩ := h
  exact Nat.le_trans (Nat.le_add_left _ _) work

/-- Every requested gate occurs with its evaluated value in some block. -/
theorem Covers.value {Op : Nat → Type} {C : CircuitDescription Op} {v : C.Trace}
    (h : Covers F c (List.ofFn v) S ps) (g : C.Gate) (hg : g.val ∈ S) :
    ∃ p ∈ ps, ∃ s ∈ p.1, ∃ i, g.val = s.start + i ∧ s.bits[i]? = some (v g) := by
  obtain ⟨p,hp,atGate⟩ := List.mem_flatMap.mp (h.1 hg)
  obtain ⟨s,hs,inside⟩ := List.mem_flatMap.mp atGate
  obtain ⟨i,lt,addr⟩ := List.mem_range'.mp inside
  rw [Nat.one_mul] at addr
  refine ⟨p,hp,s,hs,i,addr,?_⟩
  have matchBits := ((h.2 p hp).1.2 s hs).2
  have bit := congrArg (fun bs => bs[i]?) matchBits.symm
  simpa [List.extract,List.getElem?_take,lt,← addr,g.isLt] using bit

theorem Covers.append (a : Covers F c τ S ps) (d : Covers F c τ T qs) :
    Covers F c τ (S ++ T) (ps ++ qs) := by
  constructor
  · rw [List.flatMap_append]
    intro i hi
    exact List.mem_append.mpr ((List.mem_append.mp hi).imp (@a.1 i) (@d.1 i))
  · intro p hp
    exact (List.mem_append.mp hp).elim (a.2 p) (d.2 p)

/-- Two bounds on the same trace combine even when their targets overlap. -/
theorem combine (a : N_le_on F c k τ S m) (d : N_le_on F c k τ T n)
    (all : List.range τ.length ⊆ S ++ T) : N_le F c k τ (m+n) := by
  obtain ⟨ps,hp,bp,np⟩ := a
  obtain ⟨qs,hq,bq,nq⟩ := d
  have h := hp.append hq
  refine ⟨ps ++ qs,⟨all.trans h.1,h.2⟩,?_,by rw [List.length_append]; omega⟩
  intro p hpq
  exact (List.mem_append.mp hpq).elim (bp p) (bq p)

theorem K_le.mono (h : K_le F c y k) {c' k'} (work : c ≤ c') (bits : k ≤ k') :
    K_le F c' y k' := by
  obtain ⟨x,hx,t,ok,hc,out⟩ := h
  exact ⟨x,Nat.le_trans hx bits,t,ok,Nat.le_trans hc work,out⟩

/-- A cover by at most n blocks. One fixed F produces the positions
    and values of each block independently within the same budgets. -/
theorem N_le_iff :
    N_le F c k τ n ↔
    ∃ blocks : List (List Span), List.range τ.length ⊆ blocks.flatMap positions ∧
      (∀ s ∈ blocks, valid τ s ∧ K_le F c (encode s) k) ∧ blocks.length ≤ n := by
  constructor
  · rintro ⟨ps,⟨cover,good⟩,cap,size⟩
    refine ⟨ps.map Prod.fst, ?_, ?_, by simpa using size⟩
    · simpa [List.flatMap_map,Function.comp_def] using cover
    · intro s hs
      obtain ⟨p,hp,rfl⟩ := List.mem_map.mp hs
      exact ⟨(good p hp).1,(good p hp).2.mono (Nat.le_refl _) (cap p hp)⟩
  · rintro ⟨ss,cover,good,size⟩
    refine ⟨ss.map (fun s => (s,k)),⟨?_,?_⟩,?_,by simpa using size⟩
    · simpa [List.flatMap_map,Function.comp_def] using cover
    · intro p hp
      obtain ⟨s,hs,rfl⟩ := List.mem_map.mp hp
      exact good s hs
    · intro p hp
      obtain ⟨s,_,rfl⟩ := List.mem_map.mp hp
      exact Nat.le_refl _

theorem Covers.mono (h : Covers F c τ S ps) {c'} (work : c ≤ c') : Covers F c' τ S ps :=
  ⟨h.1,fun p hp => ⟨(h.2 p hp).1,(h.2 p hp).2.mono work (Nat.le_refl _)⟩⟩

theorem sumK_le.mono (h : sumK_le F c τ b) {c' b'} (work : c ≤ c') (bits : b ≤ b') :
    sumK_le F c' τ b' := by
  obtain ⟨ps,hp,bp⟩ := h
  exact ⟨ps,hp.mono work,Nat.le_trans bp bits⟩

theorem N_le.mono (h : N_le F c k τ n) {c' k' n'} (work : c ≤ c') (bits : k ≤ k')
    (blocks : n ≤ n') : N_le F c' k' τ n' := by
  obtain ⟨ps,hp,bp,np⟩ := h
  exact ⟨ps,hp.mono work,fun p h => Nat.le_trans (bp p h) bits,Nat.le_trans np blocks⟩

private theorem totals (h : ∀ p ∈ ps, valid τ p.1 ∧ K_le F c (encode p.1) p.2)
    (cap : ∀ p ∈ ps, p.2 ≤ k) :
    (ps.map Prod.snd).sum ≤ ps.length * k ∧
    (ps.flatMap fun p => positions p.1).length ≤ ps.length * c := by
  induction ps with
  | nil => simp
  | cons p ps ih =>
    obtain ⟨hb,hw⟩ := ih (fun q hq => h q (by simp [hq])) (fun q hq => cap q (by simp [hq]))
    have bits := cap p (by simp)
    have output := Nat.le_trans (payload p.1) (h p (by simp)).2.output
    simp only [List.map_cons,List.sum_cons,List.flatMap_cons,List.length_append,
      List.length_cons,Nat.add_mul,Nat.one_mul]
    omega

/-- The multiplicative forms also cover zero budgets and empty traces. -/
theorem N_le.bounds (h : N_le F c k τ n) :
    sumK_le F c τ (n*k) ∧ τ.length ≤ n*c := by
  obtain ⟨parts,cover,cap,count⟩ := h
  have ⟨bits,output⟩ := totals cover.2 cap
  have size := List.nodup_range.length_le_of_subset cover.1
  rw [List.length_range] at size
  exact ⟨⟨parts,cover,Nat.le_trans bits (Nat.mul_le_mul_right k count)⟩,
    Nat.le_trans (Nat.le_trans size output) (Nat.mul_le_mul_right c count)⟩

/-- The exclusion premise of Security.Sound.excludes. The per-run cover
    and the conjectured lower bound must concern the same actual trace.
    Neither the transfer from protocol checks nor hardness is assumed globally. -/
theorem excludes {Op : Nat → Type} (eval : ∀ {a}, Op a → Bits a → Bool)
    {feasible enforced prohibited : Computation Op → Prop}
    (cover : ∀ C, feasible C → enforced C → N_le F c k (List.ofFn (C.trace eval)) n)
    (hard : ∀ C, feasible C → prohibited C → ¬ sumK_le F c (List.ofFn (C.trace eval)) (n*k)) :
    ∀ C, feasible C → enforced C → ¬ prohibited C :=
  fun C fits ok bad => hard C fits bad (cover C fits ok).bounds.1

/-- A bound on the number of blocks also answers the inverse question
    about the smallest admissible per-block input cap. -/
theorem cap_iff :
    (∃ b, minimum (fun j => N_le F c j τ n) = some b ∧ b ≤ k) ↔ N_le F c k τ n := by
  constructor
  · rintro ⟨b,eq,le⟩
    have h : N_le F c b τ n := (minimum_some.mp eq).1
    exact h.mono (Nat.le_refl _) le (Nat.le_refl _)
  · exact fun h => minimum_le (p := fun j => N_le F c j τ n) h

theorem N_bounds (h : N F c k τ = some n) :
    ∃ b, sumK F c τ = some b ∧ b ≤ n*k ∧ τ.length ≤ n*c := by
  have feasible : N_le F c k τ n := (minimum_some.mp h).1
  obtain ⟨total,work⟩ := feasible.bounds
  obtain ⟨b,eq,le⟩ := minimum_le total
  exact ⟨b,eq,le,work⟩

theorem empty (F : Description) (c k : Nat) : N F c k [] = some 0 ∧ sumK F c [] = some 0 := by
  have nil : Covers F c [] (List.range 0) [] := by simp [Covers]
  exact ⟨minimum_some.mpr ⟨⟨[],nil,by simp,by simp⟩,fun _ _ => Nat.zero_le _⟩,
    minimum_some.mpr ⟨⟨[],nil,by simp⟩,fun _ _ => Nat.zero_le _⟩⟩

end Verity.LocalComplexity
