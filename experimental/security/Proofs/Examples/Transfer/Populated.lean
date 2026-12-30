module

public import security.Proofs.Examples.Transfer.Honest

/-! The ideal finite experiments exist, including for the large
numerical parameters. This argument never enumerates the tables. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FullHash
open Verity Classical
variable {I J : Type}

theorem listed_functions [Listed I] [Listed J] [Nonempty J] :
    ∃ l : List (I → J), l.length = width J ^ width I ∧ ∀ f, f ∈ l := by
  have cover (ids : List I) :
      ∃ l : List (I → J), l.length = width J ^ ids.length ∧
        ∀ f : I → J, ∃ g ∈ l, ∀ i ∈ ids, g i = f i := by
    induction ids with
    | nil =>
      exact ⟨[fun _ => Classical.ofNonempty],by simp,
        fun _ => ⟨fun _ => Classical.ofNonempty,by simp,by simp⟩⟩
    | cons i ids ih =>
      obtain ⟨l,size,all⟩ := ih
      let extend := fun (q : (I → J) × J) (k : I) => if k = i then q.2 else q.1 k
      refine ⟨(pairs l Listed.items).map extend,by
        rw [List.length_map,pairs_length,size,List.length_cons,Nat.pow_succ],?_⟩
      intro f
      obtain ⟨g,mem,eq⟩ := all f
      refine ⟨extend (g,f i),List.mem_map_of_mem (pairs_mem.mpr ⟨mem,Listed.all _⟩),?_⟩
      intro k hk
      by_cases h : k = i
      · simp [extend,h]
      · exact (ite_eq_right h).trans (eq k ((List.mem_cons.mp hk).resolve_left h))
  obtain ⟨l,size,all⟩ := cover Listed.items
  refine ⟨l,size,?_⟩
  intro f
  obtain ⟨g,mem,eq⟩ := all f
  rwa [← show g = f from funext fun i => eq i (Listed.all _)]

noncomputable instance instListedForallOfNonempty [Listed I] [Listed J] [Nonempty J] : Listed (I → J) :=
  ⟨listed_functions.choose,listed_functions.choose_spec.2⟩

theorem coin_count [Listed I] {rs : List (I → Bool)} (coins : Uniform rs) :
    rs.length ≤ 2 ^ width I := by
  obtain ⟨l,size,all⟩ := listed_functions (I := I) (J := Bool)
  have bound := coins.unique.length_le_of_subset (show rs ⊆ l from fun _ _ => all _)
  rwa [size,show width Bool = 2 by rfl] at bound

theorem exists_uniform (I : Type) [Listed I] : ∃ l : List I, Uniform l := by
  have sub (ids : List I) : ∃ l : List I, l.Nodup ∧ ids ⊆ l := by
    induction ids with
    | nil => exact ⟨[],by simp,by simp⟩
    | cons i ids ih =>
      obtain ⟨l,nd,all⟩ := ih
      by_cases mem : i ∈ l
      · exact ⟨l,nd,List.cons_subset.mpr ⟨mem,all⟩⟩
      · exact ⟨i::l,List.nodup_cons.mpr ⟨mem,nd⟩,
          List.cons_subset.mpr ⟨by simp,fun _ h => List.mem_cons_of_mem _ (all h)⟩⟩
  obtain ⟨l,nd,mem⟩ := sub Listed.items
  exact ⟨l,nd,fun i => mem (Listed.all i)⟩

/-- Task inputs, verifier masks and ideal tables are all sampled
    independently, including in the large numerical examples. -/
theorem experiment (A R H : Type) [Listed A] [Listed R] [Listed H]
    (x : A) (r : R) (table : H) :
    ∃ (xs : List A) (rs : List R) (hs : List H),
      Uniform xs ∧ Uniform rs ∧ Uniform hs ∧ 0 < (pairs (pairs xs rs) hs).length := by
  obtain ⟨xs,ux⟩ := exists_uniform A
  obtain ⟨rs,ur⟩ := exists_uniform R
  obtain ⟨hs,uh⟩ := exists_uniform H
  exact ⟨xs,rs,hs,ux,ur,uh,List.length_pos_of_mem (pairs_mem.mpr
    ⟨pairs_mem.mpr ⟨ux.full x,ur.full r⟩,uh.full table⟩)⟩

end Verity.Transfer.FullHash
