module

public import security.Proofs.Transfer.DistributionalComm
public import security.Proofs.Transfer.Reuse
public import security.Proofs.Examples.Transfer.Outer
public import security.Proofs.Examples.Transfer.Honest

/-! A concrete partition. Every tile uses m² gates and two m-bit input
vectors. The output exposes all original wires as well as the products. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program FullHash Outer Classical
variable {t m n c k : Nat}

private theorem covered {I : Type} {l r : List I} (u : l.Nodup) (v : r.Nodup)
    (sub : l ⊆ r) (sz : r.length ≤ l.length) : l.Perm r := by
  apply (List.perm_ext_iff_of_nodup u v).mpr
  intro i
  refine ⟨fun a => sub a,fun a => ?_⟩
  apply Classical.byContradiction
  intro no
  have nd : (i::l).Nodup := List.nodup_cons.mpr ⟨no,u⟩
  have h := nd.length_le_of_subset (l₂ := r) (by
    intro j hj
    rcases List.mem_cons.mp hj with e|e
    · exact e.symm ▸ a
    · exact sub e)
  simp only [List.length_cons] at h
  omega

theorem tile_certificate (hc : m*m ≤ c) (hk : 2*m ≤ k) :
    Low c k (@X t m n) (Complexity.joint X T) (t*(m*m)) (t*(2*m)) ∧
    LimitedReuse (@X t m n) T 0 := by
  let ps : List (Input t m n) := Listed.items
  let cols := pairs (List.finRange m) (List.finRange m)
  let ids := pairs (List.finRange t) cols
  have distinct : ids.Nodup := pairs_unique (List.nodup_finRange t)
    (pairs_unique (List.nodup_finRange m) (List.nodup_finRange m))
  have all (j : Addr t m) : j ∈ ids := by obtain ⟨i,j,k⟩ := j; simp [ids,cols]
  let loc (p : Input t m n) := (List.get_of_mem (show p ∈ ps from Listed.all _)).choose
  let pos (j : Addr t m) := (List.get_of_mem (all j)).choose
  have pget (p : Input t m n) : ps.get (loc p) = p :=
    (List.get_of_mem (show p ∈ ps from Listed.all _)).choose_spec
  have get (j : Addr t m) : ids.get (pos j) = j := (List.get_of_mem (all j)).choose_spec
  let port (j : Addr t m) (b : Fin 2) : Input t m n :=
    .inr (j.1,if b = 0 then (false,j.2.1) else (true,j.2.2))
  let args (i : Fin ids.length) (b : Fin 2) :=
    (loc (port (ids.get i) b)).castAdd i.val
  let C : CircuitDescription BitOp :=
    { size := ps.length+ids.length
      gate := Fin.addCases (motive := fun i => Gate BitOp i.val)
        (fun _ => .input) (fun i => .apply .nand (args i))
      outputCount := 0, output := Fin.elim0 }
  let pi (p : Input t m n) : C.Gate := (loc p).castAdd ids.length
  let op (j : Addr t m) : C.Gate := Fin.natAdd ps.length (pos j)
  let feed : C.Gate → Input t m n := Fin.addCases ps.get (fun _ => .inl (.inr false))
  let read := Sum.elim pi op
  have prim (i : Fin ps.length) : C.computed (i.castAdd ids.length) = false := by
    simp [C,CircuitDescription.computed]
  have sz : C.computedGates.length ≤ ids.length := by
    have sub : C.computedGates ⊆ (List.finRange ids.length).map (Fin.natAdd ps.length) := by
      intro i
      change Fin (ps.length + ids.length) at i
      induction i using Fin.addCases with
      | left i =>
        intro hi
        have active := (List.mem_filter.mp hi).2
        rw [prim] at active
        contradiction
      | right i => exact fun _ => List.mem_map_of_mem (List.mem_finRange _)
    have nd : C.computedGates.Nodup := (List.nodup_finRange _).filter _
    simpa using nd.length_le_of_subset sub
  have perm : (ids.map op).Perm C.computedGates := by
    have inj : Function.Injective op := by
      intro i j e
      have a := congrArg Fin.val e
      change ps.length + (pos i).val = ps.length + (pos j).val at a
      exact (get i).symm.trans ((congrArg ids.get (Fin.ext (Nat.add_left_cancel a))).trans (get j))
    refine covered (List.pairwise_map.mpr (distinct.imp (fun h e => h (inj e)))) ((List.nodup_finRange _).filter _) ?_ (by simpa using sz)
    intro i hi
    obtain ⟨j,_,rfl⟩ := List.mem_map.mp hi
    exact List.mem_filter.mpr ⟨List.mem_finRange _,by simp [C,op,CircuitDescription.computed]⟩
  have sources (j : Addr t m) :
      C.sources (op j) = List.ofFn (fun b => pi (port j b)) := by
    simp only [CircuitDescription.sources,C,op,Fin.addCases_right]
    simp only [args,get]
    rfl
  let ins (i : Fin t) := (pairs bits (List.finRange m)).map
    (fun a => pi (.inr (i,a)))
  let block (i : Fin t) : Block C := ((cols.map (Prod.mk i)).map op,ins i)
  let bs := (List.finRange t).map block
  have clen : cols.length = m*m := by simp [cols]
  have ilen (i : Fin t) : (ins i).length = 2*m := by simp [ins,show bits.length = 2 by decide]
  have count : ids.length = t*(m*m) := by simp [ids,clen]
  have result (w : Draw t m n) :
      C.evaluate BitOp.eval (X w ∘ feed) ∘ read = Complexity.joint X T w := by
    have input (p : Input t m n) :
        C.evaluate BitOp.eval (X w ∘ feed) (pi p) = X w p := by
      rw [C.evaluate_input _ _ _ (prim _)]
      simp only [feed,Function.comp_apply,Fin.addCases_left,pget]
    funext j
    rcases j with p|j
    · exact input p
    · have correct := C.evaluate_correct BitOp.eval (X w ∘ feed) (op j)
      simp only [CircuitDescription.correctAt,C,op,Fin.addCases_right] at correct
      simp only [args,get,BitOp.eval] at correct
      change C.evaluate BitOp.eval (X w ∘ feed) (op j) = _
      erw [correct]
      change (!(C.evaluate BitOp.eval (X w ∘ feed) (pi (port j 0)) &&
        C.evaluate BitOp.eval (X w ∘ feed) (pi (port j 1)))) = _
      rw [input,input]
      rfl

  have reuse : LimitedReuse (@X t m n) T 0 := by
    apply full_trace C feed op (fun w => congrArg (· ∘ Sum.inr) (result w))
    intro i hi
    exact List.mem_map.mp (perm.mem_iff.mpr
      (List.mem_filter.mpr ⟨List.mem_finRange _,hi⟩)) |>.imp (fun _ h => h.2)
  refine ⟨?_,reuse⟩
  refine Low.circuit C bs (by omega) feed ⟨?_,?_,?_⟩ read result
  · apply List.Perm.trans _ perm
    simp only [bs,List.flatMap_map,block,ids,pairs,List.map_flatMap]
    exact List.Perm.refl _
  · simp [bs,Function.comp_def,block,ilen,List.map_const',List.sum_replicate_nat]
  · intro b hb
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hb
    refine ⟨by simpa [block,clen],by simpa [block,ilen],?_⟩
    intro g hg p hp
    obtain ⟨j,hj,rfl⟩ := List.mem_map.mp hg
    obtain ⟨q,_,rfl⟩ := List.mem_map.mp hj
    rw [sources] at hp
    obtain ⟨a,rfl⟩ := List.mem_ofFn.mp hp
    right; left
    apply List.mem_map_of_mem
    by_cases e : a = 0 <;> simp [bits,e]

theorem tiles (hc : m*m ≤ c) (hk : 2*m ≤ k) :
    Low c k (@X t m n) (Complexity.joint X T) (t*(m*m)) (t*(2*m)) :=
  (tile_certificate hc hk).1

theorem outer_reuse (t m n : Nat) : LimitedReuse (@X t m n) T 0 :=
  (tile_certificate (m := m) (Nat.le_refl _) (Nat.le_refl _)).2

theorem outer_simple {xs : List (Draw t m n)} (nonempty : 0 < xs.length)
    (hc : m*m ≤ c) (hk : 2*m ≤ k) :
    DistributionalComm xs id xs X ⟨c,k,t*(m*m),t*(2*m)⟩
      (fun _ => True) (Complexity.joint X T) :=
  .of_low nonempty (tiles hc hk)

end Verity.Transfer
