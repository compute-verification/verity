module

public import security.Proofs.Transfer.Products
public import security.Proofs.Transfer.Projection
public import security.Proofs.Examples.Transfer.Tiles

/-! Positive binary outer products. The verifier checks only the products.
The comparator can still recover every internal wire of any optimal solver. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Transfer.Positive
open Verity Program Outer FullHash Parents Classical
variable {t m n c k : Nat}

def prod (w : Draw t m n) (i : Addr t m) :=
  w.2 i.1 (false,i.2.1) && w.2 i.1 (true,i.2.2)

private def single (n : Nat) (i : Addr t m) : Draw t m n :=
  (fun _ => false, fun a p => decide (a = i.1 ∧
    p.2 = if p.1 then i.2.2 else i.2.1))

private theorem single_eq (i j : Addr t m) :
    prod (single n i) j = decide (j = i) := by
  obtain ⟨a,b,d⟩ := i
  obtain ⟨e,f,g⟩ := j
  by_cases h : e = a <;> simp [prod,single,h]

private def off (t m n : Nat) : Draw t m n := (fun _ => false,fun _ _ => false)

theorem probes (t m n : Nat) : Parents.Probes (@X t m n) prod (fun _ => True) := by
  let V := Fin n ⊕ Fin t × Cell m
  let u (w : Draw t m n) : V → Bool := Sum.elim w.1 (fun p => w.2 p.1 p.2)
  let left (i : Addr t m) : V := .inr (i.1,false,i.2.1)
  let right (i : Addr t m) : V := .inr (i.1,true,i.2.2)
  apply product_probes u left right
  · intro i h; exact Bool.false_ne_true (congrArg (fun p => p.2.1) (Sum.inr.inj h))
  · rintro ⟨a,b,c⟩ ⟨d,e,f⟩
    simp [left,right]; grind
  · intros; rfl
  · rintro i ((a|v)|j)
    · exact ⟨.inl a,fun _ _ _ _ e => e⟩
    · exact ⟨left i,fun _ _ _ _ _ => rfl⟩
    · exact ⟨.inr j,fun _ _ _ _ e => e⟩
  · intro a b c d e r
    let w : Draw t m n := (fun i => r (.inl i),fun i j => r (.inr (i,j)))
    have eq : u w = r := by funext i; cases i <;> rfl
    exact ⟨w,trivial,by simp [eq]⟩

def ids (t m : Nat) := pairs (List.finRange t) (pairs (List.finRange m) (List.finRange m))

theorem length_ids : (ids t m).length = t*(m*m) := by simp [ids]
theorem distinct_ids : (ids t m).Nodup := pairs_unique (List.nodup_finRange _)
  (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))

/-- Every tiled product and its complement. One block per tile. -/
theorem build (hc : 2*(m*m) ≤ c) (hk : 2*m ≤ k) :
    Low c k (@X t m n) (both X prod) (2*(t*(m*m))) (t*(2*m)) := by
  let ps : List (Input t m n) := Listed.items
  let cols := pairs (List.finRange m) (List.finRange m)
  let js := ids t m
  have all (j : Addr t m) : j ∈ js := by obtain ⟨i,j,k⟩ := j; simp [js,ids]
  let loc (p : Input t m n) := (List.get_of_mem (show p ∈ ps from Listed.all _)).choose
  let pos (j : Addr t m) := (List.get_of_mem (all j)).choose
  have pget (p : Input t m n) : ps.get (loc p) = p :=
    (List.get_of_mem (show p ∈ ps from Listed.all _)).choose_spec
  have get (j : Addr t m) : js.get (pos j) = j := (List.get_of_mem (all j)).choose_spec
  let port (j : Addr t m) (b : Fin 2) : Input t m n :=
    .inr (j.1,if b = 0 then (false,j.2.1) else (true,j.2.2))
  let args (i : Fin js.length) (b : Fin 2) := (loc (port (js.get i) b)).castAdd i.val
  let first := Fin.addCases (motive := fun i => Gate BitOp i.val)
    (m := ps.length) (n := js.length) (fun _ => .input) (fun i => .apply .nand (args i))
  let C : CircuitDescription BitOp :=
    { size := ps.length+js.length+js.length
      gate := Fin.addCases (motive := fun i => Gate BitOp i.val)
        first (fun i => .apply .nand (fun _ => (i.natAdd ps.length).castAdd i.val))
      outputCount := 0, output := Fin.elim0 }
  let pi (p : Input t m n) : C.Gate := ((loc p).castAdd js.length).castAdd js.length
  let neg (j : Addr t m) : C.Gate := ((pos j).natAdd ps.length).castAdd js.length
  let out (j : Addr t m) : C.Gate := (pos j).natAdd (ps.length+js.length)
  let feed : C.Gate → Input t m n := Fin.addCases
    (Fin.addCases ps.get (fun _ => .inl (.inr false))) (fun _ => .inl (.inr false))
  have negsrc (j) : C.sources (neg j) = List.ofFn (fun b => pi (port j b)) := by
    simp only [CircuitDescription.sources,C,neg,Fin.addCases_left,first,Fin.addCases_right,args,get]
    rfl
  have outsrc (j) : C.sources (out j) = List.ofFn (fun _ : Fin 2 => neg j) := by
    simp only [CircuitDescription.sources,C,out,Fin.addCases_right]
    rfl
  let ins (i : Fin t) := (pairs bits (List.finRange m)).map (fun a => pi (.inr (i,a)))
  let row (i : Fin t) := cols.map (Prod.mk i)
  let block (i : Fin t) : Block C := ((row i).map neg ++ (row i).map out,ins i)
  let bs := (List.finRange t).map block
  have ilen (i : Fin t) : (ins i).length = 2*m := by simp [ins,show bits.length = 2 by decide]
  have cover : (bs.flatMap Prod.fst).Perm (js.map neg ++ js.map out) := by
    suffices ∀ l : List (Fin t), ((l.map block).flatMap Prod.fst).Perm
        (((l.flatMap row).map neg) ++ ((l.flatMap row).map out)) from this _
    intro l
    induction l with
    | nil => exact .nil
    | cons i l ih =>
      simp only [List.map_cons,List.flatMap_cons,List.map_append]
      have perm := List.Perm.append_left ((row i).map out) ih
      have swap : ((row i).map out ++ ((l.flatMap row).map neg ++ (l.flatMap row).map out)).Perm
          ((l.flatMap row).map neg ++ ((row i).map out ++ (l.flatMap row).map out)) := by
        rw [← List.append_assoc, ← List.append_assoc]
        exact List.perm_append_comm.append_right _
      simpa only [block,List.append_assoc] using
        List.Perm.append_left ((row i).map neg) (perm.trans swap)
  have perm : (js.map neg ++ js.map out).Perm C.computedGates := by
    have unique : (js.map neg ++ js.map out).Nodup := by
      have inj : Function.Injective pos :=
        fun a b e => (get a).symm.trans ((congrArg js.get e).trans (get b))
      apply List.nodup_append.mpr
      refine ⟨?_,?_,?_⟩
      · apply List.pairwise_map.mpr
        refine distinct_ids.imp ?_
        intro a b ne e
        apply ne
        apply inj
        apply Fin.ext
        simpa only [neg,Fin.val_castAdd,Fin.val_natAdd,Nat.add_right_inj] using congrArg Fin.val e
      · apply List.pairwise_map.mpr
        refine distinct_ids.imp ?_
        intro a b ne e
        apply ne
        apply inj
        apply Fin.ext
        simpa only [out,Fin.val_natAdd,Nat.add_right_inj] using congrArg Fin.val e
      · intro p hp q hq eq
        obtain ⟨i,_,rfl⟩ := List.mem_map.mp hp
        obtain ⟨j,_,rfl⟩ := List.mem_map.mp hq
        have h := congrArg Fin.val eq
        simp [neg,out] at h
        omega
    apply (List.perm_ext_iff_of_nodup unique ((List.nodup_finRange _).filter _)).mpr
    intro p
    constructor
    · intro hp
      refine List.mem_filter.mpr ⟨List.mem_finRange _,?_⟩
      rcases List.mem_append.mp hp with h|h
      · obtain ⟨j,_,rfl⟩ := List.mem_map.mp h
        simp [C,first,CircuitDescription.computed,neg]
      · obtain ⟨j,_,rfl⟩ := List.mem_map.mp h
        simp [C,CircuitDescription.computed,out]
    · intro hp
      have active := (List.mem_filter.mp hp).2
      have ppos (i : Fin js.length) : pos (js.get i) = i := by
        apply Fin.ext
        exact (show js.Nodup from distinct_ids).getElem_inj.mp (get (js.get i))
      change Fin (ps.length + js.length + js.length) at p
      induction p using Fin.addCases with
      | left i =>
        induction i using Fin.addCases with
        | left i => simp [C,first,CircuitDescription.computed] at active
        | right i => exact List.mem_append_left _ (List.mem_map.mpr
            ⟨js.get i,List.get_mem _ _,by simp only [neg,ppos]⟩)
      | right i => exact List.mem_append_right _ (List.mem_map.mpr
          ⟨js.get i,List.get_mem _ _,by simp only [out,ppos]⟩)
  refine Low.circuit C bs ?_ feed ⟨cover.trans perm,?_,?_⟩ (Sum.elim pi (Sum.elim out neg)) ?_
  · rw [← perm.length_eq]
    simp [js,length_ids,Nat.two_mul]
  · simp [bs,Function.comp_def,block,ilen,List.map_const',List.sum_replicate_nat]
  · intro b hb
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hb
    refine ⟨by simpa [block,row,cols,Nat.two_mul] using hc,by simpa only [block,ilen] using hk,?_⟩
    intro p hp q hq
    rcases List.mem_append.mp hp with h|h
    · obtain ⟨j,hj,rfl⟩ := List.mem_map.mp h
      obtain ⟨p,_,rfl⟩ := List.mem_map.mp hj
      rw [negsrc] at hq
      obtain ⟨b,rfl⟩ := List.mem_ofFn.mp hq
      right; left
      apply List.mem_map_of_mem
      by_cases e : b = 0 <;> simp [bits,e]
    · obtain ⟨j,hj,rfl⟩ := List.mem_map.mp h
      rw [outsrc] at hq
      obtain ⟨_,rfl⟩ := List.mem_ofFn.mp hq
      exact .inl (List.mem_append_left _ (List.mem_map_of_mem hj))
  · intro w
    let tr := C.evaluate BitOp.eval (X w ∘ feed)
    have raw' (p) : tr (pi p) = X w p := by
      unfold tr
      rw [C.evaluate_input _ _ _ (by simp [C,first,CircuitDescription.computed,pi])]
      simp only [feed,pi,Function.comp_apply,Fin.addCases_left,pget]
    have middle (j) : tr (neg j) = !prod w j := by
      have h := C.evaluate_correct BitOp.eval (X w ∘ feed) (neg j)
      simp only [CircuitDescription.correctAt,C,neg,Fin.addCases_left,first,Fin.addCases_right,
        args,get,BitOp.eval] at h
      change tr (neg j) = _
      refine h.trans ?_
      change (!(tr (pi (port j 0)) && tr (pi (port j 1)))) = _
      rw [raw',raw']
      rfl
    funext i
    rcases i with p|j|j
    · exact raw' p
    · have h := C.evaluate_correct BitOp.eval (X w ∘ feed) (out j)
      simp only [CircuitDescription.correctAt,C,out,Fin.addCases_right,BitOp.eval] at h
      change tr (out j) = _
      refine h.trans ?_
      change (!(tr (neg j) && tr (neg j))) = prod w j
      simp [middle]
    · exact middle j


/-- B at the exact optimum. The assumption checks only positive products.
The conclusion covers every wire, with the original indexing. -/
theorem replay {C : CircuitDescription BitOp} (feed : C.Gate → Input t m n)
    (pin : Addr t m → C.Gate)
    (ok : ∀ w, trace C feed X w ∘ pin = prod w)
    (cap : C.computedGates.length ≤ 2*(t*(m*m))) :
    C.computedGates.length = 2*(t*(m*m)) ∧
    Low (2*(m*m)) (2*m) X (trace C feed X) (2*(t*(m*m))) (t*(2*m)) := by
  obtain ⟨a⟩ := allocate (C := C) (pin := pin) (feed := feed)
    (probes t m n).toTests (fun w _ => ok w)
  have lower := (a.count (ids t m) distinct_ids).1
  rw [length_ids] at lower
  have run := build (t := t) (m := m) (n := n) (Nat.le_refl _) (Nat.le_refl _)
  obtain ⟨Y,small,agree⟩ := a.reproduce (ids t m) distinct_ids
    (by rw [length_ids]; exact cap) (fun w _ => ok w) id run
  have eq : Y = trace C feed X := funext fun w => agree w trivial
  exact ⟨Nat.le_antisymm cap lower, eq ▸ small⟩

/-- The near-optimal case for an arbitrary selection of q private bits. -/
theorem private_wires {C : CircuitDescription BitOp} {s q : Nat} (hm : 0 < m)
    (feed : C.Gate → Input t m n) (pin : Addr t m → C.Gate) (read : Fin q → C.Gate)
    (ok : ∀ w, trace C feed X w ∘ pin = prod w)
    (cap : C.computedGates.length ≤ 2*(t*(m*m))+s) :
    ∃ r, r ≤ 4*s+q ∧ Low (2*(m*m)) (2*m) X (fun w => trace C feed X w ∘ read)
      (2*(t*(m*m))+r) (t*(2*m)+2*r) := by
  obtain ⟨a⟩ := allocate (C := C) (pin := pin) (feed := feed)
    (probes t m n).toTests (fun w _ => ok w)
  have room : 1 ≤ 2*(m*m) := by have := Nat.mul_pos hm hm; omega
  have b := build (t := t) (m := m) (n := n) (Nat.le_refl _) (Nat.le_refl _)
  let f : Input t m n ⊕ Addr t m → Input t m n ⊕ Addr t m ⊕ Addr t m :=
    Sum.elim Sum.inl (fun i => .inr (.inl i))
  have simple : Low (2*(m*m)) (2*m) (@X t m n) (Complexity.joint X prod)
      (2*(t*(m*m))) (t*(2*m)) := by
    have eq : Complexity.joint (@X t m n) prod = fun w => both X prod w ∘ f := by
      funext w i
      cases i <;> rfl
    rw [eq]
    exact b.select f
  obtain ⟨Y,r,bound,l,h⟩ := a.private_output (s := s) (probes t m n) (fun w _ => ok w)
    (ids t m) distinct_ids (by rintro ⟨i,j,k⟩; simp [ids]) (by rw [length_ids]; exact cap)
    room (by omega) read id (fun _ => True) simple (fun w _ => ok w)
  have eq : Y = fun w => trace C feed X w ∘ read := funext fun w => h w trivial
  exact ⟨r,bound,eq ▸ l⟩

/-- Giving only X and the checked products to a fresh circuit leaves
at least N distinct functions to compute. All N can be obtained by NOT. -/
theorem missing {r : Nat}
    (run : Complexity.joint (@X t m n) prod ⟶[BitOp.eval,fun _ => True,r]
      (fun w i => !prod w i)) : t*(m*m) ≤ r := by
  obtain ⟨C,size,f,o,ok⟩ := run
  let Y := Complexity.joint (@X t m n) prod
  have value (w) (i : Addr t m) : trace C f Y w (o i) = !prod w i :=
    congrFun (ok w trivial) i
  have inj : Function.Injective o := by
    intro i j eq
    have e := value (single n i) j
    rw [← eq,value,single_eq,single_eq] at e
    apply Eq.symm
    simpa using e
  have computed (i) : C.computed (o i) = true := by
    cases h : C.computed (o i) <;> try rfl
    have raw (w) : Y w (f (o i)) = !prod w i :=
      (C.evaluate_input BitOp.eval (Y w ∘ f) (o i) h).symm.trans (value w i)
    have lo := raw (off t m n)
    have hi := raw (single n i)
    rw [single_eq] at hi
    rcases q : f (o i) with ((a|v)|p)|j <;> rw [q] at lo hi
    · contradiction
    · cases v <;> simp [Y,X,Complexity.joint,off,prod,FullHash.raw] at lo hi
    · contradiction
    · contradiction
  have unique : ((ids t m).map o).Nodup :=
    List.pairwise_map.mpr (distinct_ids.imp (fun ne e => ne (inj e)))
  have sub : (ids t m).map o ⊆ C.computedGates := by
    intro g hg
    obtain ⟨i,_,rfl⟩ := List.mem_map.mp hg
    exact List.mem_filter.mpr ⟨List.mem_finRange _,computed i⟩
  simpa only [List.length_map,length_ids] using Nat.le_trans (unique.length_le_of_subset sub) size

theorem loss {h : Nat} (limited : LimitedReuse (@X t m n) prod h) : t*(m*m) ≤ h := by
  obtain ⟨C,sz,feed,read,eq⟩ := (build (t := t) (m := m) (n := n)
    (Nat.le_refl _) (Nat.le_refl _)).fits
  let pin := fun i => read (.inr (.inl i))
  have ok (w) : trace C feed X w ∘ pin = prod w :=
    funext fun i => congrFun (eq w trivial) (.inr (.inl i))
  obtain ⟨a,b,cap,left,right⟩ := limited_iff_trace.mp limited C feed (fun _ => True)
    (fun i _ => ⟨pin i,trivial,fun w _ => congrFun (ok w) i⟩)
  obtain ⟨D,dc,f,o,e⟩ := left
  obtain ⟨al⟩ := allocate (C := D) (pin := o) (feed := f) (probes t m n).toTests e
  have lo := (al.count (ids t m) distinct_ids).1
  rw [length_ids] at lo
  have rem := missing (t := t) (m := m) (n := n) (r := b)
    (show Complexity.joint X prod ⟶[BitOp.eval,fun _ => True,b] (fun w i => !prod w i) from by
      obtain ⟨R,rs,rf,ro,rr⟩ := right
      refine ⟨R,rs,rf,fun i => ro (read (.inr (.inr i))),?_⟩
      intro w hw
      exact funext fun i => (congrFun (rr w hw) (read (.inr (.inr i)))).trans
        (congrFun (eq w hw) (.inr (.inr i))))
  omega

end Verity.Transfer.Positive
