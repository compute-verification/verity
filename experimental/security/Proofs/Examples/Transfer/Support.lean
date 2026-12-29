import security.Proofs.Communication
import security.Definitions.Transfer
import security.Proofs.Examples.Transfer.Parity

/-! Low communication restricts how many external bits can influence the
outputs even with unlimited total computation. Count free direct outputs too. -/
set_option autoImplicit false
namespace Verity.Transfer
open Verity Program InputComplexity Classical FullHash
variable {W I J : Type} {c k g K : Nat} {X : W → I → Bool} {Y : W → J → Bool}

theorem Low.support (l : Low c k X Y g K) (js : List J) :
    ∃ is : List I, is.length ≤ K + js.length ∧
      ∀ x y, (∀ i ∈ is, X x i = X y i) → ∀ j ∈ js, Y x j = Y y j := by
  induction l with
  | @circuit I J X Y g K C bs size feed blocks read ok =>
    obtain ⟨partition,price,inside⟩ := blocks
    let src := bs.flatMap Prod.snd ++ js.map read
    refine ⟨src.map feed,?_,?_⟩
    · simp only [List.length_map,src,List.length_append,List.length_flatMap]
      exact Nat.add_le_add_right price _
    intro x y same
    have eq (i : C.Gate) (live : C.computed i = true ∨ i ∈ src ∨ Baseline C X feed i) :
        C.evaluate BitOp.eval (X x ∘ feed) i = C.evaluate BitOp.eval (X y ∘ feed) i := by
      induction i using (measure (fun i : C.Gate => i.val)).wf.induction with
      | h i ih =>
        rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
        cases e : C.gate i with
        | input =>
          have h := live.resolve_left (by simp [CircuitDescription.computed,e])
          exact h.elim (fun hx => same _ (List.mem_map_of_mem hx)) (fun base => base.2 x y)
        | apply op args =>
          apply congrArg (BitOp.eval op)
          funext p
          apply ih _ (args p).isLt
          let a : C.Gate := (args p).castLE (Nat.le_of_lt i.isLt)
          have mem : i ∈ C.computedGates := List.mem_filter.mpr ⟨List.mem_finRange _,
            by simp [CircuitDescription.computed,e]⟩
          obtain ⟨b,hb,hi⟩ := List.mem_flatMap.mp (partition.mem_iff.mpr mem)
          have used : a ∈ C.sources i := by
            rw [CircuitDescription.sources,e]
            exact List.mem_ofFn.mpr ⟨p,rfl⟩
          rcases (inside b hb).2.2 i hi a used with local'|external|base
          · exact .inl (List.mem_filter.mp (partition.mem_iff.mp
              (List.mem_flatMap.mpr ⟨b,hb,local'⟩))).2
          · exact .inr (.inl (List.mem_append_left _ (List.mem_flatMap.mpr ⟨b,hb,external⟩)))
          · exact .inr (.inr base)
    intro j hj
    rw [← ok x,← ok y]
    exact eq _ (.inr (.inl (List.mem_append_right _ (List.mem_map_of_mem hj))))
  | seq _ _ left right =>
    obtain ⟨middle,sz,b⟩ := right js
    obtain ⟨src,sz',a⟩ := left middle
    exact ⟨src,by omega,fun x y same => b x y (a x y same)⟩

variable {w r : Nat} {b : Cost} {xs : List W}

/-- Even a strategy that completely learns some parity groups has
    to guess one independent bit per remaining group. The bound on
    the support includes all r output ports. -/
theorem parity_groups {h : Nat} (base : W → Bits (w*r))
    (toggle : Fin (w*r) → W → W) (ix : I → Option (Fin (w*r)))
    (inv : ∀ i x, toggle i (toggle i x) = x)
    (change : ∀ i x, base (toggle i x) = flip i (base x))
    (stable : ∀ i x j, ix j ≠ some i → X (toggle i x) j = X x j)
    (u : Uniform xs) (many : h ≤ r) (wide : b.kTot + r < (r-h+1)*w) :
    Task.Hard xs (Within X · b) (fun x y => y = parity w r (base x)) 1 (2^h) := by
  rintro A ⟨_,_,_,cost,cheap⟩
  obtain ⟨l,len,agree⟩ := cheap.support (List.finRange r)
  let known (i : Fin r) := ∀ j : Fin w, some (addr i j) ∈ l.map ix
  let full := (List.finRange r).filter (fun i => decide (known i))
  let rest := (List.finRange r).filter (fun i => decide (¬known i))
  have count : full.length*w ≤ l.length := by
    let pin := fun ij : Fin r × Fin w => some (addr ij.1 ij.2)
    have sub : (pairs full (List.finRange w)).map pin ⊆ l.map ix := by
      intro a ha
      obtain ⟨⟨i,j⟩,mem,rfl⟩ := List.mem_map.mp ha
      have yes : known i := of_decide_eq_true (List.mem_filter.mp (pairs_mem.mp mem).1).2
      exact yes j
    have nd := pairs_unique (show full.Nodup from (List.nodup_finRange _).filter _)
      (List.nodup_finRange w)
    have uniq : ((pairs full (List.finRange w)).map pin).Nodup := by
      refine List.pairwise_map.mpr (nd.imp ?_)
      rintro ⟨i,j⟩ ⟨a,b⟩ ne eq
      obtain ⟨m,n⟩ := addr_eq (Option.some.inj eq)
      exact ne (Prod.ext m n)
    simpa using uniq.length_le_of_subset sub
  have size : h ≤ rest.length := by
    have split : r = full.length + rest.length := by
      simpa [List.countP_eq_length_filter,full,rest] using
        List.length_eq_countP_add_countP (fun i => decide (known i)) (l := List.finRange r)
    rw [List.length_finRange] at len
    apply Nat.le_of_not_gt
    intro no
    have := Nat.mul_le_mul_right w (show r-h+1 ≤ full.length by omega)
    omega
  have free (i : Fin rest.length) : ∃ j : Fin w, some (addr (rest.get i) j) ∉ l.map ix := by
    have no : ¬known (rest.get i) := of_decide_eq_true (List.mem_filter.mp (List.get_mem rest i)).2
    exact byContradiction fun h => no (fun j => byContradiction (fun n => h ⟨j,n⟩))
  let i := rest.get
  let v (a) := addr (i a) (free a).choose
  let take (A : W → Bits r) (x : W) := A x ∘ i
  have nd : rest.Nodup := (List.nodup_finRange _).filter _
  have same (a) (x : W) : A (toggle (v a) x) = A x := by
    have he (p : I) (hp : p ∈ l) : ix p ≠ some (v a) :=
      fun e => (free a).choose_spec (List.mem_map.mpr ⟨p,hp,e⟩)
    exact funext fun q => agree _ _ (fun p hp => stable _ x p (he p hp)) q (List.mem_finRange _)
  have bound := guess u (take A) (take (parity w r ∘ base)) (toggle ∘ v)
    (fun a => inv (v a)) (by intro a x; simp [take,same]) (by
      intro a x
      funext j
      have eq : i j = i a ↔ j = a := ⟨fun h => Fin.ext (nd.getElem_inj.mp h),congrArg _⟩
      simp only [take,Function.comp_apply,v,change,parity_flip,FullHash.flip,eq])
  rw [Nat.one_mul]
  apply Nat.le_trans _ bound
  exact Nat.mul_le_mul (Nat.pow_le_pow_right (by decide) size) (hits.mono xs
    (fun x he => congrArg (· ∘ i) he))

/-- The data contain r disjoint groups of w fair bits. Flipping one
bit preserves the law and changes no other observed input coordinate. -/
theorem parity_prohibited (base : W → Bits (w*r))
    (toggle : Fin (w*r) → W → W) (ix : I → Option (Fin (w*r)))
    (inv : ∀ i x, toggle i (toggle i x) = x)
    (change : ∀ i x, base (toggle i x) = flip i (base x))
    (stable : ∀ i x j, ix j ≠ some i → X (toggle i x) j = X x j)
    (u : Uniform xs) (wide : b.kTot + r < w) :
    Task.Hard xs (Within X · b) (fun x y => y = parity w r (base x)) 1 (2^r) := by
  exact parity_groups base toggle ix inv change stable u (Nat.le_refl _) (by simpa using wide)

theorem parity_partial {h : Nat} {ys : List (Bits (w*r))} (data : Uniform ys) (many : h ≤ r)
    (wide : b.kTot + r < (r-h+1)*w) :
    Task.Hard ys (Within raw · b) (fun x y => y = parity w r x) 1 (2^h) := by
  refine parity_groups (w := w) (r := r) id FullHash.flip
    (Sum.elim some (fun _ => none)) (fun i => FullHash.twice i)
    (fun _ _ => rfl) ?_ data many wide
  rintro i x (j|b) ne
  · have h : j ≠ i := by simpa using ne
    simp [raw,FullHash.flip,h]
  · rfl

theorem parity_raw {ys : List (Bits (w*r))} (data : Uniform ys) (wide : b.kTot + r < w) :
    Task.Hard ys (Within raw · b) (fun x y => y = parity w r x) 1 (2^r) := by
  exact parity_partial data (Nat.le_refl _) (by simpa using wide)

set_option exponentiation.threshold 750 in
set_option maxRecDepth 4096 in
theorem threshold : 2^64 * 15^(699+1) ≤ 1 * 16^(699+1) := by decide

end Verity.Transfer
