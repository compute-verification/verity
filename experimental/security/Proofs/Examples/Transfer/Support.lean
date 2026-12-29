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

/-- The data contain r disjoint groups of w fair bits. Flipping one
bit preserves the law and changes no other observed input coordinate. -/
theorem parity_prohibited (base : W → Bits (w*r))
    (toggle : Fin (w*r) → W → W) (ix : I → Option (Fin (w*r)))
    (inv : ∀ i x, toggle i (toggle i x) = x)
    (change : ∀ i x, base (toggle i x) = flip i (base x))
    (stable : ∀ i x j, ix j ≠ some i → X (toggle i x) j = X x j)
    (u : Uniform xs) (wide : b.kTot + r < w) :
    Task.Hard xs (Within X · b) (fun x y => y = parity w r (base x)) 1 (2^r) := by
  rintro A ⟨_,_,_,cost,cheap⟩
  obtain ⟨l,len,agree⟩ := cheap.support (List.finRange r)
  let pos (a : I) : Fin w := match ix a with
    | some i => ⟨i.val % w,Nat.mod_lt _ (by omega)⟩
    | none => ⟨0,by omega⟩
  have some' : ∃ j : Fin w, j ∉ l.map pos := by
    apply Classical.byContradiction
    intro no
    have sub : List.finRange w ⊆ l.map pos :=
      fun i _ => Classical.byContradiction fun h => no ⟨i,h⟩
    have h := (List.nodup_finRange w).length_le_of_subset sub
    rw [List.length_finRange,List.length_map] at h
    rw [List.length_finRange] at len
    omega
  obtain ⟨j,miss⟩ := some'
  have same (i : Fin r) (x : W) : A (toggle (addr i j) x) = A x := by
    have he (p : I) (hp : p ∈ l) : ix p ≠ some (addr i j) := by
      intro e
      have eq : pos p = j := Fin.ext (by simp [pos,e,addr,Nat.add_mul_mod_self_left,
        Nat.mod_eq_of_lt j.isLt])
      exact miss (List.mem_map.mpr ⟨p,hp,eq⟩)
    exact funext fun q => agree _ _ (fun p hp => stable _ x p (he p hp)) q (List.mem_finRange _)
  rw [Nat.one_mul]
  exact guess u A (fun x => parity w r (base x)) (fun i => toggle (addr i j))
    (fun i => inv (addr i j)) same
    (fun i x => funext fun a => by rw [change,parity_flip]; rfl)

theorem parity_raw {ys : List (Bits (w*r))} (data : Uniform ys) (wide : b.kTot + r < w) :
    Task.Hard ys (Within raw · b) (fun x y => y = parity w r x) 1 (2^r) := by
  refine parity_prohibited (w := w) (r := r) id FullHash.flip
    (Sum.elim some (fun _ => none)) (fun i => FullHash.twice i)
    (fun _ _ => rfl) ?_ data wide
  rintro i x (j|b) ne
  · have h : j ≠ i := by simpa using ne
    simp [raw,FullHash.flip,h]
  · rfl

set_option exponentiation.threshold 750 in
set_option maxRecDepth 4096 in
theorem threshold : 2^64 * 15^(699+1) ≤ 1 * 16^(699+1) := by decide

end Verity.Transfer
