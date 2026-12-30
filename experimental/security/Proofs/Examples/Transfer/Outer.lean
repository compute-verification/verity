module

public import security.Proofs.Transfer.Sources
public import security.Proofs.Examples.Transfer.Product

/-! Unsalted example. Random data consist of two m-bit vectors in
each tile plus n additional bits. The trace has one NAND for each
pair of a row and a column bit in the same tile. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.Outer
open Verity FullHash Classical
variable {t m n : Nat}

abbrev Cell (m : Nat) := Bool × Fin m
abbrev Addr (t m : Nat) := Fin t × Fin m × Fin m
abbrev Draw (t m n : Nat) := Bits n × (Fin t → Cell m → Bool)
abbrev Input (t m n : Nat) := (Fin n ⊕ Bool) ⊕ (Fin t × Cell m)

def X (w : Draw t m n) : Input t m n → Bool := Sum.elim (raw w.1) fun p => w.2 p.1 p.2
def T (w : Draw t m n) (a : Addr t m) :=
  nand (w.2 a.1 (false,a.2.1)) (w.2 a.1 (true,a.2.2))

-- Use the first two of the four probe bits. This gives a conservative bound.
def change (i : Fin t) (j : Fin m × Fin m) (p : Probe) (w : Draw t m n) : Draw t m n :=
  (w.1, fun k b => w.2 k b ^^
    (if k = i then if b = (false,j.1) then p.1 else if b = (true,j.2) then p.2.1 else false
     else false))

theorem twice (i : Fin t) (j : Fin m × Fin m) (p : Probe) (w : Draw t m n) :
    change i j p (change i j p w) = w := by
  refine Prod.ext rfl ?_
  funext k b
  simp [change]

def Tests (A : Draw t m n → Prop) (l : List (Fin t)) :=
  ∀ i ∈ l, ∀ j, ∃ w, ∀ p, ∃ s, A s ∧
    ∀ k ∈ l, (w.1, (change i j p w).2 k) = (s.1, s.2 k)

variable {l : List (Fin t)} {A : Draw t m n → Prop}

/-- Each surviving product can vary by changing either one of its
two operands alone, with the other held high. -/
theorem vary (tests : Tests A l) (i : Fin t) (live : i ∈ l) (j k : Fin m) (side : Bool) :
    ∃ w s, A w ∧ A s ∧ T w (i,j,k) ≠ T s (i,j,k) ∧ w.1 = s.1 ∧
      ∀ u ∈ l, ∀ b, (u,b) ≠ (i,side,if side then k else j) → w.2 u b = s.2 u b := by
  obtain ⟨r,h⟩ := tests i live (j,k)
  let p (v : Bool) : Probe := (r.2 i (false,j) ^^ (side || v),
    r.2 i (true,k) ^^ (!side || v),false,false)
  obtain ⟨w,hw,ew⟩ := h (p true)
  obtain ⟨s,hs,es⟩ := h (p false)
  refine ⟨w,s,hw,hs,?_,(congrArg Prod.fst (ew i live)).symm.trans
    (congrArg Prod.fst (es i live)),?_⟩
  · unfold T
    simp only [← (Prod.mk.inj (ew i live)).2,← (Prod.mk.inj (es i live)).2]
    cases side <;> simp [change,p,nand]
  · intro u hu b ne
    rw [← (Prod.mk.inj (ew u hu)).2,← (Prod.mk.inj (es u hu)).2]
    by_cases e : u = i
    · subst u
      cases side <;> simp at ne <;> simp [change,p,ne]
    · simp [change,e]

theorem different (tests : Tests A l) {a b : Addr t m} (ha : a.1 ∈ l) (hb : b.1 ∈ l)
    (same : ∀ w, A w → T w a = T w b) : a = b := by
  obtain ⟨i,j,k⟩ := a
  obtain ⟨u,v,z⟩ := b
  have eq (side : Bool) : (u,if side then z else v) = (i,if side then k else j) := by
    apply Classical.byContradiction
    intro fail
    obtain ⟨w,s,hw,hs,ne,_,agree⟩ := vary tests i ha j k side
    apply ne
    rw [same w hw,same s hs]
    unfold T
    simp only
    rw [agree u hb (false,v) (by cases side <;> simp at fail ⊢ <;> assumption),
      agree u hb (true,z) (by cases side <;> simp at fail ⊢ <;> assumption)]
  have e := eq false
  have f := eq true
  simp at e f
  simp [e.1,e.2,f.2]

theorem primary (tests : Tests A l) {a : Addr t m} (ha : a.1 ∈ l) (b : Input t m n)
    (same : ∀ w, A w → T w a = X w b) : ∃ i, i ∉ l ∧ ∃ cell, b = .inr (i,cell) := by
  obtain ⟨i,j,k⟩ := a
  rcases b with q|⟨u,side,v⟩
  · obtain ⟨w,s,hw,hs,ne,eq,_⟩ := vary tests i ha j k false
    exact False.elim (ne (by rw [same w hw,same s hs]; simp [X,eq]))
  · by_cases hu : u ∈ l
    · obtain ⟨w,s,hw,hs,ne,_,agree⟩ := vary tests i ha j k (!side)
      apply False.elim
      apply ne
      rw [same w hw,same s hs]
      exact agree u hu (side,v) (by cases side <;> simp)
    · exact ⟨u,hu,(side,v),rfl⟩

theorem outer_separated {xs : List (Draw t m n)} (u : Uniform xs) (d : Nat) :
    SourceBound xs X T (t*(m*m) - d*(m*m+2*m)) (15^(d+1)) (16^(d+1)) := by
  apply SourceBound.of_wiring
  intro r small wiring
  let A := possible X T wiring
  apply Nat.le_of_not_lt
  intro high
  obtain ⟨l,nd,len,tests⟩ := batch probes num_probes probes_all change
    (fun i j p => u.perm _ (twice i j p)) (fun i w => (w.1, w.2 i))
    (fun i j p w k ne => Prod.ext rfl (funext fun b => by simp [change,ne]))
    A (d+1) (List.finRange t) (List.nodup_finRange _) _ (fun w hw => ⟨w,hw,fun _ _ => rfl⟩) high
  have ok : Tests A l := tests
  let lost := (List.finRange t).filter fun i => decide (i ∉ l)
  have count : lost.length + l.length ≤ t := by
    have uniq : (lost ++ l).Nodup := by
      apply List.nodup_append.mpr
      refine ⟨(List.nodup_finRange _).filter _,nd,?_⟩
      intro i hi j hj e
      exact (of_decide_eq_true (List.mem_filter.mp hi).2) (e.symm ▸ hj)
    simpa using uniq.length_le_of_subset (l₂ := List.finRange t) (fun _ _ => List.mem_finRange _)
  let names := pairs l (pairs (List.finRange m) (List.finRange m))
  let ports : List (Input t m n ⊕ Fin r) := (List.finRange r).map Sum.inr ++
    (pairs lost (pairs bits (List.finRange m))).map (Sum.inl ∘ Sum.inr)
  have live {a : Addr t m} (ha : a ∈ names) : a.1 ∈ l := (pairs_mem.mp ha).1
  have uniq : (names.map wiring).Nodup := by
    have base : names.Nodup :=
      pairs_unique nd (pairs_unique (List.nodup_finRange _) (List.nodup_finRange _))
    apply List.pairwise_map.mpr
    refine base.imp_of_mem ?_
    intro a b ha hb ne eq
    apply ne
    apply different ok (live ha) (live hb)
    intro w hw
    obtain ⟨_,e⟩ := hw
    rw [← e]
    simp [eq]
  have subset : names.map wiring ⊆ ports := by
    intro p hp
    obtain ⟨a,ha,rfl⟩ := List.mem_map.mp hp
    cases e : wiring a with
    | inr z => exact List.mem_append_left _ (List.mem_map_of_mem (List.mem_finRange _))
    | inl q =>
      obtain ⟨i,hi,⟨side,j⟩,rfl⟩ := primary ok (live ha) q (by
        intro w hw
        obtain ⟨_,eq⟩ := hw
        rw [← eq]
        simp [e])
      have h : (i,side,j) ∈ pairs lost (pairs bits (List.finRange m)) := by
        cases side <;> simp [lost,hi,bits]
      exact List.mem_append_right _ (List.mem_map_of_mem (f := Sum.inl ∘ Sum.inr) h)
  have cnt := uniq.length_le_of_subset subset
  simp only [names,ports,List.length_map,List.length_append,pairs_length,
    List.length_finRange,show bits.length = 2 by decide] at cnt
  rw [List.length_finRange] at len
  have a := Nat.mul_le_mul_right (m*m) (show t ≤ l.length + d by omega)
  have b := Nat.mul_le_mul_right (2*m) (show lost.length ≤ d by omega)
  rw [Nat.add_mul] at a
  rw [Nat.mul_add] at small
  omega

end Verity.Transfer.Outer
