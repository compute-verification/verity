module

public import security.Proofs.Protocols.SPOT

@[expose] public section

namespace Verity.Security
open SPOT.Table
variable {Pos R Block : Type}

/-- After seeing a, the prover may choose any relabelling of r that
    preserves its distribution. All children use the same relabelling. -/
theorem Coverage.permute_second {n : Block → Nat} {s : SPOT.SamplingDesign Pos R n}
    {first : List Pos} {second : List R} {condition : (Block → Bool) → Prop} {ε : ErrorRate}
    (coverage : Coverage s first second condition ε)
    (f : Pos → R → R) (law : ∀ a ∈ first, (second.map (f a)).Perm second) :
    Coverage {s with
      stageTwo := fun a r => s.stageTwo a (f a r)
      selected_parent := fun a r => s.selected_parent a (f a r)} first second condition ε := by
  refine ⟨coverage.1,coverage.2.1,?_⟩
  intro M lost bad forced
  refine Nat.le_trans (Nat.le_of_eq ?_) (coverage.2.2 M lost bad forced)
  unfold hits
  rw [List.countP_flatMap,List.countP_flatMap]
  apply congrArg List.sum
  apply List.map_congr_left
  intro a ha
  let p := fun r => Selected s (a,r) (fun b k => ¬bad a b k)
  have eq := (law a ha).countP_eq (fun r => @decide (p r) (Classical.propDecidable _))
  rw [List.countP_map] at eq
  simp only [Function.comp_apply,List.countP_map]
  exact eq

private theorem minimum (s : SPOT.Table Pos R Block) {a b}
    (hb : b ∈ s.stageOne a) (k : Fin (s.children b)) :
    minDetections s a ≤ s.second.countP (fun r => (s.perParent a r b).contains k) := by
  unfold minDetections
  cases h : (detectionCounts s a).min? with
  | none => exact Nat.zero_le _
  | some x =>
    apply (List.min?_eq_some_iff.mp h).2
    exact List.mem_flatMap.mpr
      ⟨b,hb,List.mem_map.mpr ⟨k,List.mem_finRange _,rfl⟩⟩

/-- Every lost position removes at least q(i) pairs. A shared prerequisite
    can remove pairs in multiple rows because the first challenges differ. -/
private theorem count_rows (positions : List Pos) (coins : List R) (q : Pos → Nat)
    (keep : Pos → Bool) (ok : Pos × R → Prop)
    (cost : ∀ a ∈ positions, keep a ≠ true → hits coins (fun r => ok (a,r)) + q a ≤ coins.length) :
    hits (positions.flatMap fun a => coins.map (Prod.mk a)) ok +
      ((positions.filter (fun a => !keep a)).map q).sum ≤ positions.length * coins.length := by
  induction positions with
  | nil => simp [hits]
  | cons i rest ih =>
    have tail := ih fun a h => cost a (List.mem_cons_of_mem _ h)
    have row : hits coins (fun r => ok (i,r)) ≤ coins.length := List.countP_le_length
    have split : hits ((i :: rest).flatMap fun a => coins.map (Prod.mk a)) ok =
        hits coins (fun r => ok (i,r)) + hits (rest.flatMap fun a => coins.map (Prod.mk a)) ok := by
      unfold hits
      rw [List.flatMap_cons,List.countP_append,List.countP_map]
      rfl
    rw [split,List.length_cons,Nat.succ_mul,List.filter_cons]
    by_cases kept : keep i = true
    · simp only [kept,Bool.not_true,Bool.false_eq_true,ite_false]
      omega
    · have charge := cost i (by simp) kept
      simp only [Bool.eq_false_iff.mpr kept,Bool.not_false,ite_true,List.map_cons,List.sum_cons]
      omega

/-- The first challenge may change which child is incorrect. Each
    affected row still rules out at least its minimum number of pairs. -/
private theorem count_detections (s : SPOT.Table Pos R Block) (M : Block → Bool)
    (q : Pos → Nat)
    (detect : ∀ a, ∀ b ∈ s.stageOne a, ∀ k : Fin (s.children b),
      q a ≤ s.second.countP fun r => (s.perParent a r b).contains k)
    (bad : Pos → (b : Block) → Fin (s.children b) → Prop)
    (forced : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k) :
    hits s.pairs (fun w => ∀ i ∈ s.selected w, ¬bad w.1 i.1 i.2) ≤
      s.first.length * s.second.length -
        ((s.first.filter (fun a => !(s.stageOne a).all fun b => !M b)).map q).sum := by
  classical
  let keep := fun i => (s.stageOne i).all fun b => !M b
  let ok := fun w : Pos × R => ∀ i ∈ s.selected w, ¬bad w.1 i.1 i.2
  have charge (a) (ha : a ∈ s.first) (outside : keep a ≠ true) :
      hits s.second (fun r => ok (a,r)) + q a ≤ s.second.length := by
    simp [keep] at outside
    obtain ⟨b,hb,mark⟩ := outside
    obtain ⟨k,hk⟩ := forced a ha b hb mark
    let seen := fun r => (s.perParent a r b).contains k
    have le : hits s.second (fun r => ok (a,r)) ≤ s.second.countP (fun r => decide (¬seen r = true)) := by
      apply List.countP_mono_left
      intro r _ yes
      have h := @of_decide_eq_true (ok (a,r)) (Classical.propDecidable _) yes
      exact decide_eq_true fun sel => (s.selected_iff (a,r) (fun b k => ¬bad a b k)).mp h
        b hb k (by simpa [seen] using sel) hk
    exact Nat.le_trans (Nat.add_le_add le (detect a b hb k))
      (Nat.le_of_eq (by rw [Nat.add_comm]; exact (List.length_eq_countP_add_countP seen).symm))
  have count := count_rows s.first s.second q keep ok charge
  exact Nat.le_sub_of_add_le count

theorem undetected_bound (s : SPOT.Table Pos R Block) (M : Block → Bool)
    (bad : Pos → (b : Block) → Fin (s.children b) → Prop)
    (forced : ∀ a ∈ s.first, ∀ b ∈ s.stageOne a, M b = true → ∃ k, bad a b k) :
    hits s.pairs (fun w => ∀ i ∈ s.selected w, ¬bad w.1 i.1 i.2) ≤ s.undetected M :=
  count_detections s M s.minDetections (fun _ _ hb => minimum s hb) bad forced

/-- The lower bound q can be proved for a whole family without
    enumerating any private design's detection counts. -/
theorem Coverage.of_lower_bound (s : SPOT.Table Pos R Block) (condition : (Block → Bool) → Prop)
    (ε : ErrorRate) (valid : ε.valid = true) (positive : 0 < s.first.length * s.second.length)
    (q : Pos → Nat)
    (detect : ∀ a, ∀ b ∈ s.stageOne a, ∀ k : Fin (s.children b),
      q a ≤ s.second.countP fun r => (s.perParent a r b).contains k)
    (bound : ∀ M, condition M → s.first.length * s.second.length -
        ((s.first.filter (fun a => !(s.stageOne a).all fun b => !M b)).map q).sum ≤
        ε.allowance (s.first.length * s.second.length)) :
    Coverage s.design s.first s.second condition ε := by
  have size : s.pairs.length = s.first.length * s.second.length := by
    unfold SPOT.Table.pairs
    induction s.first with
    | nil => simp
    | cons a l ih => simp [ih,Nat.succ_mul,Nat.add_comm]
  refine ⟨valid,size.symm ▸ positive,?_⟩
  intro M h bad forced
  rw [show (s.first.flatMap fun a => s.second.map (Prod.mk a)).length = _ from size]
  exact Nat.le_trans (count_detections s M q detect bad forced) (bound M h)

theorem Coverage.of_counts (s : SPOT.Table Pos R Block) (condition : (Block → Bool) → Prop)
    (ε : ErrorRate) (valid : ε.valid = true) (positive : 0 < s.first.length * s.second.length)
    (bound : ∀ M, condition M → s.undetected M ≤ ε.allowance (s.first.length * s.second.length)) :
    Coverage s.design s.first s.second condition ε :=
  Coverage.of_lower_bound s condition ε valid positive s.minDetections (fun _ _ hb => minimum s hb) bound

end Verity.Security

namespace Verity.Accounting
open Security

variable {H R C B I : Type}

/-- Every count includes every continuation, including refusals and aborts. -/
def atMost (histories : List H) (coins : List R) (n : Nat) (event : H × R → Prop) :=
  hits (histories.flatMap fun h => coins.map (Prod.mk h)) event ≤ n

/-- Conditional soundness for one period. Timing or binding failures can
    invalidate the fixed set. Child proof errors can hide a sampled error.
    The physical premise must connect a correct declaration and successful
    checks to the actual computation, except on the charged event.
    No independence between failures is needed. -/
theorem sampling_sound (histories : List H) (coins : List R)
    (sample : H × R → I → B) (k : Nat)
    (rate : ∀ h (bad : B → Prop), (∃ b, bad b) →
      hits coins (fun r => ∀ j, ¬bad (sample (h,r) j)) ≤ k)
    (one : H × R → Prop) (actual : H × R → C) (prohibited : C → Prop)
    (M : H × R → B → Prop) (late child physical : H × R → Prop) (δ₁ δ₂ δ₃ : Nat)
    (early : ∀ u v, ¬late u → ¬late v → u.1 = v.1 → M u = M v)
    (checked : ∀ w, one w → ¬late w → ¬child w → ∀ j, ¬M w (sample w j))
    (safe : ∀ w, one w → ¬late w → ¬child w → ¬physical w →
      (∀ b, ¬M w b) → ¬prohibited (actual w))
    (hlate : atMost histories coins δ₁ late)
    (hchild : atMost histories coins δ₂ child)
    (hphysical : atMost histories coins δ₃ physical) :
    Sound one actual prohibited (atMost histories coins (histories.length * k + δ₁ + δ₂ + δ₃)) := by
  -- Extend the fixed set from timely, bound runs to all histories.
  have fixed : (fun w : {w // ¬late w} => w.val.1) ⟶[∞,0] (fun w => M w.val) :=
    fun u v => early u.val v.val u.property v.property
  obtain ⟨bad,agree⟩ := fixed.factor
  have same (w) (ok : ¬late w) : M w = bad w.1 := agree ⟨w,ok⟩
  let pass := fun w => one w ∧ ¬late w ∧ ¬child w
  have bound := sampling histories coins (fun w => bad w.1) pass sample k
    (fun _ _ eq => congrArg bad eq)
    (fun w ok => by simpa only [same w ok.2.1] using checked w ok.1 ok.2.1 ok.2.2) rate
  have failures : atMost histories coins (δ₁ + (δ₂ + δ₃))
      (fun w => late w ∨ child w ∨ physical w) :=
    Nat.le_trans (hits.split _ (fun _ h => h)) (Nat.add_le_add hlate
      (Nat.le_trans (hits.split _ (fun _ h => h)) (Nat.add_le_add hchild hphysical)))
  unfold Sound atMost
  rw [Nat.add_assoc _ _ δ₃, Nat.add_assoc]
  refine Nat.le_trans (hits.split _ ?_) (Nat.add_le_add bound failures)
  intro w ok
  by_cases fail : late w ∨ child w ∨ physical w
  · exact .inr fail
  simp only [not_or] at fail
  obtain ⟨l,c,p⟩ := fail
  refine .inl ⟨⟨ok.1,l,c⟩,?_⟩
  change ∃ b, bad w.1 b
  rw [← same w l]
  exact Classical.byContradiction fun none =>
    safe w ok.1 l c p (fun b hb => none ⟨b,hb⟩) ok.2

end Verity.Accounting
