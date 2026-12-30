module

public import security.Proofs.Transfer.Literals
public import security.Proofs.Transfer.Cover
public import security.Proofs.Protocols.Subset

/-! No regularity assumption on task inputs. At a fixed challenge the
    computed trace depends on the task only through the positions where
    a zero task bit enters a NAND. Ordinary gate hardness limits how many
    such positions a successful task input can have. -/

@[expose] public section
set_option autoImplicit false
namespace Verity.Transfer.FixedGates
open Verity Program Classical InputComplexity SPOT

variable {V I A R J : Type} {C : CircuitDescription BitOp}
  {u : A → V → Bool} {coins : R → I → Bool}
  {feed : C.Gate → (V ⊕ Bool) ⊕ I}

/-- A gate receiving a zero directly from the task input.
    Count gates once, even if both sources are task bits. -/
def blocked (C : CircuitDescription BitOp) (feed : C.Gate → (V ⊕ Bool) ⊕ I)
    (u : A → V → Bool) (x : A) (i : C.Gate) :=
  ∃ p ∈ C.sources i, C.computed p = false ∧
    ∃ v, feed p = .inl (.inl v) ∧ u x v = false

theorem blocked_value {x : A} {i : C.Gate} (b : blocked C feed u x i) (r : R) :
    trace C feed (inputs u coins) (x,r) i = true := by
  obtain ⟨p,hp,raw,v,port,off⟩ := b
  have low : trace C feed (inputs u coins) (x,r) p = false :=
    (C.evaluate_input BitOp.eval _ p raw).trans (by simp [inputs,data,port,off])
  exact Bool.eq_true_of_ne_false (fun h => nand_separation h low hp)

/-- The complete set of blocked positions determines all computed gates
    at every challenge. No assumptions on how the task is represented. -/
theorem determined {x y : A}
    (same : ∀ i ∈ C.computedGates, blocked C feed u x i ↔ blocked C feed u y i)
    (r : R) (i : C.Gate) (hi : i ∈ C.computedGates) :
    trace C feed (inputs u coins) (x,r) i = trace C feed (inputs u coins) (y,r) i := by
  induction i using (measure (fun p : C.Gate => p.val)).wf.induction with
  | h i ih =>
    by_cases b : blocked C feed u x i
    · rw [blocked_value b,blocked_value ((same i hi).mp b)]
    have c := mt (same i hi).mpr b
    unfold trace
    rw [CircuitDescription.evaluate,CircuitDescription.evaluate]
    cases e : C.gate i with
    | input =>
      have h := (List.mem_filter.mp hi).2
      simp [CircuitDescription.computed,e] at h
    | apply op args =>
      apply congrArg (BitOp.eval op)
      funext j
      let p : C.Gate := (args j).castLE (Nat.le_of_lt i.isLt)
      have edge : p ∈ C.sources i := by
        rw [CircuitDescription.sources,e]
        exact List.mem_ofFn.mpr ⟨j,rfl⟩
      cases h : C.computed p with
      | true => exact ih p (args j).isLt (List.mem_filter.mpr ⟨List.mem_finRange _,h⟩)
      | false =>
        change trace C feed (inputs u coins) (x,r) p = trace C feed (inputs u coins) (y,r) p
        rw [trace,trace,C.evaluate_input _ _ _ h,C.evaluate_input _ _ _ h]
        simp only [Function.comp_apply]
        rcases port : feed p with (v|b')|a
        · have on (z) (no : ¬blocked C feed u z i) : u z v = true :=
            Bool.eq_true_of_ne_false (fun off => no ⟨p,edge,h,v,port,off⟩)
          exact (on x b).trans (on y c).symm
        · rfl
        · rfl

variable {num den L s : Nat} {rs : List R} {xs : List A}
  {check : A → R → (J → Bool) → Prop}

theorem few_blocked [Nonempty R] (x : A)
    (hard : Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) num den)
    (pin : J → C.Gate)
    (often : num * rs.length < den * hits rs
      (fun r => check x r (trace C feed (inputs u coins) (x,r) ∘ pin)))
    (room : C.computedGates.length ≤ L+s) :
    hits C.computedGates (blocked C feed u x) ≤ s := by
  apply Nat.le_trans _ (few x hard pin often room)
  apply hits.mono
  intro i b r z
  rw [blocked_value b,blocked_value b]

theorem positions (gs : List C.Gate) (x : A) :
    (gs.filter (fun i => @decide (blocked C feed u x i) (propDecidable _))) ∈
      subsets (hits gs (blocked C feed u x)) gs := by
  induction gs with
  | nil => simp [hits,subsets]
  | cons g l ih =>
    simp only [hits,List.countP_cons,decide_eq_true_eq,List.filter_cons] at ih ⊢
    by_cases e : blocked C feed u x g
    · simp only [e,ite_true,subsets,List.mem_append]
      exact .inl (List.mem_map_of_mem ih)
    · simp only [e,ite_false,Nat.add_zero]
      cases h : l.countP (fun i => decide (blocked C feed u x i)) with
      | zero => rw [h] at ih; simpa [subsets] using ih
      | succ n =>
        rw [h] at ih
        exact List.mem_append_right _ ih

variable {P O : Type} {δ scale m : Nat} {b : Cost}
    {Q : A → (O → Bool) → Prop}

/-- Count the choice of comparison separately from its cost. The
    probability of a pass on inputs without a comparison is bounded
    once. Only the private task term pays for choosing a comparison. -/
theorem by_cases_of_input {E : A × R → Prop} {out : A × R → O → Bool}
    (labels : List P) (part : P → A → Prop)
    (coverage : ∀ x, num * rs.length < den * hits rs (fun r => E (x,r)) →
      m ≤ hits labels (fun p => part p x))
    (cheap : ∀ p ∈ labels, ∀ r, CommOn (data u) b (part p) (fun x => out (x,r)))
    (ban : Task.Hard xs (Comm (data u) · b) Q δ scale) :
    Task.Joint (pairs xs rs) Prod.fst E out Q
      (num*(m*scale) + labels.length*δ*den) (den*(m*scale)) := by
  let good x := num * rs.length < den * hits rs (fun r => E (x,r))
  let weak (w : A × R) := E w ∧ ¬good w.1
  let win (w : A × R) := good w.1 ∧ Q w.1 (out w)
  have occasional : den * hits (pairs xs rs) weak ≤ num*(pairs xs rs).length := by
    have bound := bound_rows xs rs weak (fun _ => True) den (num*rs.length) (by
      intro x _
      by_cases h : good x
      · simp [weak,h,hits]
      have low : den*hits rs (fun r => E (x,r)) ≤ num*rs.length := Nat.le_of_not_gt h
      simpa [weak,h] using low)
    simpa [hits,Nat.mul_left_comm] using bound
  have often : (m*scale) * hits (pairs xs rs) win ≤ labels.length*δ*(pairs xs rs).length := by
    rw [Nat.mul_assoc labels.length]
    apply count_by_cover labels win (fun p w => part p w.1 ∧ Q w.1 (out w))
    · intro w h
      exact Nat.le_trans (coverage w.1 h.1) (hits.mono _ (fun i yes => ⟨yes,h.2⟩))
    intro p hp
    rw [swap xs rs]
    have cost := bound_rows rs xs (fun w => part p w.2 ∧ Q w.2 (out w.swap)) (fun _ => True)
      scale (δ*xs.length) (by intro r _; rw [ite_true]; exact (cheap p hp r).bound ban)
    simpa [hits,Nat.mul_comm,Nat.mul_left_comm,Nat.mul_assoc] using cost
  refine add_errors ?_ occasional often
  apply hits.split
  intro w h
  exact if a : good w.1 then .inr ⟨a,h.2⟩ else .inl ⟨h.1,a⟩

/-- Number of sets of at most s positions among n gates. -/
def locations (n s : Nat) := ((List.range (s+1)).map (choose n)).sum

/-- Compare against circuits which can only return primary inputs or
    literals. No restriction on the distribution of the task inputs. -/
theorem zero_budget [Nonempty R]
    (hard : ∀ x, Task.Hard rs (fun y => ∃ g < L, (fun r => inputs u coins (x,r))
      ⟶[BitOp.eval,fun _ => True,g] y) (check x) num den)
    (pin : J → C.Gate) (read : O → C.Gate)
    (room : C.computedGates.length ≤ L+s)
    (ban : Task.Hard xs (Comm (data u) · ⟨0,0,0,0⟩) Q δ scale) :
    Task.Joint (pairs xs rs) Prod.fst
      (fun w => check w.1 w.2 (trace C feed (inputs u coins) w ∘ pin))
      (fun w => trace C feed (inputs u coins) w ∘ read) Q
      (num*scale + locations C.computedGates.length s*δ*den) (den*scale) := by
  let labels := (List.range (s+1)).flatMap fun i => subsets i C.computedGates
  let part (l : List C.Gate) (x) := ∀ i ∈ C.computedGates, blocked C feed u x i ↔ i ∈ l
  have size : labels.length = locations C.computedGates.length s := by
    simp [labels,List.length_flatMap,locations,subsets_length]
  rw [← size,← Nat.one_mul scale]
  refine by_cases_of_input (m := 1) labels part ?_ ?_ ban
  · intro x high
    have bound := few_blocked (check := check) (feed := feed) x (hard x) pin high room
    have covered : (C.computedGates.filter fun i => @decide (blocked C feed u x i) (propDecidable _)) ∈ labels :=
      List.mem_flatMap.mpr ⟨_, List.mem_range.mpr (Nat.lt_succ_of_le bound),
      positions (feed := feed) (u := u) C.computedGates x⟩
    apply hits_of_witness (show _ ∈ labels from covered)
    exact fun i hi => by simp [hi]
  · intro l _ r
    refine (literals (C := C) (u := u) (coins := coins) feed r (part l) ?_).select read
    intro x y hx hy
    exact determined (fun i hi => (hx i hi).trans (hy i hi).symm) r

end Verity.Transfer.FixedGates
