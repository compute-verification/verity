import security.Proofs.Protocols.Commitment
import verity.circuits.Evaluation
import security.Proofs.Accounting.Tradeoff
import security.Proofs.Examples.Pebbling

/-! One remote bit x and two local salts a,b. The chip must supply
    x, x XOR a and x XOR b. Keep the same wires on all eight inputs. -/
set_option autoImplicit false
namespace Verity.Example.SharedWork
open Binary

private def salts (w : Bits 3) : Bits 2 := fun i => w i.succ
private def target (w : Bits 3) : Bits 3 := fun j => if j.val = 0 then w 0 else w 0 ^^ w j

private theorem notSalt : ∀ j : Fin 3, ∀ i : Fin 2,
    salts (fun k => k == 0) i ≠ target (fun k => k == 0) j := by decide

theorem price {w r : Nat} (run : salts ⟶[eval, (fun _ => True), w, r] target) :
    3 ≤ w + r := by
  refine Complexity.distinct ([0,1,2] : List (Fin 3)) ?_ ?_ run
  · simp [DistinctOn,List.pairwise_cons]
    exact ⟨⟨⟨fun i => i == 1,by decide⟩,⟨fun i => i == 2,by decide⟩⟩,
      ⟨fun i => i == 1,by decide⟩⟩
  · intro j _ h
    obtain ⟨i,eq⟩ := h
    exact notSalt j i (eq _ trivial)

/-- One bit suffices if processing is free. In particular, the
    two-bit lower bound at one gate cannot be an information bound. -/
theorem information : PoUB.Requires salts (fun w (_ : Fin 1) => w 0) target 1 := by
  constructor
  · intro u v eq
    obtain ⟨a,x⟩ := Prod.mk.inj eq
    have same : u = v := by
      funext i
      cases i using Fin.cases with
      | zero => exact congrFun x 0
      | succ j => exact congrFun a j
    rw [same]
  · intro k summary enough
    cases k with
    | succ _ => omega
    | zero =>
      let u : Bits 3 := fun _ => false
      let v : Bits 3 := fun i => i == 0
      have same : salts u = salts v := by funext j; revert j; decide
      have bad := enough (u := u) (v := v) (Prod.ext same (funext fun i => Fin.elim0 i))
      exact Bool.false_ne_true (congrFun bad 0) |>.elim

/-- Even if the receipt and local inputs fix the whole tuple, locating
    the receipt alone cannot justify charging for all three wires. -/
theorem receipt :
    let tag := fun (w : Bits 3) (_ : Fin 1) => target w 1
    ((fun w => (salts w,tag w)) ⟶[∞,0] target) ∧
    (salts ⟶[eval, (fun _ => True), 0, 1] tag) ∧
    (salts ↛[eval, (fun _ => True), 1, 1] target) := by
  intro tag
  refine ⟨?_,Complexity.raw eval _ _ _ _,fun run => (by decide : ¬ 3 ≤ 1+1) (price run)⟩
  intro u v h
  obtain ⟨a,x⟩ := Prod.mk.inj h
  have same : u = v := by
    funext i
    cases i using Fin.cases with
    | zero =>
      have eq : (u 0 ^^ u 1) = (v 0 ^^ v 1) := congrFun x 0
      rw [show u 1 = v 1 from congrFun a 0] at eq
      cases h : v 1 <;> simp [h] at eq <;> exact eq
    | succ j => exact congrFun a j
  rw [same]

/-- Count only those delivery positions that can depend on the salts.
    Any amount of traffic fixed by x alone leaves this bound unchanged. -/
theorem salted_work {n k : Nat} (R : Bits 3 → Bits n) (responsive : List (Fin n))
    (early : ∀ i, i ∉ responsive → (fun w : Bits 3 => w 0) ⟶[∞,0] (fun w => R w i))
    (run : (fun w => Sum.elim (salts w) (R w)) ⟶[eval, (fun _ => True), k] target) :
    2 ≤ k + responsive.length := by
  have sep : DistinctOn (fun _ => True) target [1,2] := by
    simp [DistinctOn,List.pairwise_cons]
    exact ⟨fun i => i == 1,by decide⟩
  have bound := run.lower_except _ sep (responsive.map (Sum.inr : Fin n → Fin 2 ⊕ Fin n)) (by
    intro j hj i eq
    cases i with
    | inl a => exact (notSalt j a (eq (fun k => k == 0) trivial)).elim
    | inr a =>
      by_cases ha : a ∈ responsive
      · exact List.mem_map_of_mem ha
      let u : Bits 3 := fun _ => false
      let v : Bits 3 := fun k => k != 0
      have same : R u a = R v a := early a ha (u := u) (v := v) rfl
      have bad : target u j = target v j :=
        (eq u trivial).symm.trans (same.trans (eq v trivial))
      simp only [List.mem_cons,List.not_mem_nil,or_false] at hj
      rcases hj with rfl | rfl <;> contradiction)
  simpa using bound

private theorem localInputs (cache : Bool) :
    ∀ g, g ∈ (schedule cache).resident chip 1 ∨ placement.supplied chip ⟨1,3⟩ g →
      ∃ i, ∀ w, True → salts w i = actual w g := by
  intro g h
  have empty : (schedule cache).resident chip 1 = [] := by
    simp [Pebbling.resident,schedule,chip]
  rw [empty] at h
  have localInput := h.resolve_left (by simp)
  have two : ∀ g, placement.supplied chip ⟨1,3⟩ g → g.val = 1 ∨ g.val = 3 := by
    intro i hi
    have prop : ∀ g : Fin 5, chip (placement.device g) ∧ source.computed g = false →
        g.val = 1 ∨ g.val = 3 := by
      intro g
      match g with
      | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => unfold chip; decide +revert
    exact prop i ⟨hi.2.1,hi.2.2.2⟩
  rcases two g localInput with one | three
  · rw [show g = (1 : Fin 5) from Fin.ext one]
    exact ⟨0,fun w _ => (source.evaluate_input eval (delivered w) (1 : Fin 5) (by decide)).symm⟩
  · rw [show g = (3 : Fin 5) from Fin.ext three]
    exact ⟨1,fun w _ => (source.evaluate_input eval (delivered w) (3 : Fin 5) (by decide)).symm⟩

/-- Use the two XORs as toy receipts. They demonstrate the input and
    output relation only. Both read the same bit from memory. -/
private def tags (w : Bits 3) : Bits 2 := fun i => target w i.succ
private def src (i : Fin 3) : Option source.Gate :=
  some (if i.val = 0 then (0 : Fin 5) else if i.val = 1 then (1 : Fin 5) else (3 : Fin 5))
private def out (i : Fin 2) : source.Gate := if i.val = 0 then (2 : Fin 5) else (4 : Fin 5)

private theorem produced (w : Bits 3) :
    Commitment.Produced source (placement.block chip ⟨1,3⟩) src out tags (actual w) w (tags w) := by
  refine ⟨?_,?_,?_,rfl⟩
  · intro i g h
    match i with
    | ⟨0,_⟩ =>
      cases Option.some.inj h
      exact (placement.boundary_reads chip ⟨1,3⟩ _).mpr
        ⟨by intro h; exact Bool.false_ne_true h.1,crossing.1.1⟩
    | ⟨1,_⟩ | ⟨2,_⟩ =>
      cases Option.some.inj h
      apply (placement.boundary_reads chip ⟨1,3⟩ _).mpr
      exact ⟨by intro h; exact Bool.false_ne_true h.1, by first | exact crossing.2.1.1 | exact crossing.2.2.1.1⟩
  · intro i
    rw [values]
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => rfl
  · intro i
    rw [values]
    match i with
    | ⟨0,_⟩ | ⟨1,_⟩ => exact ⟨by unfold out Placement.block chip; decide +revert,rfl⟩

private theorem located : Matches (fun _ => True) actual target
    (fun g => placement.block chip ⟨1,3⟩ g ∨ source.enters (placement.block chip ⟨1,3⟩) g)
    (fun _ => True) := by
  have all := Commitment.correspondence (E := fun _ => True) (x := id)
    ⟨fun _ => false,trivial⟩ (fun w _ => produced w)
  let pick : Fin 3 → Fin 3 ⊕ Fin 2 := Fin.cases (.inl 0) Sum.inr
  exact all.project pick (fun _ _ => trivial) (by
    intro i _ w _
    cases i using Fin.cases <;> rfl)

/-- Apply the bound on the placed two-period circuit with and without caching. -/
theorem physical (cache : Bool) :
    let cost := source.work (placement.block chip ⟨1,3⟩)
      (fun g => if source.computed g then 1 else 0)
    3 ≤ cost + (schedule cache).delivered chip ⟨1,3⟩ ∧ 2 ≤ cost := by
  intro cost
  let R := fun w => Pebbling.contents ((schedule cache).delivered chip ⟨1,3⟩)
    ((schedule cache).received chip ⟨1,3⟩) (actual w)
  have early : (fun w : Bits 3 => w 0) ⟶[∞,0] R := by
    intro u v eq
    change u 0 = v 0 at eq
    have same : actual u (0 : Fin 5) = actual v (0 : Fin 5) := by
      rw [values,values]
      exact eq
    funext i
    unfold R Pebbling.contents
    let reads := (schedule cache).received chip ⟨1,3⟩
    have hi : i.val < reads.length := i.isLt
    rw [List.getElem?_eq_getElem hi,only_remote cache _ (List.getElem_mem hi)]
    exact same
  have run := (schedule cache).receiver chip ⟨1,3⟩ (legal cache) delivered
    (eval := @eval) (A := salts) (localInputs cache) located
  exact ⟨price ⟨R,run⟩,salted_work R [] (fun i _ _ _ eq => congrFun (early eq) i) run⟩

/-- Deliver x and the first d XORs. The remaining gates regenerate
    the other answers. This prices only work on the receiving chip. -/
theorem attainable (d : Fin 3) :
    ∃ R : Bits 3 → Bits (d.val+1), (fun w => Sum.elim (salts w) (R w)) ⟶[eval, (fun _ => True), (2-d.val)] target := by
  have casesD : d = 0 ∨ d = 1 ∨ d = 2 := by revert d; decide
  let c : CircuitDescription Op := { source with
    gate := fun g => if g.val ≤ 2*d.val then .input else source.gate g }
  let R := fun (w : Bits 3) (i : Fin (d.val+1)) => target w ⟨i.val,by omega⟩
  let feed : Fin 5 → Fin 2 ⊕ Fin (d.val+1) := fun g =>
    if g.val = 1 then .inl 0 else if g.val = 3 then .inl 1 else
      if h : g.val / 2 < d.val+1 then .inr ⟨g.val/2,h⟩ else .inr 0
  let read := fun (i : Fin 3) => (⟨2*i.val,by omega⟩ : Fin 5)
  refine ⟨R,c,?_,feed,read,?_⟩
  · rcases casesD with rfl | rfl | rfl <;> decide +revert
  intro w _
  let y : c.Trace := fun g => if g.val = 2 then xor (w 0) (w 1) else
    if g.val = 4 then xor (w 0) (w 2) else delivered w g
  have valid : ∀ g, c.correctAt eval y g := by
    intro g
    change Fin source.size at g
    rcases casesD with rfl | rfl | rfl <;>
      match g with
      | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => first | trivial | rfl
  have inputs : ∀ g, c.computed g = false → (Sum.elim (salts w) (R w) ∘ feed) g = y g := by
    intro g h
    change Fin source.size at g
    rcases casesD with rfl | rfl | rfl <;>
      match g with
      | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ | ⟨3,_⟩ | ⟨4,_⟩ => first | contradiction | with_unfolding_all rfl
  refine Eq.trans (congrArg (fun r => r ∘ read) (c.evaluate_eq eval _ y valid inputs)) ?_
  funext i
  match i with
  | ⟨0,_⟩ | ⟨1,_⟩ | ⟨2,_⟩ => rfl

/-- Excluding one pair has two sharp consequences. Neither side alone
    is forced. Both other pairs have explicit reconstruction circuits. -/
theorem alternatives :
    (∀ w r, (salts ⟶[eval, (fun _ => True), w, r] target) →
      (r ≤ 1 → 2 ≤ w) ∧ (w ≤ 1 → 2 ≤ r)) ∧
    (salts ⟶[eval, (fun _ => True), 2, 1] target) ∧
    (salts ⟶[eval, (fun _ => True), 1, 2] target) := by
  have hard := receipt.2.2
  exact ⟨fun _ _ run => ⟨PoUW.work run hard,PoUB.traffic run hard⟩,
    attainable 0,attainable 1⟩

/-- The exact joint price across all eight inputs. More than two
    receiver gates cannot save the last bit. -/
theorem frontier (c : Nat) :
    Complexity.K eval (fun _ => True) salts target c = max 1 (3-c) := by
  let k := Complexity.K eval (fun _ => True) salts target c
  have decoder : salts ⟶[eval, (fun _ => True), c, k] target :=
    (Complexity.K_le eval _).mp (Nat.le_refl _)
  have lower := price decoder
  have nonzero := information.at_every_budget decoder
  let d : Fin 3 := ⟨2-c,by omega⟩
  have upper : k ≤ d.val + 1 := (Complexity.K_le eval _).mpr
    (Complexity.relax eval _ (X := salts) (Y := target) (k := d.val+1)
      (c := 2-d.val) (attainable d) (by dsimp [d]; omega) (Nat.le_refl _))
  change k = _
  dsimp [d] at upper
  omega

/-- Both schedules fit the model with one operation per tick and one
    bit per tick on the sole incoming link. -/
theorem feasible (cache : Bool) :
    (schedule cache).feasible (fun _ => 1) (fun _ => 1) rate ∧
    Mediated chip rate .memory .chip := by
  classical
  refine ⟨⟨legal cache,fits_one cache,?_⟩,by change Device.memory ≠ Device.chip; decide,rfl,?_⟩
  · intro b t
    have eq : (fun g => decide (placement.block (· = b) ⟨t,t+1⟩ g)) =
        (fun g => source.computed g && decide (placement.device g = b ∧ placement.tick g = t)) := by
      funext g
      have h : t ≤ placement.tick g ∧ placement.tick g < t+1 ↔ placement.tick g = t := by omega
      simp [Placement.block,h]
    rw [eq]
    match t with
    | 0 | 1 | 2 => cases b <;> decide
    | t+3 =>
      have empty (g : source.Gate) : placement.tick g ≠ t+3 := by
        have small : placement.tick g ≤ 2 := by revert g; decide
        omega
      simp [empty]
      decide
  · intro x y
    cases x <;> cases y <;> simp [chip]

/-- Positive bandwidth is necessary at every compute budget. With
    at most one bit per tick, some local computation is necessary too. -/
theorem hardware (cache : Bool) (ops space : Device → Nat) (link : Device → Device → Nat)
    (ok : (schedule cache).feasible ops space link)
    (cut : Mediated chip link .memory .chip) :
    0 < link .memory .chip ∧ (link .memory .chip ≤ 1 → 0 < ops .chip) := by
  have run := (schedule cache).deadline ⟨1,3⟩ ok cut delivered
    (eval := @eval) (A := salts) (localInputs cache) located
  change salts ⟶[eval, (fun _ => True), 2 * ops .chip, 2 * link .memory .chip] target at run
  constructor
  · have need : salts ↛[eval, (fun _ => True), 2 * ops .chip, 0] target := by
      intro small
      exact Nat.not_succ_le_zero 0 (information.at_every_budget small)
    have bound := PoUB.traffic run need (Nat.le_refl _)
    omega
  · intro cap
    have need : salts ↛[eval, (fun _ => True), 0, 2] target :=
      fun small => (by decide : ¬ 3 ≤ 0 + 2) (price small)
    have bound := PoUW.work run need (by omega)
    omega

end Verity.Example.SharedWork
