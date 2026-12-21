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

theorem price : PoUB.Tradeoff eval (fun _ => True) salts target (fun r => 3 - r) := by
  apply PoUB.distinct ([0,1,2] : List (Fin 3))
  · simp [PoUW.DistinctOn,List.pairwise_cons]
    exact ⟨⟨⟨fun i => i == 1,by decide⟩,⟨fun i => i == 2,by decide⟩⟩,
      ⟨fun i => i == 1,by decide⟩⟩
  · intro j _ h
    obtain ⟨i,eq⟩ := h
    exact notSalt j i (eq _ trivial)

/-- No amount of receiver work can reconstruct x from just the salts. -/
theorem needs_delivery (k : Nat) (r : Bits 3 → Bits 0) :
    ¬ (fun w => Sum.elim (salts w) (r w)) ⟶[eval, (fun _ => True), k] target := by
  rintro ⟨c,_,feed,read,ok⟩
  let u : Bits 3 := fun _ => false
  let v : Bits 3 := fun i => i == 0
  have same : Sum.elim (salts u) (r u) = Sum.elim (salts v) (r v) := by
    funext i
    cases i with
    | inl j => change salts u j = salts v j; revert j; decide
    | inr j => exact Fin.elim0 j
  have h := ok u trivial
  dsimp only at h
  rw [same,ok v trivial] at h
  have bad : true = false := congrFun h 0
  contradiction

/-- Count only those delivery positions that can depend on the salts.
    Any amount of traffic fixed by x alone leaves this bound unchanged. -/
theorem salted_work {n k : Nat} (R : Bits 3 → Bits n) (responsive : List (Fin n))
    (early : ∀ i, i ∉ responsive → (fun w : Bits 3 => w 0) ⟶[∞,0] (fun w => R w i))
    (run : (fun w => Sum.elim (salts w) (R w)) ⟶[eval, (fun _ => True), k] target) :
    2 ≤ k + responsive.length := by
  have sep : PoUW.DistinctOn (fun _ => True) target [1,2] := by
    simp [PoUW.DistinctOn,List.pairwise_cons]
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

/-- Apply the bound on the placed two-period circuit with and without caching. -/
theorem physical (cache : Bool) :
    let cost := source.work (placement.block chip ⟨1,3⟩)
      (fun g => if source.computed g then 1 else 0)
    3 - (schedule cache).delivered chip ⟨1,3⟩ ≤ cost ∧ 2 ≤ cost := by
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
  suffices run : (fun w => Sum.elim (salts w) (R w)) ⟶[eval, (fun _ => True), cost] target from
    ⟨price _ _ ⟨R,run⟩,salted_work R [] (fun i _ _ _ eq => congrFun (early eq) i) run⟩
  refine (schedule cache).receiver chip ⟨1,3⟩ (legal cache) delivered ?_ ?_
  · intro g h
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
  · intro j _
    change ∃ g, _ ∧ ∀ w : Bits 3, True → actual w g = target w j
    match j with
    | ⟨0,_⟩ => exact ⟨(0 : Fin 5),.inr ((placement.boundary_reads chip ⟨1,3⟩ _).mpr
        ⟨by intro h; exact Bool.false_ne_true h.1,crossing.1.1⟩),
        fun w _ => by rw [values]; rfl⟩
    | ⟨1,_⟩ => exact ⟨(2 : Fin 5),.inl (by unfold Placement.block chip; decide),fun w _ => by rw [values]; rfl⟩
    | ⟨2,_⟩ => exact ⟨(4 : Fin 5),.inl (by unfold Placement.block chip; decide),fun w _ => by rw [values]; rfl⟩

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

/-- The exact joint price across all eight inputs. More than two
    receiver gates cannot save the last bit. -/
theorem frontier (c : Nat) :
    Complexity.K eval (fun _ => True) salts target c = max 1 (3-c) := by
  let k := Complexity.K eval (fun _ => True) salts target c
  have decoder : salts ⟶[eval, (fun _ => True), c, k] target :=
    (Complexity.K_le eval _).mp (Nat.le_refl _)
  have lower : 3 - k ≤ c := price k c decoder
  have nonzero : k ≠ 0 := by
    intro hz
    rw [hz] at decoder
    obtain ⟨r,h⟩ := decoder
    exact needs_delivery c r h
  let d : Fin 3 := ⟨2-c,by omega⟩
  have upper : k ≤ d.val + 1 := (Complexity.K_le eval _).mpr
    (Complexity.relax eval _ (X := salts) (Y := target) (k := d.val+1)
      (c := 2-d.val) (attainable d) (by dsimp [d]; omega) (Nat.le_refl _))
  change k = _
  dsimp [d] at upper
  omega

end Verity.Example.SharedWork
