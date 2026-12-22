import security.Proofs.Accounting.Compute.Block
import security.Proofs.Accounting.Compute.Trace
import security.Proofs.Accounting.Probes

/-! The receiver can use every arriving bit from the start and can
    reuse wires freely. This relaxation gives a lower bound even when
    the actual computation has deadlines within the window. -/
set_option autoImplicit false
namespace Verity
variable {Op : Nat → Type} {W I J : Type} {eval : ∀ {n}, Op n → Bits n → Bool}
  {E : W → Prop} {A : W → I → Bool} {Z : W → J → Bool}

namespace Complexity

/-- Every distinct bit function missing locally needs a delivery or
    a computed gate. No independence or per-output cost assumption. -/
theorem distinct (positions : List J) (different : DistinctOn E Z positions)
    (missing : ∀ j ∈ positions, ¬∃ i, ∀ w, E w → A w i = Z w j)
    {w r : Nat} (run : A ⟶[eval, E, w, r] Z) : positions.length ≤ w + r := by
  obtain ⟨R,small⟩ := run
  have bound := small.lower_except positions different
    ((List.finRange r).map (Sum.inr : Fin r → I ⊕ Fin r)) (by
      intro j hj i eq
      cases i with
      | inl a => exact (missing j hj ⟨a,eq⟩).elim
      | inr b => exact List.mem_map_of_mem (List.mem_finRange b))
  simpa using bound

end Complexity

/-- Local state and new local inputs must be available by fixed wires.
    Merely being determined by A would give away the cost of decoding.
    The budget counts each delivery and each local operation once. -/
theorem Pebbling.receiver {Device : Type} {C : CircuitDescription Op}
    {p : Placement C Device} (q : Pebbling p) (devices : Device → Prop)
    (ticks : Std.Rco Nat) (legal : q.Legal) (x : W → C.Trace) [Nonempty I]
    (localWire : ∀ g, g ∈ q.resident devices ticks.lower ∨ p.supplied devices ticks g →
      ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g)
    (located : Matches E (fun w => C.evaluate eval (x w)) Z
      (fun g => p.block devices ticks g ∨ C.enters (p.block devices ticks) g) (fun _ => True)) :
    Complexity.joint A (fun w =>
        Pebbling.contents (q.delivered devices ticks) (q.received devices ticks)
          (C.evaluate eval (x w))) ⟶[eval, E, (C.work (p.block devices ticks) (fun g => if C.computed g then 1 else 0))] Z := by
  classical
  let R := fun w => contents (q.delivered devices ticks) (q.received devices ticks)
    (C.evaluate eval (x w))
  have input (g : C.Gate) : ∃ i, C.enters (p.block devices ticks) g →
      ∀ w, E w → Sum.elim (A w) (R w) i = C.evaluate eval (x w) g := by
    by_cases cross : C.enters (p.block devices ticks) g
    · by_cases moved : q.enters devices ticks g
      · obtain ⟨j,h,rfl⟩ := List.getElem_of_mem (q.received_of_enters devices ticks moved)
        exact ⟨.inr ⟨j,h⟩,fun _ _ _ => by simp [R,contents,List.getElem?_eq_getElem h]⟩
      · obtain ⟨i,eq⟩ := localWire g (by
          rcases q.boundary devices ticks legal g cross with a | b | c
          · exact .inl a
          · contradiction
          · exact .inr c)
        exact ⟨.inl i,fun _ => eq⟩
    · exact ⟨.inl (Classical.choice (inferInstance : Nonempty I)),fun h => (cross h).elim⟩
  exact Accounting.producers C _ eval x E (fun w => Sum.elim (A w) (R w))
    (fun g => (input g).choose) (fun g => (input g).choose_spec) Z located

section
variable {w r c k : Nat}

/-- One task on one family. A receiver using w gates and the actual
    r arrivals witnesses the joint arrow. Each excluded pair therefore
    forces a strict excess in at least one resource. -/
theorem Accounting.resources (run : A ⟶[eval, E, w, r] Z)
    (hard : A ↛[eval, E, c, k] Z) : c < w ∨ k < r := by
  by_cases work : w ≤ c
  · exact .inr (Nat.lt_of_not_ge fun bits =>
      hard (Complexity.relax eval E run work bits))
  · exact .inl (Nat.lt_of_not_ge work)

/-- Apply the work and traffic bound directly to observed positions.
    The same sources and local inputs must work throughout E. -/
theorem resources_of_materialization
    {Op : Nat → Type} {C : CircuitDescription Op} {Device W I J : Type} [Nonempty I]
    {eval : ∀ {n}, Op n → Bits n → Bool} {p : Placement C Device}
    (q : Pebbling p) (devices : Device → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (x : W → C.Trace) (E : W → Prop) (nonempty : ∃ w, E w)
    (A : W → I → Bool) (Z : W → J → Bool)
    (localWire : ∀ g, g ∈ q.resident devices ticks.lower ∨ p.supplied devices ticks g →
      ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g)
    (source : J → Option C.Gate)
    (inside : ∀ j g, source j = some g →
       p.block devices ticks g ∨ C.enters (p.block devices ticks) g)
    (seen : ∀ w, E w → Materialized (C.evaluate eval (x w)) (Z w) source)
    {c k : Nat} (hard : A ↛[eval, E, c, k] Z) :
    c < C.work (p.block devices ticks) (fun g => if C.computed g then 1 else 0) ∨
    k < q.delivered devices ticks := by
  have located := match_inputs inside nonempty seen
  exact Accounting.resources ⟨_,q.receiver devices ticks legal x localWire located⟩ hard

/-- PoUW. The limit covers every way the block can import answers. -/
theorem PoUW.work (run : A ⟶[eval, E, w, r] Z)
    (hard : A ↛[eval, E, c, k] Z) (imports : r ≤ k) : c < w :=
  (Accounting.resources run hard).resolve_right (Nat.not_lt_of_ge imports)

/-- PoUB. Allow all computation that can finish by the deadline. -/
theorem PoUB.traffic (run : A ⟶[eval, E, w, r] Z)
    (hard : A ↛[eval, E, c, k] Z) (work : w ≤ c) : k < r :=
  (Accounting.resources run hard).resolve_left (Nat.not_lt_of_ge work)

end

/-- The per-tick limit in the hardware model bounds regeneration over
    the whole window. A reversed or empty window has no work. -/
theorem Pebbling.work_limit {Device : Type} {C : CircuitDescription Op}
    {p : Placement C Device} (q : Pebbling p) (b : Device) (ticks : Std.Rco Nat)
    {operations space : Device → Nat} {rate : Device → Device → Nat}
    (ok : q.feasible operations space rate) :
    C.work (p.block (· = b) ticks) (fun g => if C.computed g then 1 else 0) ≤
      (ticks.upper - ticks.lower) * operations b := by
  classical
  let price := fun g => if C.computed g then 1 else 0
  obtain ⟨l,u⟩ := ticks
  have empty (t : Nat) (before : t ≤ l) :
      C.work (p.block (· = b) ⟨l,t⟩) price = 0 := by
    have none : p.block (· = b) ⟨l,t⟩ = fun _ => False := by
      funext g
      apply propext
      exact ⟨fun h => (Nat.not_lt_of_ge (Nat.le_trans before h.2.2.1)) h.2.2.2,False.elim⟩
    unfold price
    rw [none,Accounting.units]
    simp
  induction u with
  | zero => rw [empty 0 (Nat.zero_le _)]; exact Nat.zero_le _
  | succ u ih =>
    by_cases le : l ≤ u
    · have step : C.work (p.block (· = b) ⟨u,u+1⟩) price ≤ operations b := by
        unfold price
        rw [Accounting.units]
        exact Nat.le_trans (List.length_filter_le _ _) (ok.2.2 b u)
      rw [p.work_time (· = b) ⟨l,u+1⟩ price u le (Nat.le_succ _)]
      change _ ≤ (u+1-l) * operations b
      rw [show u+1-l = (u-l)+1 by omega,Nat.succ_mul]
      exact Nat.add_le_add ih step
    · rw [empty (u+1) (by omega)]
      exact Nat.zero_le _

/-- With a single ingress to b, the same window limits both resources.
    This uses the measured schedule itself as the extra bits. -/
theorem Pebbling.deadline {Device : Type} {C : CircuitDescription Op}
    {p : Placement C Device} (q : Pebbling p) (ticks : Std.Rco Nat)
    {a b : Device} {operations space : Device → Nat} {rate : Device → Device → Nat}
    (ok : q.feasible operations space rate) (cut : Mediated (· = b) rate a b)
    (x : W → C.Trace) [Nonempty I]
    (localWire : ∀ g, g ∈ q.resident (· = b) ticks.lower ∨ p.supplied (· = b) ticks g →
      ∃ i, ∀ w, E w → A w i = C.evaluate eval (x w) g)
    (located : Matches E (fun w => C.evaluate eval (x w)) Z
      (fun g => p.block (· = b) ticks g ∨ C.enters (p.block (· = b) ticks) g) (fun _ => True)) :
    let duration := ticks.upper - ticks.lower
    A ⟶[eval, E, duration * operations b, duration * rate a b] Z :=
  Complexity.relax eval E
    ⟨_,q.receiver (· = b) ticks ok.1 x localWire located⟩
    (q.work_limit b ticks ok) (q.link_limit (· = b) ticks ok.2.1 cut)

end Verity
