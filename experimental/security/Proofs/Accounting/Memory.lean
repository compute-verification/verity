import security.Proofs.Protocols.PoUW
import security.Proofs.Protocols.PoUB
import security.Proofs.Accounting.Consequences
import security.Proofs.Accounting.Capacity

namespace Verity.Accounting

/-- Vary m independent bytes while holding everything else fixed. If
    different byte strings force different observations, the bound on
    the observation must cover at least 8m bits. No population axiom. -/
theorem byte_states {K W : Type} {m N : Nat} {seen : W → K}
    (cap : possibilities (fun _ => True) seen N)
    (vary : (Fin m → Bits 8) → W)
    (distinguish : ∀ u v, seen (vary u) = seen (vary v) → u = v) : 2^(8*m) ≤ N := by
  let unpack := fun (x : Fin (2^(8*m))) (j : Fin m) (b : Fin 8) =>
    (BitVec.ofFin x).getLsbD (8*j.val + b.val)
  have inject (x y) (h : unpack x = unpack y) : x = y := by
    have same : BitVec.ofFin x = BitVec.ofFin y := by
      apply BitVec.eq_of_getLsbD_eq
      intro i hi
      have bit := congrFun (congrFun h ⟨i/8,by omega⟩) ⟨i%8,by omega⟩
      simpa only [unpack,Nat.div_add_mod] using bit
    exact congrArg BitVec.toFin same
  have limit : possibilities (fun _ => True) (fun i => seen (vary (unpack i))) N := by
    obtain ⟨codes,len,mem⟩ := cap
    exact ⟨codes,len,fun _ _ => mem _ trivial⟩
  have enough := limit.count (List.finRange _) (List.nodup_finRange _)
    (fun x y _ _ eq => inject x y (distinguish _ _ eq))
  have keep : (List.finRange (2^(8*m))).filter (fun _ => true) = List.finRange _ :=
    List.filter_eq_self.mpr (fun _ _ => rfl)
  simpa [hits,List.countP_eq_length_filter,keep] using enough

theorem bytes_required {K W : Type} {m k : Nat} {seen : W → K}
    (cap : possibilities (fun _ => True) seen (2^k))
    (vary : (Fin m → Bits 8) → W)
    (distinguish : ∀ u v, seen (vary u) = seen (vary v) → u = v) : 8*m ≤ k :=
  (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (byte_states cap vary distinguish)

/-- A tuple already located by PoUW in this block is a valid target
    for bandwidth accounting on the very same family of runs. -/
theorem matched_target {W I : Type} {Op : Nat → Type} {C : CircuitDescription Op}
    {S : C.Gate → Prop} {τ : W → C.Trace} {z : W → I → Bool}
    (h : PoUW.Matches (fun _ => True) τ z S (fun _ => True)) :
    Security.FixedBy (fun w => C.values S (τ w)) z := by
  intro u v same
  funext i
  obtain ⟨g,inside,eq⟩ := h i trivial
  exact (eq u trivial).symm.trans ((congrFun same ⟨g,inside⟩).trans (eq v trivial))

/-- A function of the declared data determined by the actual block
    requires fresh information beyond the cache and all local inputs.
    The schedule, gate indices and widths are fixed across this family. -/
theorem required_incoming {W Z L : Type} [Nonempty Z] {Op : Nat → Type}
    {C : CircuitDescription Op} {p : Placement C L} {c m : Nat}
    (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace) (side : W → Bits c)
    (fresh : ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g)
    (z : W → Z) (many : ∀ {N}, possibilities (fun _ => True) z N → 2^m ≤ N)
    (produced : Security.FixedBy
      (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w))) z) :
    let τ := fun w => C.evaluate eval (x w)
    let held := q.resident devices ticks.lower
    PoUB.Requires (fun w => (Pebbling.contents held.length held (τ w), side w))
      (fun w => Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (τ w))
      z (m - (held.length + c)) := by
  intro τ held
  constructor
  · intro u v eq
    apply produced
    let record := fun d => ((Pebbling.contents held.length held (τ d), side d),
      Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (τ d))
    refine C.determines (p.block devices ticks) eval x (E := fun _ => True)
      (record := record) ?_ u v trivial trivial eq
    intro g cross a b _ _ same
    obtain ⟨pair,moved⟩ := Prod.mk.inj same
    obtain ⟨cached,help⟩ := Prod.mk.inj pair
    rcases q.boundary devices ticks legal g cross with h | h | h
    · exact Pebbling.contents_eq (Nat.le_refl _) cached g h
    · exact Pebbling.contents_eq (Nat.le_refl _) moved g (q.received_of_enters devices ticks h)
    · dsimp only
      rw [C.evaluate_input eval _ g h.2.2.2,C.evaluate_input eval _ g h.2.2.2]
      exact fresh a b help g h
  · intro k f enough
    let state := fun d => Pebbling.contents held.length held (τ d)
    let payload := fun d => Pebbling.contents (q.delivered devices ticks)
      (q.received devices ticks) (τ d)
    let code := fun d => f (state d, side d) (payload d)
    have cap := ((bits (fun _ => True) state).pair (bits _ side)).pair (bits _ code)
    have bound := many (cap.determines (fun _ _ _ _ eq => enough eq))
    rw [← Nat.pow_add, ← Nat.pow_add] at bound
    have := (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp bound
    omega

end Verity.Accounting

namespace Verity.Store
open Accounting Party
variable {Op : Nat → Type} {C : CircuitDescription Op} {L : Type} {p : Placement C L}
  (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat) (legal : q.Legal)
  (eval : ∀ {k}, Op k → Bits k → Bool) {c : Nat}

def query (i : Fin 8) : Bits 3 := fun b => i.val.testBit b.val

theorem address_query (i : Fin 8) : address (query i) = i := by revert i; decide

theorem read_value {d : Data} {t : Clocks} {i : Fin 8} {v : Bits 8}
    (ok : checkRead (inputs d d (attester 0)) t 0 (query i) v = true) : v = d i := by
  have eq : (List.finRange 8).all
      (fun j => v j == d (address (query i)) j) = true := (Bool.and_eq_true_iff.mp ok).2
  rw [address_query] at eq
  exact funext fun j => eq_of_beq (List.all_eq_true.mp eq j (List.mem_finRange _))

/-- The same argument works for fixed block values and for outputs of
    different circuits, provided the reply uses only the counted data. -/
theorem read_cost {Y : Type} {N : Nat} {out : Data → Fin 8 → Y}
    (cap : possibilities (fun _ => True) out N)
    (reply : Fin 8 → Y → Bits 8)
    (success : ∀ d i, ∃ t, checkRead (inputs d d (attester 0)) t 0 (query i)
      (reply i (out d i)) = true) : 2^64 ≤ N := by
  apply byte_states (m := 8) cap id
  intro u v eq
  funext i
  exact (read_value (success u i).choose_spec).symm.trans
    ((congrArg (reply i) (congrFun eq i)).trans (read_value (success v i).choose_spec))

include legal in
/-- Every store and address returns the correct byte by the deadline.
    Incoming values computed after the address can vary across eight probes. -/
theorem all_reads (x : Data → Fin 8 → C.Trace) (side : Data → Bits c)
    (past : ∀ d g, C.computed g = false → p.tick g < ticks.lower → ∀ i, x d i g = x d 0 g)
    (fresh : ∀ u v, side u = side v → ∀ i g, p.supplied devices ticks g → x u i g = x v i g)
    (reply : Fin 8 → ({g // p.block devices ticks g} → Bool) → Bits 8)
    (success : ∀ d i, ∃ t, checkRead (inputs d d (attester 0)) t 0 (query i)
      (reply i (C.values (p.block devices ticks) (C.evaluate eval (x d i)))) = true) :
    64 ≤ (q.resident devices ticks.lower).length + q.delivered devices ticks + (q.later devices ticks).length*7 + c := by
  have cap := q.probes devices ticks (m := 7) legal eval x (fun _ => True) side
    (fun d _ => past d) (fun u v _ _ => fresh u v)
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (read_cost cap reply success)

private def heads (x : Fin 2 → Bits 8) : Data :=
  fun i => if i.val % 4 = 0 then x ⟨i.val/4,by omega⟩ else fun _ => false

private theorem table_cost {N : Nat} (seed : Bits 8)
    (cap : possibilities (fun _ => True) (fun d => (receipts d seed).get) N) :
    2^16 ≤ N := by
  apply byte_states (m := 2) cap heads
  intro u v matchTable
  have same : heads u = heads v := sketch_identifies matchTable (by
    intro g j
    have ne : (block g j.succ).val % 4 ≠ 0 := by dsimp [block]; omega
    simp only [heads,ite_eq_right ne])
  funext g
  match g with
  | ⟨0,_⟩ => exact congrFun same 0
  | ⟨1,_⟩ => exact congrFun same 4

/-- Only the early receipt has a capacity limit. Later openings may
    depend on the requested position. -/
theorem receipt_cost {Y : Type} {N : Nat} {out : Data → Y}
    (cap : possibilities (fun _ => True) out N)
    (seed : Bits 8) (publish : Y → Bits 146)
    (success : ∀ d j, ∃ t v, checkPass (inputs d d (attester 0)) t seed
      (publish (out d)) (fun _ => j) v = true) : 2^16 ≤ N := by
  have exactTable (d) : publish (out d) = (receipts d seed).get :=
    root_fixed (inputs d d (attester 0)) seed _ (fun j => (success d j).choose)
      (fun j => (success d j).choose_spec.choose)
      (fun j => (success d j).choose_spec.choose_spec)
  exact table_cost seed (cap.map publish (fun d _ => (exactTable d).symm))

include legal in
/-- For each store, the same early table must serve both openings.
    Any sufficient summary of the actual payload, together with the
    starting bits and other inputs, must distinguish the two head bytes. -/
theorem all_receipts (x : Data → C.Trace) (side : Data → Bits c)
    (fresh : ∀ u v, side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g)
    (seed : Bits 8) (publish : ({g // p.block devices ticks g} → Bool) → Bits 146)
    (success : ∀ d j, ∃ t v, checkPass (inputs d d (attester 0)) t seed
      (publish (C.values (p.block devices ticks) (C.evaluate eval (x d)))) (fun _ => j) v = true) :
    let τ := fun d => C.evaluate eval (x d)
    let held := q.resident devices ticks.lower
    PoUB.Requires (fun d => (Pebbling.contents held.length held (τ d), side d))
      (fun d => Pebbling.contents (q.delivered devices ticks) (q.received devices ticks) (τ d))
      (fun d => (receipts d seed).get) (16 - (held.length + c)) := by
  intro τ held
  let block := fun d => C.values (p.block devices ticks) (τ d)
  have table (d) : publish (block d) = (receipts d seed).get :=
    root_fixed (inputs d d (attester 0)) seed _ (fun j => (success d j).choose)
      (fun j => (success d j).choose_spec.choose)
      (fun j => (success d j).choose_spec.choose_spec)
  apply required_incoming q devices ticks legal eval x side fresh _ (table_cost seed)
  intro u v eq
  exact (table u).symm.trans ((congrArg publish eq).trans (table v))

section
variable {A Y : Type} [Nonempty Y] {n K : Nat} {space : L → Nat}
  {rate : L → L → Nat} {a b : L}

/-- A common state before the address is known. The address may
    choose the whole continuation, including which bits are delivered.
    The stream of other inputs across all probes has K possibilities. -/
theorem read_budget {circuit : Data → Fin 8 → CircuitDescription Op}
    {place : ∀ d i, Placement (circuit d i) L}
    (start : Nat) (run : ∀ d i, Pebbling (place d i)) (τ : ∀ d i, (circuit d i).Trace)
    (fits : ∀ d i, (run d i).Fits space rate) (cut : Mediated (· = b) rate a b)
    (past : ∀ d i, (run d i).stored (· = b) start (τ d i) =
      (run d 0).stored (· = b) start (τ d 0))
    (extra : Data → Fin 8 → Fin n → A) (aux : possibilities (fun _ => True) extra K)
    (out : Data → Fin 8 → Fin n → Y)
    (step : Fin 8 → Fin n → List Bool → List Bool → A → List Bool × Y)
    (runs : ∀ d i, (run d i).follows (· = b) start (τ d i) (extra d i) (out d i) (step i))
    (reply : Fin 8 → (Fin n → Y) → Bits 8)
    (success : ∀ d i, ∃ t, checkRead (inputs d d (attester 0)) t 0 (query i)
      (reply i (out d i)) = true) :
    2^64 ≤ (2^(space b+1)-1)*K*((2^(rate a b+1)-1)^n)^8 := by
  have shared := initial_inputs (p := fun d => place d 0) b start
    (fun d => run d 0) (fun d => τ d 0) (fun d _ => fits d 0) aux
  refine read_cost (alternatives (place := place) (· = b) start run τ _ extra out step
    (fun d _ => past d) (fun d _ => runs d) shared ?_) reply success
  apply patterns
  intro i
  exact arrivals_bound (p := fun d => place d i) start n
    (fun d => run d i) (fun d => τ d i) (fun d _ => fits d i) cut

/-- The early receipt is common to both openings. Only one stream
    can affect it, even when the two continuations differ arbitrarily. -/
theorem receipt_budget {circuit : Data → CircuitDescription Op}
    {place : ∀ d, Placement (circuit d) L}
    (start : Nat) (run : ∀ d, Pebbling (place d)) (τ : ∀ d, (circuit d).Trace)
    (fits : ∀ d, (run d).Fits space rate) (cut : Mediated (· = b) rate a b)
    (extra : Data → Fin n → A) (aux : possibilities (fun _ => True) extra K)
    (out : Data → Fin n → Y)
    (step : Fin n → List Bool → List Bool → A → List Bool × Y)
    (runs : ∀ d, (run d).follows (· = b) start (τ d) (extra d) (out d) step)
    (seed : Bits 8) (publish : (Fin n → Y) → Bits 146)
    (success : ∀ d j, ∃ t v, checkPass (inputs d d (attester 0)) t seed
      (publish (out d)) (fun _ => j) v = true) :
    2^16 ≤ (2^(space b+1)-1)*K*(2^(rate a b+1)-1)^n := by
  have state := initial_inputs (p := place) b start run τ (fun d _ => fits d) aux
  have traffic := arrivals_bound (p := place) (E := fun _ => True) start n run τ
    (fun d _ => fits d) cut
  have cap := observations (p := place) (· = b) start run τ extra out step
    (fun d _ => runs d) state traffic
  exact receipt_cost (out := out) (cap.map Prod.fst (fun _ _ => rfl)) seed publish success

end
end Verity.Store
