import security.Proofs.Finite
import security.Proofs.Causality

/-! The count the period publishes, K, and what it bounds: the secrets a covert sender behind the
    attested link can make a client distinguish. A COUNT over executions, on Core's `possibilities`.
    It imports Core's counting, not the protocol. -/
set_option autoImplicit false
namespace Constructions.Network
open Verity.Accounting

/-- ⌈log₂ x⌉, 0 for x ≤ 1. -/
def clog2 (x : Nat) : Nat := if x ≤ 1 then 0 else Nat.log2 (x - 1) + 1

theorem le_two_pow_clog2 (x : Nat) : x ≤ 2 ^ clog2 x := by
  unfold clog2
  split
  · omega
  · have := Nat.lt_log2_self (n := x - 1)
    omega

/-- The terms of one window's audit: the bits of its free inputs, how many sets of incorrect proof
    blocks its sample leaves possible, the bits those blocks can set, how many jitter patterns its
    steps have, and the entry bits its tied audits' incorrect proof blocks can set. -/
structure Terms where
  free : Nat
  sets : Nat
  faulty : Nat
  jitters : Nat
  entries : Nat

/-- The observations of a window that its terms allow. -/
def Terms.count (t : Terms) : Nat := 2 ^ t.free * t.sets * 2 ^ t.faulty * t.jitters * 2 ^ t.entries

/-- A window's bits in K. -/
def Terms.bits (t : Terms) : Nat := t.free + clog2 t.sets + t.faulty + clog2 t.jitters + t.entries

theorem Terms.count_le (t : Terms) : t.count ≤ 2 ^ t.bits := by
  simp only [Terms.count, Terms.bits, Nat.pow_add]
  exact Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul (Nat.le_refl _) (le_two_pow_clog2 _))
    (Nat.le_refl _)) (le_two_pow_clog2 _)) (Nat.le_refl _)

/-- The product of a sequence of counts. -/
def product : List Nat → Nat
  | [] => 1
  | c :: cs => c * product cs

theorem product_le {A : Type} (f g : A → Nat) (le : ∀ x, f x ≤ 2 ^ g x) :
    ∀ xs : List A, product (xs.map f) ≤ 2 ^ (xs.map g).sum
  | [] => Nat.le_refl _
  | x :: xs => by
    simp only [List.map_cons, product, List.sum_cons, Nat.pow_add]
    exact Nat.mul_le_mul (le x) (product_le f g le xs)

/-- The cells' term: Σ ⌈log₂ (cap + 1)⌉ over the connections' caps. -/
def capsTerm (cells : List Nat) : Nat := (cells.map fun cap => clog2 (cap + 1)).sum

/-- **K**: the cells' term twice, for the schedules and for the lengths, the bits of the state the
    period starts from, and each window's bits. -/
def K (cells : List Nat) (start : Nat) (units : List Terms) : Nat :=
  capsTerm cells + capsTerm cells + start + (units.map Terms.bits).sum

variable {W : Type} {E : W → Prop}

theorem possibilities.le {A : Type} {f : W → A} {n m : Nat} (h : possibilities E f n) (le : n ≤ m) :
    possibilities E f m := by
  obtain ⟨xs, b, mem⟩ := h
  exact ⟨xs, Nat.le_trans b le, mem⟩

/-- Views that each take few values take, in sequence, at most the product of their counts. -/
theorem possibilities.sequence {O : Type} (view : W → Nat → O) : ∀ (counts : List Nat) (k : Nat),
    (∀ i (lt : i < counts.length), possibilities E (fun w => view w (k + i)) counts[i]) →
      possibilities E (fun w => (List.range' k counts.length).map (view w)) (product counts)
  | [], _, _ => ⟨[[]], Nat.le_refl _, fun _ _ => by simp⟩
  | c :: cs, k, each => by
    have first := each 0 (Nat.zero_lt_succ _)
    have rest := possibilities.sequence view cs (k + 1) fun i lt => by
      have := each (i + 1) (Nat.succ_lt_succ lt)
      simpa [Nat.add_assoc, Nat.add_comm 1 i] using this
    exact (first.pair rest).map (fun y => y.1 :: y.2) fun w _ => by simp [List.range'_succ]

/-- **What K bounds.** COUNT over the executions of E. If the secret is fixed by the schedule of
    cells, the connections' lengths, the state the period starts from and each window's observation,
    and these take at most, in order, Π (cap + 1), Π (cap + 1), 2^start and each window's count of
    values, then the secret takes at most 2^K values. -/
theorem leak {Z A B Q O : Type} [Nonempty Z] (secret : W → Z) (schedule : W → A) (lengths : W → B) (state : W → Q)
    (window : W → Nat → O) (cells : List Nat) (start : Nat) (units : List Terms)
    (schedules : possibilities E schedule (product (cells.map (· + 1))))
    (lens : possibilities E lengths (product (cells.map (· + 1))))
    (starts : possibilities E state (2 ^ start))
    (each : ∀ i (lt : i < units.length), possibilities E (fun w => window w i) units[i].count)
    (fixed : ∀ u v, E u → E v → schedule u = schedule v → lengths u = lengths v → state u = state v →
      (∀ i, i < units.length → window u i = window v i) → secret u = secret v) :
    possibilities E secret (2 ^ K cells start units) := by
  have windows := possibilities.sequence (E := E) window (units.map Terms.count) 0 fun i lt => by
    simpa using each i (by simpa using lt)
  have all := ((schedules.pair lens).pair starts).pair windows
  refine possibilities.le (all.determines (out := secret) fun u v hu hv same => ?_) ?_
  · simp only [Prod.mk.injEq, List.length_map] at same
    obtain ⟨⟨⟨s, l⟩, q⟩, ws⟩ := same
    exact fixed u v hu hv s l q fun i lt => List.map_inj_left.mp ws i (by simp [List.mem_range', lt])
  · have caps := product_le (· + 1) (fun cap => clog2 (cap + 1)) (fun cap => le_two_pow_clog2 _) cells
    have bits := product_le Terms.count Terms.bits Terms.count_le units
    simp only [K, capsTerm, Nat.pow_add]
    exact Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul caps caps) (Nat.le_refl _)) bits

end Constructions.Network
