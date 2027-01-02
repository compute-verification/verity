module

public import verity.circuits.Evaluation
public import security.Proofs.Accounting.Coverage

/-! Cost of answering different continuations of a common past.
    A legal schedule for a fixed placed circuit tells us *which sources*
    suffice. For a counting proof we can read those same gate addresses
    on every trace. These need not be the physical deliveries of other
    runs. Inferring values from one observed port still needs a layout. -/

@[expose] public section
namespace Verity.Pebbling
open Accounting
variable {Op : Nat → Type} {C : CircuitDescription Op} {L W : Type}
  {p : Placement C L} (q : Pebbling p) (devices : L → Prop) (ticks : Std.Rco Nat)

/-- Only deliveries produced at or after the cut can depend on the probe. -/
noncomputable def later :=
  (q.received devices ticks).filter fun g => decide (ticks.lower ≤ p.tick g)

theorem later_le : (q.later devices ticks).length ≤ q.delivered devices ticks :=
  List.length_filter_le _ _

/-- Fix all information other than the address at the beginning of the
    window. Address-independent memory and deliveries count once. Each
    later source may need a separate bit for every additional address.
    Fresh local inputs can depend on the address and c extra bits. -/
theorem probes {m c : Nat} (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool)
    (x : W → Fin (m+1) → C.Trace) (E : W → Prop) (side : W → Bits c)
    (past : ∀ w, E w → ∀ g, C.computed g = false → p.tick g < ticks.lower →
      ∀ i, x w i g = x w 0 g)
    (fresh : ∀ u v, E u → E v → side u = side v → ∀ i g, p.supplied devices ticks g →
      x u i g = x v i g) :
    possibilities E (fun w i => C.values (p.block devices ticks) (C.evaluate eval (x w i)))
      (2^((q.resident devices ticks.lower).length + q.delivered devices ticks + (q.later devices ticks).length*m + c)) := by
  let τ := fun w i => C.evaluate eval (x w i)
  let first := q.resident devices ticks.lower ++ q.received devices ticks
  let common := fun w => contents first.length first (τ w 0)
  let other := fun w (i : Fin m) => contents (q.later devices ticks).length (q.later devices ticks) (τ w i.succ)
  have rest := patterns E other (2^(q.later devices ticks).length) (fun _ => bits E _)
  rw [← Nat.pow_mul] at rest
  have cap := capacity common other side rest
  have size : first.length = (q.resident devices ticks.lower).length + q.delivered devices ticks := List.length_append
  rw [← size]
  apply cap.determines
  intro a b ha hb same
  funext i
  refine C.determines (p.block devices ticks) eval (fun w => x w i) (E := E)
    (record := fun w => (common w,other w,side w)) ?_ a b ha hb same
  intro g cross u v hu hv eq
  obtain ⟨base,pair⟩ := Prod.mk.inj eq
  obtain ⟨more,extra⟩ := Prod.mk.inj pair
  have prior (w) (h : E w) (g) (old : p.tick g < ticks.lower) (i) : τ w i g = τ w 0 g :=
    p.before eval (x w) ticks.lower (fun _ => ())
      (fun a input early j k _ =>
        (past w h a input early j).trans (past w h a input early k).symm) g old rfl
  change τ u i g = τ v i g
  have initial (mem : g ∈ first) (old : p.tick g < ticks.lower) : τ u i g = τ v i g :=
    (prior u hu g old i).trans ((contents_eq (Nat.le_refl _) base g mem).trans
      (prior v hv g old i).symm)
  rcases q.boundary devices ticks legal g cross with held | moved | localInput
  · exact initial (List.mem_append_left _ held) (q.resident_before devices ticks.lower legal held)
  · have entry := q.received_of_enters devices ticks moved
    have mem : g ∈ first := List.mem_append_right _ entry
    by_cases early : p.tick g < ticks.lower
    · exact initial mem early
    cases i using Fin.cases with
    | zero => exact contents_eq (Nat.le_refl _) base g mem
    | succ j =>
      exact contents_eq (Nat.le_refl _) (congrFun more j) g
        (List.mem_filter.mpr ⟨entry,decide_eq_true (Nat.le_of_not_lt early)⟩)
  · unfold τ
    rw [C.evaluate_input eval _ g localInput.2.2.2,C.evaluate_input eval _ g localInput.2.2.2]
    exact fresh u v hu hv extra i g localInput

/-- One receipt before the next challenge. Every delivery is charged once. -/
theorem window {c : Nat} (legal : q.Legal)
    (eval : ∀ {k}, Op k → Bits k → Bool) (x : W → C.Trace)
    (E : W → Prop) (side : W → Bits c)
    (fresh : ∀ u v, E u → E v → side u = side v → ∀ g, p.supplied devices ticks g → x u g = x v g) :
    possibilities E (fun w => C.values (p.block devices ticks) (C.evaluate eval (x w)))
      (2^((q.resident devices ticks.lower).length + q.delivered devices ticks + c)) := by
  have h := q.probes devices ticks (m := 0) legal eval (fun w _ => x w) E side
    (fun _ _ _ _ _ _ => rfl) (fun u v hu hv eq _ => fresh u v hu hv eq)
  rw [Nat.mul_zero,Nat.add_zero] at h
  exact h.map (fun a => a 0) (fun _ _ => rfl)

/-- Count adjacent periods once. A delivery at the cut belongs to
    the second period, whose initial cache may contain earlier data. -/
theorem delivered_add {a b c : Nat} (ab : a ≤ b) (bc : b ≤ c) :
    q.delivered devices ⟨a,c⟩ =
    q.delivered devices ⟨a,b⟩ + q.delivered devices ⟨b,c⟩ := by
  unfold delivered received
  dsimp only
  rw [show c-a = (b-a)+(c-b) by omega, List.ofFn_add,
    List.flatten_append,List.length_append]
  simp only [Fin.val_castLE, Fin.val_natAdd, ← Nat.add_assoc, Nat.add_sub_of_le ab]

/-- Reading the same external sources in two successive intervals costs
    one transfer each, plus another for every source that cannot fit at
    the cut. The first interval starts at zero to include all prefetches. -/
theorem two_reads {b c slots : Nat} (bc : b ≤ c) (legal : q.Legal)
    (space : (q.resident devices b).length ≤ slots) {gs : List C.Gate}
    (distinct : gs.Nodup) (early : ∀ g ∈ gs, p.ingress devices ⟨0,b⟩ g)
    (late : ∀ g ∈ gs, p.ingress devices ⟨b,c⟩ g) :
    gs.length + (gs.length - slots) ≤ q.delivered devices ⟨0,c⟩ := by
  rw [q.delivered_add devices (Nat.zero_le _) bc]
  have first := q.ingress_bound devices _ legal distinct early
  have second := q.ingress_bound devices _ legal distinct late
  have empty : q.resident devices 0 = [] := by simp [resident,legal.initial]
  change gs.length ≤ (q.resident devices 0).length + q.delivered devices ⟨0,b⟩ at first
  change gs.length ≤ (q.resident devices b).length + q.delivered devices ⟨b,c⟩ at second
  rw [empty,List.length_nil] at first
  omega

/-- An aggregate limit per tick implies a limit over the half-open
    window, including repeated copies. This also applies to shared buses. -/
theorem delivered_le (b : Nat)
    (limit : ∀ t, ticks.lower ≤ t → t < ticks.upper → (q.incoming devices t).length ≤ b) :
    q.delivered devices ticks ≤ (ticks.upper - ticks.lower) * b := by
  have total (xs : List (List C.Gate)) (h : ∀ x ∈ xs, x.length ≤ b) :
      xs.flatten.length ≤ xs.length * b := by
    induction xs with
    | nil => simp
    | cons x xs ih =>
      rw [List.flatten_cons,List.length_append,List.length_cons,Nat.succ_mul,Nat.add_comm]
      exact Nat.add_le_add (ih fun y m => h y (List.mem_cons_of_mem _ m)) (h x List.mem_cons_self)
  unfold delivered received
  apply Nat.le_trans (total _ ?_) (by rw [List.length_ofFn]; exact Nat.le_refl _)
  intro x mem
  obtain ⟨i,rfl⟩ := List.mem_ofFn.mp mem
  exact limit _ (by omega) (by omega)

/-- Charge all arrivals to a named link only when it carries every
    possible ingress to the selected devices. -/
theorem link_limit {space : L → Nat} {rate : L → L → Nat} {a b : L}
    (fits : q.Fits space rate) (cut : Mediated devices rate a b) :
    q.delivered devices ticks ≤ (ticks.upper - ticks.lower) * rate a b := by
  apply q.delivered_le devices ticks
  intro t _ _
  rw [q.all_incoming devices fits cut,List.length_map]
  exact fits.2 t a b

/-- Translate a lower bound for one device into capacity and time.
    m counts extra possible probes after the first. All probes share
    the same pre-query state. A single receipt uses m = 0. -/
theorem required {space : L → Nat} {rate : L → L → Nat} {a b : L}
    (fits : q.Fits space rate) (cut : Mediated (· = b) rate a b)
    (start stop m c k : Nat)
    (need : let dst : L → Prop := (· = b)
            k ≤ (q.resident dst start).length + q.delivered dst ⟨start,stop⟩ + (q.later dst ⟨start,stop⟩).length*m + c) :
    k ≤ space b + ((stop-start) * rate a b) * (m+1) + c := by
  let dst : L → Prop := (· = b)
  have transfers := q.link_limit dst ⟨start,stop⟩ fits cut
  have state := q.resident_bound fits b start
  have more := Nat.mul_le_mul_right m (Nat.le_trans (q.later_le dst ⟨start,stop⟩) transfers)
  rw [Nat.mul_succ]
  change k ≤ (q.resident dst start).length + q.delivered dst ⟨start,stop⟩ + (q.later dst ⟨start,stop⟩).length*m + c at need
  change (q.resident dst start).length ≤ space b at state
  change q.delivered dst ⟨start,stop⟩ ≤ (stop-start) * rate a b at transfers
  change (q.later dst ⟨start,stop⟩).length*m ≤ (stop-start) * rate a b * m at more
  omega

end Verity.Pebbling
