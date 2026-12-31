module

public import Proofs.Constructions.FlockTyped.Plurality
public import Proofs.Constructions.FlockTyped.MerkleBinding

/-! The unbound draws counted, on any run whose caps above level 0 are functions of the coins drawn before them: at
the plurality words (`pluralityWords`, per repetition, level and prefix of coins the row the fewest runs of that prefix
contradict at each position), the square of the runs unbound at a repetition and a level above 0 is at most the
prefixes' number, times the positions, times the queries, times the pairs of runs of one prefix that collide there
(`unbound_count`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common

section count
variable {E : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) {Digest : Type} [DecidableEq Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)
  (S : Constraints) {X : Type} [DecidableEq X] (run : Run (E := E) (Digest := Digest) S)
  (before : Fin 2 → Nat → SessionCoins E S → X) (runs : List (SessionCoins E S))
local notation "repOf" => repEntries lagrange skip pinned packing ω low S

/-- The rows the run on c shows at repetition w, level l and position q: those of its entries there whose paths
    verify. -/
def shownRows (w : Fin 2) (l : Nat) (c : SessionCoins E S) (q : Nat) : List (List Word) :=
  ((repOf (c, run c) w).filter fun e => e.level == l && e.pos == q && e.opens node leaf saltBits).map (·.row)

/-- **The plurality words**: at repetition w, level l, prefix x and position q, the row the fewest of the runs on
    coins of prefix x (`before w l`) contradict there (`classWords`). -/
noncomputable def pluralityWords (w : Fin 2) (l : Nat) (x : X) (q : Nat) : List Word :=
  classWords (before w l) (shownRows lagrange skip pinned packing ω node leaf saltBits low S run w l) [] runs x q

/-- **Unbound at repetition w and level l**: the run opens, path verifying, a position of level l of repetition w to
    a row off that level's word. -/
def UnboundAt (words : Fin 2 → Nat → Nat → List Word) (w : Fin 2) (l : Nat)
    (t : RunTranscript (E := E) (Digest := Digest) S) : Prop :=
  ∃ e ∈ repOf t w, e.level = l ∧ e.opens node leaf saltBits = true ∧ e.row ≠ words w l e.pos

theorem mem_shownRows {w : Fin 2} {l : Nat} {c : SessionCoins E S} {q : Nat} {r : List Word}
    (h : r ∈ shownRows lagrange skip pinned packing ω node leaf saltBits low S run w l c q) :
    ∃ e ∈ repOf (c, run c) w, e.level = l ∧ e.pos = q ∧ e.opens node leaf saltBits = true ∧ e.row = r := by
  obtain ⟨e, he, rfl⟩ := List.mem_map.mp h
  obtain ⟨he, sel⟩ := List.mem_filter.mp he
  simp only [Bool.and_eq_true, beq_iff_eq] at sel
  exact ⟨e, he, sel.1.1, sel.1.2, sel.2, rfl⟩

/-- Two entries of one level above 0, position, cap and level parameters, whose rows differ and paths verify, are
    a collision of their runs. -/
theorem collide_of_entries {t t' : RunTranscript (E := E) (Digest := Digest) S} {w w' : Fin 2} {e e' : Entry Digest}
    (he : e ∈ repOf t w) (he' : e' ∈ repOf t' w') (above : e.level ≠ 0) (level : e.level = e'.level)
    (cap : e.cap = e'.cap) (lv : e.lv = e'.lv) (pos : e.pos = e'.pos) (differ : e.row ≠ e'.row)
    (op : e.opens node leaf saltBits = true) (op' : e'.opens node leaf saltBits = true) :
    (collide lagrange skip pinned packing ω node leaf saltBits low S true t t').isSome := by
  have mem : ∀ {t : RunTranscript (E := E) (Digest := Digest) S} {w : Fin 2} {e : Entry Digest}, e ∈ repOf t w →
      e ∈ sessionEntries lagrange skip pinned packing ω low S t := fun {t w e} h => by
    have lt := w.isLt
    rcases (by omega : w.val = 0 ∨ w.val = 1) with h0 | h1
    · obtain rfl : w = 0 := Fin.ext h0
      exact List.mem_append_left _ h
    · obtain rfl : w = 1 := Fin.ext h1
      exact List.mem_append_right _ h
  have cond : decide (e.level ≠ 0) = true ∧ e.level = e'.level ∧ e.cap = e'.cap ∧ e.lv = e'.lv ∧ e.pos = e'.pos :=
    ⟨by simp [above], level, cap, lv, pos⟩
  unfold collide
  refine List.findSome?_isSome_iff.mpr ⟨e, mem he, List.findSome?_isSome_iff.mpr ⟨e', mem he', ?_⟩⟩
  split
  case isFalse no => exact (no cond).elim
  refine Collision.between_isSome differ op ?_
  show entryOpens node leaf saltBits (e.cap, e.lv, e.pos) e'.row (e'.salt, e'.path)
  rw [cap, lv, pos]
  exact op'

/-- **The unbound count at one repetition and level**: at repetition w and a level l above 0, where each run's
    level-l positions are among at most Q below n (`placed`), and two runs on coins of one prefix have one cap and
    one level at level l (`capped`), the runs unbound at the plurality words number u with u² at most the prefixes'
    number, times n, times Q, times the pairs of runs of one prefix that collide above level 0. -/
theorem unbound_count (w : Fin 2) (l : Nat) (above : l ≠ 0) (n Q : Nat)
    (placed : ∀ c ∈ runs, ∃ P : List Nat, P.length ≤ Q ∧ (∀ q ∈ P, q < n) ∧
      ∀ e ∈ repOf (c, run c) w, e.level = l → e.pos ∈ P)
    (capped : ∀ c ∈ runs, ∀ c' ∈ runs, before w l c = before w l c' → ∀ e ∈ repOf (c, run c) w,
      ∀ e' ∈ repOf (c', run c') w, e.level = l → e'.level = l → e.cap = e'.cap ∧ e.lv = e'.lv) :
    hits runs (fun c => UnboundAt lagrange skip pinned packing ω node leaf saltBits low S
        (fun w l => pluralityWords lagrange skip pinned packing ω node leaf saltBits low S run before runs w l
          (before w l c)) w l (c, run c)) ^ 2 ≤
      (classes (before w l) runs).length * n * Q * hits (Transfer.pairs runs runs) fun p =>
        before w l p.1 = before w l p.2 ∧
          (collide lagrange skip pinned packing ω node leaf saltBits low S true (p.1, run p.1) (p.2, run p.2)).isSome := by
  set shows := shownRows lagrange skip pinned packing ω node leaf saltBits low S run w l
  have few : ∀ c ∈ runs, hits (List.range n) (fun q => shows c q ≠ []) ≤ Q := fun c m => by
    obtain ⟨P, len, -, inP⟩ := placed c m
    have count : hits (List.range n) (fun q => q ∈ P) ≤ P.length := by
      unfold hits; convert count_mem_le (List.range n) List.nodup_range P using 3; exact decide_eq_decide.mpr Iff.rfl
    refine (hits.mono_mem _ fun q _ (h : shows c q ≠ []) => ?_).trans (count.trans len)
    obtain ⟨r, hr⟩ := List.exists_mem_of_ne_nil _ h
    obtain ⟨e, he, hl, rfl, -⟩ := mem_shownRows lagrange skip pinned packing ω node leaf saltBits low S run hr
    exact inP e he hl
  refine (Nat.pow_le_pow_left (hits.mono_mem runs fun c m h => ?_) 2).trans
    ((classWords_sq (before w l) shows n Q [] runs few).trans (Nat.mul_le_mul_left _ (hits.mono_mem _ fun p m h => ?_)))
  · obtain ⟨e, he, hl, op, ne⟩ := h
    obtain ⟨P, -, lt, inP⟩ := placed c m
    refine ⟨e.pos, lt _ (inP e he hl), e.row, ?_, ne⟩
    exact List.mem_map.mpr ⟨e, List.mem_filter.mpr ⟨he, by simp [hl, op]⟩, rfl⟩
  · obtain ⟨same, q, -, r, hr, r', hr', ne⟩ := h
    obtain ⟨m₁, m₂⟩ := (mem_pairs (xs := runs) (ys := runs)).mp m
    obtain ⟨e, he, hl, hq, op, rfl⟩ := mem_shownRows lagrange skip pinned packing ω node leaf saltBits low S run hr
    obtain ⟨e', he', hl', hq', op', rfl⟩ := mem_shownRows lagrange skip pinned packing ω node leaf saltBits low S run hr'
    obtain ⟨cap, lv⟩ := capped _ m₁ _ m₂ same e he e' he' hl hl'
    exact ⟨same, collide_of_entries lagrange skip pinned packing ω node leaf saltBits low S he he' (hl ▸ above)
      (hl.trans hl'.symm) cap lv (hq.trans hq'.symm) ne op op'⟩

/-- A count over pairs with seeds of an event that reads only the run is the seeds' number times its count. -/
theorem hits_pairs_fst {B C : Type} (xs : List B) (ys : List C) (G : B → Prop) :
    hits (Transfer.pairs xs ys) (fun d => G d.1) = hits xs G * ys.length := by
  unfold Transfer.pairs
  rw [hits.rows]
  refine (sum_two G _ ys.length 0 xs (fun b _ g => hits.all _ fun _ _ => g)
    (fun b _ g => hits.zero _ fun _ _ h => g h)).trans ?_
  simp

/-- **The unbound draws counted**: with seeds, where at every repetition and level above 0 each run's positions are
    placed (`placed`, among at most the level's queries, below 2^d) and its caps are capped (`capped`, one cap and level
    on one prefix), the unbound draws at the plurality words are at most the seeds' number times `unboundBound`.
    `unbound_count` at each repetition and level, every entry being of a level of the schedule. -/
theorem unbound_share (seeds : List (List (SessionCoins E S)))
    (placed : ∀ (w : Fin 2) (l : Nat), l ≠ 0 → ∀ c ∈ runs, ∃ P : List Nat,
      P.length ≤ ((schedule S.m).getD l noLevel).queries ∧ (∀ q ∈ P, q < 2 ^ ((schedule S.m).getD l noLevel).d) ∧
        ∀ e ∈ repOf (c, run c) w, e.level = l → e.pos ∈ P)
    (capped : ∀ (w : Fin 2) (l : Nat), l ≠ 0 → ∀ c ∈ runs, ∀ c' ∈ runs, before w l c = before w l c' →
      ∀ e ∈ repOf (c, run c) w, ∀ e' ∈ repOf (c', run c') w, e.level = l → e'.level = l →
        e.cap = e'.cap ∧ e.lv = e'.lv)
    (levels : ∀ c ∈ runs, ∀ (w : Fin 2), ∀ e ∈ repOf (c, run c) w, e.level < (schedule S.m).length) :
    (hits (Transfer.pairs runs seeds) (fun d => Unbound lagrange skip pinned packing ω node leaf saltBits low S
        (fun w l => pluralityWords lagrange skip pinned packing ω node leaf saltBits low S run before runs w l
          (before w l d.1)) (d.1, run d.1)) : ℝ) ≤
      seeds.length * unboundBound lagrange skip pinned packing ω node leaf saltBits low S run before runs := by
  set cells := Transfer.pairs (List.finRange 2) (List.range' 1 ((schedule S.m).length - 1))
  set at_ := fun (p : Fin 2 × Nat) => hits runs fun c => UnboundAt lagrange skip pinned packing ω node leaf saltBits
    low S (fun w l => pluralityWords lagrange skip pinned packing ω node leaf saltBits low S run before runs w l
      (before w l c)) p.1 p.2 (c, run c)
  have union : hits runs (fun c => Unbound lagrange skip pinned packing ω node leaf saltBits low S
      (fun w l => pluralityWords lagrange skip pinned packing ω node leaf saltBits low S run before runs w l
        (before w l c)) (c, run c)) ≤ (cells.map at_).sum := by
    refine (hits.mono_mem runs fun c m h => ?_).trans (hits.union runs cells _ at_ fun _ _ => le_refl _)
    obtain ⟨w, e, he, above, op, ne⟩ := h
    have lt := levels c m w e he
    refine ⟨(w, e.level), (mem_pairs (xs := List.finRange 2) (ys := List.range' 1 _)).mpr
      ⟨List.mem_finRange w, List.mem_range'_1.mpr ⟨by omega, by omega⟩⟩, e, he, rfl, op, ne⟩
  have pairs := hits_pairs_fst runs seeds fun c => Unbound lagrange skip pinned packing ω node leaf saltBits low S
    (fun w l => pluralityWords lagrange skip pinned packing ω node leaf saltBits low S run before runs w l
      (before w l c)) (c, run c)
  rw [pairs, Nat.cast_mul, mul_comm]
  refine mul_le_mul_of_nonneg_left ?_ (Nat.cast_nonneg _)
  refine ((Nat.cast_le (α := ℝ)).mpr union).trans ?_
  rw [Nat.cast_list_sum, List.map_map]
  refine List.sum_le_sum fun p mp => ?_
  obtain ⟨-, hl⟩ := (mem_pairs (xs := List.finRange 2) (ys := List.range' 1 _)).mp mp
  have above : p.2 ≠ 0 := by have := (List.mem_range'_1.mp hl).1; omega
  have sq := unbound_count lagrange skip pinned packing ω node leaf saltBits low S run before runs p.1 p.2 above _ _
    (placed p.1 p.2 above) (capped p.1 p.2 above)
  refine Real.le_sqrt_of_sq_le ?_
  have := (Nat.cast_le (α := ℝ)).mpr sq
  push_cast at this ⊢
  exact this

end count

end Constructions.FlockTyped
