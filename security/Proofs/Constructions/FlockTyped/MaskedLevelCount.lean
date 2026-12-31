module

public import Proofs.Constructions.FlockTyped.MaskedBlocks
public import Proofs.Constructions.FlockTyped.MaskedTerminalOrder
public import Proofs.Constructions.FlockTyped.OpeningSuffixRows

/-! Transfer a conditional opening count to the actual parsed session. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {F Digest T : Type} [Field F] [Extension F] [DecidableEq F] [DecidableEq Digest]
  {S : Constraints}
  (coin : Codec F) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (ω : ℕ → F) (padding : F)
  (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
  (saltBits : ℕ) (low : F → ℕ) (rad : ℕ → ℕ)

/-- Test an event on the claims entering and leaving the lanes. Only
authenticated openings outside the row recovery errors contribute. -/
def HiddenLevelError (event : (ℕ → Prop) → (ℕ → Prop) → Prop)
    (rep : ℕ) (cap : List Digest) (b : Batched F F S)
    (k : HiddenCoins F) (r : HiddenResponse Digest F F) (o : Openings Digest)
    (pool : ℕ → List (Entry Digest)) : Prop :=
  let sch := hiddenSchedule S.m
  let lv := fun j => sch.getD j noLevel
  let size := fun j => 2 ^ (lv j).lanes + if j = 0 then extraLanes else 0
  let levels := checkedLevels low sch cap (r.folds.modifyHead fun f => {f with rounds := []}) k.opening
  let word := hiddenWord node leaf saltBits S cap r pool
  (checkHidden ω packing.pack low padding node leaf saltBits S rep cap b r k o).2.2 = true ∧
    (∀ j < sch.length, ¬ rowDisagrees node leaf saltBits (lv j) (size j) j (pool j) (entries levels o)) ∧
    event (HiddenDoomed packing ω low padding S rep rad word b r k o)
      (HiddenLanesDoomed packing ω low padding S rep rad word b r k o)

def SessionLevelError (event : (ℕ → Prop) → (ℕ → Prop) → Prop)
    (second : Bool) (c : MaskedSessionCoins F S)
    (m : MaskedSessionResponse Digest F S) (pool : ℕ → List (Entry Digest)) : Prop :=
  let k := if second then c.second else c.first
  let u := if second then m.second else m.first
  let o := if second then m.openings.2 else m.openings.1
  let b := openingBasis lagrange skip pinned packing (link S c.points) u.covered k.plain
  HiddenLevelError packing ω padding node leaf saltBits low rad event (if second then 1 else 0)
    m.root b k.opening u.covered.opening o.table pool

/-- It suffices to count distinct challenges admitting a continuation.
Take only parsed transcripts in the event, so the proof never assumes
that an arbitrary prover supplies all messages. -/
theorem masked_level_count {Op : Nat → Type} {Blind : Type} {w : Nat}
    (D : CircuitDescription Op) (commit : Commitment Blind w)
    (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (σ : Strategy) (d : MaskedSessionResponse Digest F (constraints s))
    (shape : (maskedSessionPhase coin bits digest width (constraints s)).Shaped d)
    (elements : List F) (second : Bool) (root : List (Entry Digest))
    (later : Bool × Fin (levelsAt (constraints s).m - 1) →
      MaskedSessionCoins F (constraints s) → List (Entry Digest))
    (fixed : ∀ i a b, sameSessionPrefix i.1 i.2.val a b → later i a = later i b)
    (event : (ℕ → Prop) → (ℕ → Prop) → Prop) (ts : List T) (cost depth : ℕ)
    (read : OpeningCoins F → T → Prop) (prior : OpeningCoins F → OpeningCoins F → Prop)
    (blocks : InBlocks (everyOpening elements (hiddenSchedule (constraints s).m) (constraints s)) ts
      fun f => (∀ t, read (f t) t) ∧ ∀ t u, prior (f t) (f u))
    (past : ∀ a b : HiddenCoins F, a.pair = b.pair → prior a.opening b.opening →
      ∀ j < depth, sameCapPrefix j a b)
    (few : ∀ {ι : Type} (cap : List Digest) (basis : Batched F F (constraints s))
      (pool : ι → ℕ → List (Entry Digest)) (c : ι → HiddenCoins F)
      (r : ι → HiddenResponse Digest F F) (o : ι → Openings Digest),
      (∀ x, (c x).opening.FitAt (hiddenSchedule (constraints s).m) (constraints s)) →
      (∀ x, (r x).Shaped (constraints s).m) →
      (∀ x y, (c x).pair = (c y).pair ∧ prior (c x).opening (c y).opening) →
      (∀ x y j, j ≤ depth → pool x j = pool y j) →
      (∀ x y, (hiddenOpeningPhase coin bits digest width (constraints s).m).Follows (c x) (c y) (r x) (r y)) →
      (∀ x, HiddenLevelError packing ω padding node leaf saltBits low rad event (if second then 1 else 0)
        cap basis (c x) (r x) (o x) (pool x)) →
      hits ts (fun t => ∃ x, read (c x).opening t) ≤ cost) :
    let cs := everyMaskedSession elements (constraints s)
    let run := maskedRunResponse coin bits digest width D commit constraints s σ
    hits cs (fun c => ∃ m, run c = some m ∧
      SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad event second c m
        (maskedPools root later c second)) * ts.length ≤ cs.length * cost := by
  intro cs run
  refine (masked_session_blocks elements (constraints s) blocks second).count _ _ ?_
  intro f h mem
  let S := constraints s
  let sent := fun t => (maskedSessionPhase coin bits digest width S).sent d σ (f t)
  let k := fun t => if second then (f t).second else (f t).first
  let m := fun t => if second then (sent t).second else (sent t).first
  let o := fun t => (if second then (sent t).openings.2 else (sent t).openings.1).table
  let pool := fun t => maskedPools root later (f t) second
  let basis := fun t => openingBasis lagrange skip pinned packing (link S (f t).points) (m t).covered (k t).plain
  let err := fun t => SessionLevelError lagrange skip pinned packing ω padding node leaf saltBits low rad
    event second (f t) (sent t) (pool t)
  refine (hits.mono_mem ts (c := err) ?_).trans ?_
  · rintro t _ ⟨msg, parsed, bad⟩
    have e := masked_sent_reads coin bits digest width D commit constraints s σ (f t) d msg shape parsed
    rw [← e] at bad
    exact bad
  refine hits_of_some _ _ _ ?_
  intro t ht bad
  let I := {x // x ∈ ts ∧ err x}
  let base : I := ⟨t, ht, bad⟩
  have fit (x : I) : (f x.val).Fit := fit_maskedSession (mem _ x.property.1)
  have order (x y : I) := masked_opening_order coin bits digest width σ d second _ _
    (fit x) (fit y) (h.1 x.val y.val).1 (h.1 x.val y.val).2.1 (h.1 x.val y.val).2.2.1
  refine (hits.mono_mem ts ?_).trans (few (sent t).root (basis t) (fun x : I => pool x.val)
    (fun x => (k x.val).opening) (fun x => (m x.val).covered.opening) (fun x => o x.val)
    ?_ ?_ (fun x y => ⟨(h.1 x.val y.val).2.2.2, h.2.2 x.val y.val⟩) ?_
    (fun x y => (order x y).2.2) ?_)
  · intro u hu e
    exact ⟨⟨u, hu, e⟩, h.2.1 u⟩
  · intro x
    have fk : (k x.val).Fit := by
      cases second
      · exact (fit x).1
      · exact (fit x).2
    exact fk.1
  · intro x
    have ok : (maskedSessionPhase coin bits digest width S).Shaped (sent x.val) :=
      Phase.fill_shaped _ d _ shape
    have both := (maskedSessionPhase_shaped coin bits digest width _ _).mp ok
    cases second
    · exact both.1
    · exact both.2
  · intro x y j hj
    cases j with
    | zero => rfl
    | succ j =>
      simp only [pool, maskedPools]
      split
      · obtain ⟨pts, earlier, front, pair⟩ := h.1 x.val y.val
        exact fixed _ _ _ ⟨pts, earlier, front, past (k x.val).opening (k y.val).opening pair
          (h.2.2 _ _) j (by omega)⟩
      · rfl
  · intro x
    obtain ⟨pts, _, front, _⟩ := h.1 t x.val
    have rootEq : (sent t).root = (sent x.val).root :=
      (masked_sent_order coin bits digest width σ d _ _ (fit base) (fit x) pts).1
    have basisEq : basis t = basis x.val := by
      unfold basis
      rw [pts]
      exact openingBasis_congr lagrange skip pinned packing _ _ _ _ _ (order base x).2.1 front
    rw [rootEq, basisEq]
    exact x.property.2

end Constructions.FlockTyped
