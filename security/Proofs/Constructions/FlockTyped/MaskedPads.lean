module

public import Proofs.Constructions.FlockTyped.MaskedInnerDraws
public import Proofs.Constructions.FlockTyped.MaskedInnerBound
public import Proofs.Constructions.FlockTyped.MaskedCount
public import Proofs.Constructions.FlockTyped.CompletenessAt
import security.Proofs.Counting

/-! Bound invalid pads on the same sessions used for extraction. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Code
open _root_.Flock (F128)
open scoped NNReal

variable {Digest : Type} [DecidableEq Digest] {S : Constraints}

local notation "Session" => MaskedSessionCoins F128 S
local notation "Reply" => MaskedSessionResponse Digest F128 S

/-- Failed reruns occupy their original positions but contribute no columns. -/
def padEntries (second : Bool) (read : Session → Option Reply) (c : Session) :=
  (read c).elim [] fun m =>
  let k := if second then c.second else c.first
  let o := if second then m.openings.2 else m.openings.1
  (columnsAt (k := padCount S) low k.inner.columns).zip
    (o.inner.columns.zip (o.inner.salts.zip o.inner.paths))

/-- Only the column pool must be fixed before the front. Openings of
the sealed value may be collected after the sacrifice and batch draws. -/
def PadsRecovered (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (second : Bool)
    (sent : Session → Reply) (read : Session → Option Reply)
    (pool : LinkPoints F128 S → MaskedCoins F128 S → List Session)
    (seals : LinkPoints F128 S → MaskedCoins F128 S → RepetitionCoins F128 S →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (Option (F128 × List Bool)))
    (c : Session) : Prop :=
  let other := if second then c.first else c.second
  let k := if second then c.second else c.first
  let m := sent c
  let base := sent ⟨c.points, other, other⟩
  let root := (if second then base.second else base.first).pads
  let u := if second then m.second else m.first
  let o := if second then m.openings.2 else m.openings.1
  let depth := innerDepth (padCount S)
  let runs := pool c.points other
  let entries := padEntries second read
  let read := savedColumn node leaf saltBits packing.bit root depth entries
  let saved := columnTable node leaf saltBits packing.bit root depth entries runs
  let js := columnsAt (k := padCount S) low k.inner.columns
  let γ := fun j : Fin 10 => k.inner.batch.getD j.val k.inner.β
  ∃ τ s, savedOpening (fun z : F128 × List Bool => tauLeaf (packing.bit z.1) z.2)
      u.inner.sealed id (seals c.points other k.plain k.pair k.inner.sacrifice γ) = some (τ, s) ∧
    HashCollision.between (fun z : Word × List Bool => tauLeaf z.1 z.2)
      (packing.bit o.inner.τ, o.inner.salt) (packing.bit τ, s) = none ∧
    (∀ j < 2 ^ depth, (read [c] j).isSome = true → read runs j ≠ none) ∧
    columnCollision node leaf saltBits packing.bit root depth saved js o.inner = none

def padCost (S : Constraints) (elements : List F128) (a : ℕ) :=
  let N := 2 ^ innerDepth (padCount S)
  let pre := Transfer.pairs (Transfer.pairs elements (draws elements 10)) elements
  let queries := seqs elements innerQueries
  ((N + 3) * elements.length ^ 11 * queries.length * N ^ innerQueries +
    pre.length * (elements.length * a) ^ innerQueries) / N ^ innerQueries

private theorem fit_innerSession (second : Bool) (points : LinkPoints F128 S)
    (other : MaskedCoins F128 S) (fit : other.Fit) (plain : RepetitionCoins F128 S)
    (sizes : plain.opening.FitAt (hiddenSchedule S.m) S) (pair : Wide F128 × Wide F128)
    {elements : List F128} {i : InnerCoins F128} (hi : i ∈ everyInner elements) :
    (innerSession second points other plain pair i).Fit := by
  simp only [everyInner, List.mem_flatMap, List.mem_map] at hi
  obtain ⟨ε, _, b, hb, β, _, cs, hc, rfl⟩ := hi
  have fit' : (⟨plain, pair, ε, b, β, cs⟩ : MaskedCoins F128 S).Fit :=
    ⟨sizes, ((mem_seqs _).mp hb).1, ((mem_seqs _).mp hc).1⟩
  cases second
  · exact ⟨fit', fit⟩
  · exact ⟨fit, fit'⟩

/-- Choose the pads once for each link and other repetition. Any passing
session with inconsistent pads either lacks recovery evidence or is
charged to the inner argument's algebraic bound. -/
theorem masked_pad_count [Inhabited Digest]
    (coin : Codec F128) (bits : ℕ) (digest : Codec Digest) (width : ℕ)
    (padding : F128) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F128)
    (second : Bool) (σ : Strategy) (d : Reply)
    (shape : (maskedSessionPhase coin bits digest width S).Shaped d)
    (read : Session → Option Reply)
    (pool : LinkPoints F128 S → MaskedCoins F128 S → List Session)
    (seals : LinkPoints F128 S → MaskedCoins F128 S → RepetitionCoins F128 S →
      Wide F128 × Wide F128 → F128 → (Fin 10 → F128) → List (Option (F128 × List Bool)))
    (dom : Fin (2 ^ innerDepth (padCount S)) ↪ F128) (points : ∀ j, dom j = point j)
    (fits : padCount S + innerPadding ≤ 2 ^ innerDepth (padCount S)) (δ : ℝ≥0)
    (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin (2 ^ innerDepth (padCount S)) → F128)))
    (a : ℕ) (limit : ∀ m : ℕ, (m : ℝ≥0) < (1 - δ) * (2 ^ innerDepth (padCount S) : ℕ) → m ≤ a)
    (elements : List F128) (nodup : elements.Nodup)
    (uniform : ∀ v < 2 ^ innerDepth (padCount S),
      hits elements (fun x => low x % 2 ^ innerDepth (padCount S) = v) *
        2 ^ innerDepth (padCount S) = elements.length) :
    let cs := everyMaskedSession elements S
    let sent := (maskedSessionPhase coin bits digest width S).sent d σ
    ∃ pads, hits cs (fun c =>
      let m := sent c
      let k := if second then c.second else c.first
      let u := if second then m.second else m.first
      let o := if second then m.openings.2 else m.openings.1
      let test := checkMaskedRepetition lagrange skip pinned packing omega padding node leaf tauLeaf
        saltBits point low S (if second then 1 else 0) m.root (link S c.points) u k o
      read c = some m ∧ Hold test.1 ∧ test.2 = true ∧ InvalidPads second pads c m ∧
        PadsRecovered node leaf tauLeaf saltBits second sent read pool seals c) *
      (everyInner elements).length ≤ cs.length * padCost S elements a := by
  classical
  intro cs sent
  let : NeZero (padCount S + innerPadding) := ⟨by unfold innerPadding; omega⟩
  have inj : Function.Injective packing.bit :=
    (show Function.LeftInverse packing.pack packing.bit from packing_facts.pack_bit).injective
  have localBound := fun p (other : MaskedCoins F128 S) (fit : other.Fit) =>
    masked_inner_bound (Seed := Option (F128 × List Bool)) lagrange skip pinned packing omega padding
      node leaf tauLeaf saltBits inj point low coin bits digest width σ d shape p second other fit
      (padEntries second read) (pool p other) dom points fits δ radius a limit
  let pads := fun p (other : MaskedCoins F128 S) =>
    if h : other.Fit then Classical.choose (localBound p other h) else fun _ => 0
  refine ⟨pads, session_inner_count elements second _ _ ?_⟩
  intro p other fit plain pair sizes
  have bound := Classical.choose_spec (localBound p other fit) elements nodup uniform
    (if second then 1 else 0) (sent ⟨p, other, other⟩).root (link S p) plain pair sizes
    (fun _ _ => id) (seals p other plain pair)
  refine (hits.mono_mem _ ?_).trans ((Nat.le_div_iff_mul_le (by positivity)).mpr bound)
  intro i hi
  let c := innerSession second p other plain pair i
  have hc := fit_innerSession second p other fit plain sizes pair hi
  have root : (sent c).root = (sent ⟨p, other, other⟩).root :=
    (masked_sent_order coin bits digest width σ d c ⟨p, other, other⟩ hc ⟨fit, fit⟩
      (by cases second <;> rfl)).1
  have hp : pads p other = Classical.choose (localBound p other fit) := dite_eq_left fit
  rintro ⟨parsed, holds, ok, invalid, τ, salt, found, distinct, saved, clean⟩
  let o := if second then (sent c).openings.2 else (sent c).openings.1
  refine ⟨c, o, τ, salt, ?_, ?_, ?_, ?_, ?_, ?_, ?_, ?_⟩
  · rw [← root]
    cases second <;> simpa only [o, c, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using holds
  · rw [← root]
    cases second <;> simpa only [o, c, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using ok
  · rw [← hp]
    cases second <;> simpa only [InvalidPads, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using invalid
  · cases second <;> simpa only [innerSession, sent, Bool.false_eq_true, ↓reduceIte] using found
  · cases second <;> simpa only [o, c, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using distinct
  · change read c = some (sent c) at parsed
    rw [padEntries, parsed]
    cases second <;> exact List.Subset.refl _
  · cases second <;> simpa only [c, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using saved
  · cases second <;> simpa only [o, c, innerSession, sent, Bool.false_eq_true, ↓reduceIte] using clean

end Constructions.FlockTyped.Deployed
