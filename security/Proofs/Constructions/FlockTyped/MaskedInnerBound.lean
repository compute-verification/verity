module

public import Proofs.Constructions.FlockTyped.InnerBound
public import Proofs.Constructions.FlockTyped.MaskedRepetitionSound
public import Proofs.Constructions.FlockTyped.MaskedCompleteness
public import Proofs.Constructions.FlockTyped.MaskedStrategy
import Proofs.Constructions.FlockTyped.OpeningLanesSum
import security.Proofs.Finite

/-! The cost of passing a masked repetition when the recovered pads
do not give a valid plain front and hidden opening. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Constructions.Common Code
open scoped NNReal

/-- The deployed inner draws, in the order used by the bound. Both
lists count each draw with its original multiplicity. -/
theorem everyInner_eq {F : Type} (elements : List F) :
    everyInner elements =
      (Transfer.pairs (Transfer.pairs (Transfer.pairs elements (draws elements 10)) elements)
        (seqs elements innerQueries)).map fun (((ε, γ), β), xs) =>
          (⟨ε, List.ofFn γ, β, xs⟩ : InnerCoins F) := by
  simp only [everyInner, seqs_draws elements 10, Transfer.pairs, List.map_flatMap,
    List.flatMap_assoc, List.flatMap_map, List.map_map, Function.comp_def]

variable {F Digest Draw Seed : Type} [Field F] [Fintype F] [DecidableEq F] [CharP F 2]
  [DecidableEq Digest] {S : Constraints} [NeZero (padCount S + innerPadding)]
  [Extension F] [Inhabited Digest]

/-- Recover one pad vector before any front challenges. For each fixed
front, count passes that fail after removing these pads. The table and
inner openings may be chosen after seeing all the challenges. -/
theorem masked_inner_bound (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (ω : ℕ → F) (padding : F)
    (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest)
    (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (inj : Function.Injective packing.bit)
    (point : ℕ → F) (low : F → ℕ)
    (coin : Codec F) (bits : ℕ) (digestCodec : Codec Digest) (width : ℕ)
    (prover : Strategy) (d : MaskedSessionResponse Digest F S)
    (shape : (maskedSessionPhase coin bits digestCodec width S).Shaped d)
    (link : LinkPoints F S) (second : Bool) (other : MaskedCoins F S) (fit : other.Fit)
    (entries : Draw → List (ℕ × (F × F) × List Bool × List Digest)) (runs : List Draw)
    (dom : Fin (2 ^ innerDepth (padCount S)) ↪ F) (points : ∀ j, dom j = point j)
    (fits : padCount S + innerPadding ≤ 2 ^ innerDepth (padCount S)) (δ : ℝ≥0)
    (radius : δ ≤ relativeUniqueDecodingRadius
      (ReedSolomon.code dom (padCount S + innerPadding) : Set (Fin (2 ^ innerDepth (padCount S)) → F)))
    (a : ℕ) (limit : ∀ m : ℕ, (m : ℝ≥0) < (1 - δ) * (2 ^ innerDepth (padCount S) : ℕ) → m ≤ a) :
    let sent := (maskedSessionPhase coin bits digestCodec width S).sent d prover
    let run := fun c : MaskedCoins F S =>
      if second then (sent ⟨link, other, c⟩).second else (sent ⟨link, c, other⟩).first
    let root := (run other).pads
    let depth := innerDepth (padCount S)
    let N := 2 ^ depth
    let saved := columnTable node leaf saltBits packing.bit root depth entries runs
    let read := savedColumn node leaf saltBits packing.bit root depth entries
    ∃ h : Fin (padCount S) → F, ∀ (elements : List F), elements.Nodup →
      (∀ v < N, hits elements (fun x => low x % N = v) * N = elements.length) →
      ∀ (rep : ℕ) (cap : List Digest) (links : Fin (2 * S.regions.length) → Claim F F S)
        (plain : RepetitionCoins F S) (pair : Wide F × Wide F)
        (_ : plain.opening.FitAt (hiddenSchedule S.m) S),
      let n := 10
      let pre := Transfer.pairs (Transfer.pairs elements (draws elements n)) elements
      let queries := seqs elements innerQueries
      ∀ (answer : F → (Fin n → F) → Seed → Option (F × List Bool))
        (seeds : F → (Fin n → F) → List Seed),
      hits (everyInner elements) (fun i =>
        let ε := i.sacrifice
        let γ := fun j : Fin 10 => i.batch.getD j.val i.β
        let js := columnsAt (k := padCount S) low i.columns
        let c : MaskedCoins F S := ⟨plain, pair, i⟩
        let r := run c
        ∃ (x : Draw) (o : MaskedOpenings Digest F) (τ : F) (s : List Bool),
          let test := checkMaskedRepetition lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low
            S rep cap links r c o
          let u := cover h r.covered
          let f := checkFront lagrange skip pinned packing S (fun i => (links i).lift) u.zerocheck u.lincheck u.ringSwitch plain
          let opening := checkHidden ω packing.pack low padding node leaf saltBits S rep cap f.1 u.opening c.opening o.table
          Hold test.1 ∧ test.2 = true ∧
          ¬ (f.2.2.Holds ∧ Hold f.2.1 ∧ Hold opening.1 ∧ Hold opening.2.1 ∧ opening.2.2 = true) ∧
          savedOpening (fun z : F × List Bool => tauLeaf (packing.bit z.1) z.2) r.inner.sealed
            (answer ε γ) (seeds ε γ) = some (τ, s) ∧
          HashCollision.between (fun z : Word × List Bool => tauLeaf z.1 z.2)
            (packing.bit o.inner.τ, o.inner.salt) (packing.bit τ, s) = none ∧
          js.zip (o.inner.columns.zip (o.inner.salts.zip o.inner.paths)) ⊆ entries x ∧
          (∀ j < N, (read [x] j).isSome = true → read runs j ≠ none) ∧
          columnCollision node leaf saltBits packing.bit root depth saved js o.inner = none) * N ^ innerQueries ≤
        (N + 3) * elements.length ^ (n + 1) * queries.length * N ^ innerQueries +
          pre.length * (elements.length * a) ^ innerQueries := by
  intro sent run root depth N saved read
  obtain ⟨h, bound⟩ := inner_bound (S := S) (Seed := Seed) node leaf tauLeaf saltBits packing.bit inj point low
    root entries runs dom points fits δ radius a limit
  refine ⟨h, ?_⟩
  intro elements nodup uniform rep cap links plain pair sizes n pre queries answer seeds
  obtain ⟨covered, repeated, ρ, σ, digest, response, order⟩ :=
    masked_inner_choices coin bits digestCodec width prover d shape link second other fit plain pair sizes
  have fixed (ε : F) (γ : Fin n → F) (β : F) (xs : List F)
      (mem : (((ε, γ), β), xs) ∈ Transfer.pairs pre queries) :
      run ⟨plain, pair, ε, List.ofFn γ, β, xs⟩ =
        ⟨root, covered, repeated, ρ ε, σ ε, digest ε γ, response ε γ β⟩ := by
    obtain ⟨_, _, hm⟩ := List.mem_flatMap.mp mem
    obtain ⟨ys, hy, eq⟩ := List.mem_map.mp hm
    have hx : xs ∈ seqs elements innerQueries := (show ys = xs from congrArg Prod.snd eq) ▸ hy
    rw [seqs_draws] at hx
    obtain ⟨q, _, rfl⟩ := List.mem_map.mp hx
    exact order ε γ β q
  rw [everyInner_eq, hits_map]
  simp only [getD_ofFn]
  let rows := maskedRows lagrange skip pinned packing links covered repeated plain pair
  by_cases valid : h (Slot.product : Slot S).index = h (Slot.a : Slot S).index * h (Slot.b : Slot S).index ∧
      ∀ e ∈ rows, e.1.eval h = e.2.eval h
  · rw [hits.zero _ ?_, zero_mul]
    · exact Nat.zero_le _
    rintro ⟨⟨⟨ε, γ⟩, β⟩, xs⟩ mem event
    rw [fixed ε γ β xs mem] at event
    obtain ⟨x, o, τ, s, eqs, ok, bad, _⟩ := event
    exact bad (maskedRepetition_sound_of_rows lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low rep cap links ⟨root, covered, repeated, ρ ε, σ ε, digest ε γ, response ε γ β⟩
      ⟨plain, pair, ε, List.ofFn γ, β, xs⟩ o h valid.1 eqs ok valid.2)
  · have cost := bound elements nodup uniform rows repeated ρ σ digest answer seeds response valid
    refine (Nat.mul_le_mul_right _ (hits.mono_mem _ ?_)).trans cost
    rintro ⟨⟨⟨ε, γ⟩, β⟩, xs⟩ mem event
    rw [fixed ε γ β xs mem] at event
    obtain ⟨x, o, τ, s, eqs, ok, _, rest⟩ := event
    have inner := checkMaskedRepetition_inner lagrange skip pinned packing ω padding node leaf tauLeaf saltBits
      point low rep cap links ⟨root, covered, repeated, ρ ε, σ ε, digest ε γ, response ε γ β⟩
      ⟨plain, pair, ε, List.ofFn γ, β, xs⟩ o eqs ok
    exact ⟨x, o.inner, τ, s, inner.1, inner.2, rest⟩

end Constructions.FlockTyped
