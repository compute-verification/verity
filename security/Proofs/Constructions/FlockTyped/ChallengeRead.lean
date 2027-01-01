module

public import Proofs.Constructions.FlockTyped.MaskedCoins

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Rounds

/-- Closure under splicing makes membership in the image a pointwise test.
Each position can use a different witness. -/
theorem Mixes.exists_iff {X : Type} {w : X → List Message} {fit : X → Prop}
    (mix : Mixes w fit) (base : X) (ok : fit base) (ms : List Message) :
    (∃ x, fit x ∧ w x = ms) ↔ ms.length = (w base).length ∧
      ∀ i < ms.length, ∃ x, fit x ∧ (w x)[i]? = ms[i]? := by
  constructor
  · rintro ⟨x, hx, rfl⟩
    exact ⟨mix.1 x base hx ok, fun _ _ => ⟨x, hx, rfl⟩⟩
  rintro ⟨size, each⟩
  have build (n : ℕ) (hn : n ≤ ms.length) :
      ∃ x, fit x ∧ ∀ i < n, (w x)[i]? = ms[i]? := by
    induction n with
    | zero => exact ⟨base, ok, by simp⟩
    | succ n ih =>
      obtain ⟨x, hx, done⟩ := ih (by omega)
      obtain ⟨y, hy, next⟩ := each n hn
      obtain ⟨z, hz, eq⟩ := mix.2 x y hx hy n
      refine ⟨z, hz, ?_⟩
      intro i hi
      have len : ((w x).take n).length = n := by
        rw [List.length_take, mix.1 x base hx ok, ← size, Nat.min_eq_left (by omega)]
      rw [eq]
      by_cases lt : i < n
      · rw [List.getElem?_append_left (by omega), List.getElem?_take_of_lt lt]
        exact done i lt
      · rw [show i = n by omega, List.getElem?_append_right len.le, len, Nat.sub_self,
          List.getElem?_drop, Nat.add_zero]
        exact next
  obtain ⟨x, hx, all⟩ := build ms.length le_rfl
  refine ⟨x, hx, List.ext_getElem? fun i => ?_⟩
  by_cases h : i < ms.length
  · exact all i h
  · rw [List.getElem?_eq_none (by rw [mix.1 x base hx ok, ← size]; omega),
      List.getElem?_eq_none (by omega)]

/-- A possible prefix has the same local characterization as a full list. -/
theorem Mixes.prefix_iff {X : Type} {w : X → List Message} {fit : X → Prop}
    (mix : Mixes w fit) (base : X) (ok : fit base) (ms : List Message) :
    (∃ x, fit x ∧ (w x).take ms.length = ms) ↔ ms.length ≤ (w base).length ∧
      ∀ i < ms.length, ∃ x, fit x ∧ (w x)[i]? = ms[i]? := by
  constructor
  · rintro ⟨x, hx, eq⟩
    have len := congrArg List.length eq
    rw [List.length_take, mix.1 x base hx ok] at len
    refine ⟨by omega, fun i hi => ⟨x, hx, ?_⟩⟩
    exact (List.getElem?_take_of_lt hi).symm.trans (congrArg (fun xs => xs[i]?) eq)
  rintro ⟨le, each⟩
  have valid : ∃ x, fit x ∧ w x = ms ++ (w base).drop ms.length := by
    apply (mix.exists_iff base ok _).mpr
    refine ⟨by simp only [List.length_append, List.length_drop]; omega, ?_⟩
    intro i _
    by_cases lt : i < ms.length
    · rw [List.getElem?_append_left lt]
      exact each i lt
    · refine ⟨base, ok, ?_⟩
      rw [List.getElem?_append_right (not_lt.mp lt), List.getElem?_drop, Nat.add_sub_of_le (not_lt.mp lt)]
  obtain ⟨x, hx, eq⟩ := valid
  exact ⟨x, hx, by rw [eq, List.take_left]⟩

/-- The honest prover's existing reader is exact on precisely the
prefixes whose individual messages are possible at their positions. -/
theorem completeMaskedCoins_iff {E : Type} [OfNat E 0] (coin : Codec E) (bits : Nat)
    (long : ∀ e, (coin.encode e).length = bits) (back : ∀ e, coin.decode (coin.encode e) = some e)
    (S : Constraints) (ms : List Message) :
    let c := completeMaskedCoins coin bits S ms.flatten
    c.Fit ∧ (maskedSessionDraws coin bits c).take ms.length = ms ↔
      ms.length ≤ drawCount (maskedSessionTurns S bits) ∧
        ∀ i < ms.length, ∃ x : MaskedSessionCoins E S, x.Fit ∧ (maskedSessionDraws coin bits x)[i]? = ms[i]? := by
  let z := zeroMaskedCoins (E := E) S
  have hz : z.Fit := zeroMaskedCoins_fit _
  rw [← drawsIn_length, masked_draws_back coin bits S z hz,
    ← (mixes_maskedSession coin bits S).prefix_iff z hz]
  constructor
  · exact fun h => ⟨_, h⟩
  · rintro ⟨x, hx, eq⟩
    obtain ⟨y, hy, out, read⟩ := completeMaskedCoins_mixed coin bits long back S x hx ms.length
    rw [eq] at read out
    rw [read, out, List.take_left]
    exact ⟨hy, rfl⟩

end Constructions.FlockTyped
