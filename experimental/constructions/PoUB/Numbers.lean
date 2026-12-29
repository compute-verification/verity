import constructions.PoUB.Headline

/-! The digit sampler, which is fair, and the parameter point as a value of the headline. `digits B`
    opens every receipt of a window with no more receipts than samples, and otherwise draws one for
    each sample: a base-B digit of the closing coin, reduced modulo the number of receipts. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Common

/-- The positions a coin draws from U receipts with s samples. -/
def digits (B coin U s : Nat) : List Nat :=
  if U ≤ s then List.range U else (baseDigits B s coin).map (· % U)

/-- **The digit sampler is fair.** COUNT over the coins below B^s; no assumption. If a set of more than
    a/b of U receipts leaves the rest at most p/q of a digit's values (`per`), the coins whose sample
    misses the set are at most (p/q)^s of the coins, and none when every receipt is opened. -/
theorem digits_fair (S : Scheme) (D : Params) (B a b p q num den : Nat) (sample : S.sample = digits B)
    (reads : ∀ c < B ^ D.samples, read S c = c)
    (per : ∀ U w, D.samples < U → U ≤ D.cap → a * U < b * w → w ≤ U → q * ((U - w) * (B / U + 1)) ≤ p * B)
    (pow : p ^ D.samples * den ≤ num * q ^ D.samples) (pos : 0 < q) :
    Fair S D (List.range (B ^ D.samples)) a b num den := by
  intro U cap bad _ many
  have left := hits_compl (List.range U) bad
  rw [List.length_range] at left
  by_cases all : U ≤ D.samples
  · have some : 0 < hits (List.range U) bad := Nat.pos_of_ne_zero fun z => by rw [z] at many; omega
    obtain ⟨u,mu,bu⟩ : ∃ u ∈ List.range U, bad u := Classical.byContradiction fun no =>
      Nat.ne_of_gt some (hits.zero _ fun u m h => no ⟨u,m,h⟩)
    rw [hits.zero _ fun c _ h => h u (by rw [sample]; simp only [digits,all,↓reduceIte]; exact mu) bu]
    simp
  · have same : hits (List.range (B ^ D.samples)) (fun c => ∀ u ∈ S.sample (read S c) U D.samples, ¬bad u) ≤
        hits (List.range B) (fun d => ¬bad (d % U)) ^ D.samples := by
      rw [← hits_all_good,← baseDigits_uniform B D.samples fun l => ∀ d ∈ l, ¬bad (d % U)]
      refine hits.mono_mem _ fun c m h d md => ?_
      rw [reads c (List.mem_range.mp m),sample] at h
      simp only [digits,all,↓reduceIte] at h
      exact h _ (List.mem_map.mpr ⟨d,md,rfl⟩)
    have digit : hits (List.range B) (fun d => ¬bad (d % U)) ≤ (U - hits (List.range U) bad) * (B / U + 1) := by
      have Upos : 0 < U := by omega
      have wide : B ≤ (B / U + 1) * U := by
        have := Nat.div_add_mod B U
        have := Nat.mod_lt B Upos
        rw [Nat.add_mul,Nat.mul_comm (B / U) U]
        omega
      have block := hits_blocks U (fun r _ => ¬bad r) (B / U + 1)
      rw [sum_const,List.length_range] at block
      have prefix_ : hits (List.range B) (fun d => ¬bad (d % U)) ≤
          hits (List.range ((B / U + 1) * U)) (fun c => ¬bad (c % U)) := by
        obtain ⟨k,eq⟩ := Nat.exists_eq_add_of_le wide
        rw [eq,List.range_add,hits_append]
        exact Nat.le_trans (hits.mono _ fun d h => h) (Nat.le_add_right _ _)
      rw [block] at prefix_
      rw [Nat.mul_comm (B / U + 1)] at prefix_
      exact Nat.le_trans prefix_ (Nat.mul_le_mul_right _ (by omega))
    have one := per U (hits (List.range U) bad) (by omega) cap many (by omega)
    have g : q * hits (List.range B) (fun d => ¬bad (d % U)) ≤ p * B :=
      Nat.le_trans (Nat.mul_le_mul_left q digit) one
    have gs := Nat.pow_le_pow_left g D.samples
    rw [Nat.mul_pow,Nat.mul_pow] at gs
    rw [List.length_range]
    apply Nat.le_of_mul_le_mul_left (c := q ^ D.samples) _ (Nat.pow_pos pos)
    calc q ^ D.samples * (hits (List.range (B ^ D.samples)) _ * den)
        ≤ q ^ D.samples * (hits (List.range B) (fun d => ¬bad (d % U)) ^ D.samples * den) :=
          Nat.mul_le_mul_left _ (Nat.mul_le_mul_right den same)
      _ = (q ^ D.samples * hits (List.range B) (fun d => ¬bad (d % U)) ^ D.samples) * den := by rw [Nat.mul_assoc]
      _ ≤ (p ^ D.samples * B ^ D.samples) * den := Nat.mul_le_mul_right den gs
      _ = (p ^ D.samples * den) * B ^ D.samples := by rw [Nat.mul_assoc,Nat.mul_assoc,Nat.mul_comm den]
      _ ≤ (num * q ^ D.samples) * B ^ D.samples := Nat.mul_le_mul_right _ pow
      _ = q ^ D.samples * (num * B ^ D.samples) := by rw [Nat.mul_comm num,Nat.mul_assoc]

/-! The deployed parameters: digits of 64 bits, 1,024 samples a window, windows of at most 2^32 receipts,
    more than 2.71% wrong, an error of 2^-40. -/

/-- A set of more than 2.71% of at most 2^32 receipts leaves at most 97.30% of a 64-bit digit's
    values: 97.29% and the digit's bias modulo the number of receipts. -/
theorem per_point (U w : Nat) (cap : U ≤ 2 ^ 32) (many : 271 * U < 10000 * w) (le : w ≤ U) :
    10000 * ((U - w) * (2 ^ 64 / U + 1)) ≤ 9730 * 2 ^ 64 := by
  have h1 : 10000 * (U - w) ≤ 9729 * U := by omega
  have h2 := Nat.mul_le_mul_right (2 ^ 64 / U) h1
  have h3 : U * (2 ^ 64 / U) ≤ 2 ^ 64 := Nat.mul_div_le _ _
  have e : 10000 * ((U - w) * (2 ^ 64 / U + 1)) = 10000 * (U - w) * (2 ^ 64 / U) + 10000 * (U - w) := by
    rw [Nat.mul_add,Nat.mul_one,Nat.mul_add,Nat.mul_assoc]
  rw [e,Nat.mul_assoc 9729] at *
  have e32 : (2:Nat) ^ 32 = 4294967296 := by decide
  have e64 : (2:Nat) ^ 64 = 18446744073709551616 := by decide
  rw [e32] at cap
  rw [e64] at h3 ⊢
  generalize U * (2 ^ 64 / U) = x at h2 h3
  generalize 10000 * (U - w) * (2 ^ 64 / U) = y at h2 ⊢
  omega

/-- 0.9730^1024 ≤ 2^-40. -/
theorem pow_point : 9730 ^ 1024 * 2 ^ 40 ≤ 1 * 10000 ^ 1024 := by decide +kernel

set_option exponentiation.threshold 70000 in
/-- **The parameter point.** COUNT, any ONE prover, no hypothesis left: with 1,024 samples a window by
    64-bit digits and windows of at most 2^32 receipts, the runs accepted while more than 2.71% of the
    session's receipts are wrong are at most 2^-40 of the runs, for any number of windows. -/
theorem point (S : Scheme) (D : Params) (σ : Rounds.Execution.Strategy) (Cs : List (List Nat))
    (sample : S.sample = digits (2 ^ 64)) (width : S.coinWidth = 65536) (samples : D.samples = 1024)
    (cap : D.cap = 2 ^ 32) (long : Cs.length = 2 * D.windows + 1)
    (closing : ∀ t < D.windows, Cs.getD (2*t+2) [] = List.range ((2 ^ 64) ^ 1024)) :
    hits (vectors Cs) (fun v => verdict S D σ (coinsOf v) = some [true] ∧
      271 * ((List.range D.windows).map (receiptsOf S D σ v)).sum <
        10000 * ((List.range D.windows).map (wrong S D σ Cs v)).sum) * 2 ^ 40 ≤ (vectors Cs).length := by
  refine Nat.le_trans (headline S D σ Cs 271 10000 1 (2 ^ 40) long fun t lt => ?_) (by simp)
  rw [closing t lt]
  have fair := digits_fair S D (2 ^ 64) 271 10000 9730 10000 1 (2 ^ 40) sample
    (fun c lt => by
      rw [samples,← Nat.pow_mul] at lt
      unfold read
      rw [width]
      exact unword_word lt)
    (fun U w _ capU many le => per_point U w (cap ▸ capU) many le)
    (by rw [samples]; exact pow_point) (by decide)
  rw [samples] at fair
  exact fair

end Constructions.PoUB
