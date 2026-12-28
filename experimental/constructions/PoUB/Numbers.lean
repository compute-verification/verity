import constructions.PoUB.Headline

/-! A sampler that is fair, and the deployed parameter point as a value of the headline.

    The sampler `digits B` opens every receipt of a window with no more receipts than samples, and
    otherwise draws one receipt for each sample: a base-B digit of the closing coin, reduced modulo
    the number of receipts. Its coins are the numbers below B^s. `digits_fair` counts its misses;
    `point` is the count at 2^64-ary digits, 1,024 samples, windows of at most 2^32 receipts. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity

/-- The positions a coin draws from U receipts with s samples. -/
def digits (B coin U s : Nat) : List Nat :=
  if U ≤ s then List.range U else (List.range s).map fun j => coin / B ^ j % B % U

/-- The numbers below M·B, by their last base-B digit and the rest. -/
private theorem hits_blocks (B : Nat) (G Q : Nat → Prop) : ∀ M : Nat,
    hits (List.range (M * B)) (fun c => G (c % B) ∧ Q (c / B)) = hits (List.range B) G * hits (List.range M) Q
  | 0 => by simp [hits]
  | M+1 => by
    by_cases pos : B = 0
    · subst pos; simp [hits]
    have pos : 0 < B := Nat.pos_of_ne_zero pos
    have block : hits ((List.range B).map (M * B + ·)) (fun c => G (c % B) ∧ Q (c / B)) =
        hits (List.range B) fun d => G d ∧ Q M := by
      rw [hits_map]
      refine Nat.le_antisymm (hits_mem _ _ _ fun d m h => ?_) (hits_mem _ _ _ fun d m h => ?_)
      all_goals
        have lt := List.mem_range.mp m
        have e1 : (M * B + d) % B = d := by rw [Nat.mul_comm,Nat.mul_add_mod,Nat.mod_eq_of_lt lt]
        have e2 : (M * B + d) / B = M := by
          rw [Nat.mul_comm,Nat.mul_add_div pos,Nat.div_eq_of_lt lt,Nat.add_zero]
        simp only [e1,e2] at h ⊢
        exact h
    have last : hits (List.range B) (fun d => G d ∧ Q M) = hits (List.range B) G * (open Classical in if Q M then 1 else 0) := by
      by_cases q : Q M
      · simp only [q,and_true,ite_true,Nat.mul_one]
      · simp only [q,and_false,ite_false,Nat.mul_zero]
        exact hits_none _ _ fun _ _ h => h
    rw [Nat.succ_mul,List.range_add,hits_append,hits_blocks B G Q M,block,last,List.range_succ,hits_append,
      hits_cons,Nat.mul_add,Nat.mul_add]
    simp [hits]

/-- The coins below B^s all of whose first s digits are good are the good digits to the power s. -/
private theorem hits_digits (B : Nat) (G : Nat → Prop) : ∀ s : Nat,
    hits (List.range (B ^ s)) (fun c => ∀ j < s, G (c / B ^ j % B)) = hits (List.range B) G ^ s
  | 0 => by simp [hits]
  | s+1 => by
    rw [Nat.pow_succ,Nat.pow_succ,← hits_digits B G s,Nat.mul_comm (hits _ _),← hits_blocks B G _ (B ^ s)]
    refine congrArg (hits _) (funext fun c => propext ⟨fun h => ⟨?_,fun j lt => ?_⟩,fun ⟨h0,h⟩ j lt => ?_⟩)
    · simpa using h 0 (Nat.succ_pos s)
    · have := h (j+1) (Nat.succ_lt_succ lt)
      rwa [Nat.pow_succ,Nat.mul_comm,← Nat.div_div_eq_div_mul] at this
    · cases j with
      | zero => simpa using h0
      | succ j =>
        have := h j (Nat.lt_of_succ_lt_succ lt)
        rwa [Nat.pow_succ,Nat.mul_comm (B ^ j),← Nat.div_div_eq_div_mul]

/-- A word read back, when it fits its width. -/
theorem unword_word : ∀ (w c : Nat), c < 2 ^ w → unword (word w c) = c
  | 0, c, lt => by simp at lt; subst lt; rfl
  | w+1, c, lt => by
    have ih := unword_word w (c / 2) (by rw [Nat.div_lt_iff_lt_mul (by decide)]; rwa [Nat.pow_succ] at lt)
    have shift : word (w+1) c = c.testBit 0 :: word w (c / 2) := by
      simp only [word,List.range_succ_eq_map,List.map_cons,List.map_map]
      congr 1
      refine List.map_congr_left fun i _ => ?_
      simp [Nat.testBit_succ]
    rw [shift]
    simp only [unword,List.foldr_cons] at ih ⊢
    rw [ih,Nat.testBit_zero]
    by_cases odd : c % 2 = 1 <;> simp [odd] <;> omega

/-- **The digit sampler is fair.** COUNT over the coins below B^s; no assumption. If a set of more
    than a/b of U receipts leaves the rest at most p/q of a digit's B values (`per`, a fact of the
    numbers), the coins whose sample misses the set are at most (p/q)^s of the coins; and none
    misses it when every receipt is opened. -/
theorem digits_fair (S : Scheme) (D : Session) (B a b p q num den : Nat) (sample : S.sample = digits B)
    (reads : ∀ c < B ^ D.samples, read S c = c)
    (per : ∀ U w, D.samples < U → U ≤ D.cap → a * U < b * w → w ≤ U → q * ((U - w) * (B / U + 1)) ≤ p * B)
    (pow : p ^ D.samples * den ≤ num * q ^ D.samples) (pos : 0 < q) :
    Fair S D (List.range (B ^ D.samples)) a b num den := by
  intro U cap bad _ many
  have left : hits (List.range U) (fun u => ¬bad u) + hits (List.range U) bad ≤ U := by
    have := hits_exclusive (List.range U) (fun u => ¬bad u) bad fun u h => h.1 h.2
    have := hits_le_length (List.range U) fun u => ¬bad u ∨ bad u
    simp at this
    omega
  by_cases all : U ≤ D.samples
  · have some : 0 < hits (List.range U) bad := Nat.pos_of_ne_zero fun z => by rw [z] at many; omega
    obtain ⟨u,mu,bu⟩ : ∃ u ∈ List.range U, bad u := Classical.byContradiction fun no =>
      Nat.ne_of_gt some (hits_none _ _ fun u m h => no ⟨u,m,h⟩)
    rw [hits_none _ _ fun c _ h => h u (by rw [sample]; simp only [digits,all,↓reduceIte]; exact mu) bu]
    simp
  · have same : hits (List.range (B ^ D.samples)) (fun c => ∀ u ∈ S.sample (read S c) U D.samples, ¬bad u) ≤
        hits (List.range B) (fun d => ¬bad (d % U)) ^ D.samples := by
      rw [← hits_digits B (fun d => ¬bad (d % U)) D.samples]
      refine hits_mem _ _ _ fun c m h j lt => ?_
      rw [reads c (List.mem_range.mp m),sample] at h
      simp only [digits,all,↓reduceIte] at h
      exact h _ (List.mem_map.mpr ⟨j,List.mem_range.mpr lt,rfl⟩)
    have digit : hits (List.range B) (fun d => ¬bad (d % U)) ≤ (U - hits (List.range U) bad) * (B / U + 1) := by
      have Upos : 0 < U := by omega
      have wide : B ≤ (B / U + 1) * U := by
        have := Nat.div_add_mod B U
        have := Nat.mod_lt B Upos
        rw [Nat.add_mul,Nat.mul_comm (B / U) U]
        omega
      have block := hits_blocks U (fun r => ¬bad r) (fun _ => True) (B / U + 1)
      have whole : hits (List.range (B / U + 1)) (fun _ => True) = B / U + 1 := by
        rw [hits_all _ _ fun _ _ => trivial]; simp
      rw [whole] at block
      have prefix_ : hits (List.range B) (fun d => ¬bad (d % U)) ≤
          hits (List.range ((B / U + 1) * U)) (fun c => ¬bad (c % U) ∧ True) := by
        obtain ⟨k,eq⟩ := Nat.exists_eq_add_of_le wide
        rw [eq,List.range_add,hits_append]
        exact Nat.le_trans (hits.mono _ fun d h => ⟨h,trivial⟩) (Nat.le_add_right _ _)
      rw [block] at prefix_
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

/-! The deployed point: digits of 64 bits, 1,024 samples a window, windows of at most 2^32 receipts,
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
/-- **The deployed point.** COUNT over the attester's coins, for any ONE strategy: with 1,024 samples
    a window drawn by 64-bit digits of the closing coin and windows of at most 2^32 receipts, the runs
    that are accepted while more than 2.71% of the session's receipts are wrong are at most 2^-40 of
    the runs, for any number of windows and any sizes the prover picks. No hypothesis but the
    sampler being `digits (2^64)`: `Fair` is proved for it. -/
theorem point (S : Scheme) (D : Session) (σ : Rounds.Execution.Strategy) (Cs : List (List Nat))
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
      exact unword_word 65536 c lt)
    (fun U w _ capU many le => per_point U w (cap ▸ capU) many le)
    (by rw [samples]; exact pow_point) (by decide)
  rw [samples] at fair
  exact fair

end Constructions.PoUB
