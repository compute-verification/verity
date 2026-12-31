module

public import Proofs.Constructions.FlockTyped.ZerocheckEvents

/-! The lincheck's other coins for any prover, each counted for messages fixed before it: the batching coins α and β,
at which false claims on A·z, B·z or the pin batch to the true sum; the pin, which zerocheck's coins fix; the last
coin, at which a wrong row reads true; and the cover, from a false claim in to one of the events. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity Finset

variable {F : Type} [Field F]

/-! ## The batching coins -/

/-- **The batching coins.** If zerocheck's claim a on A·z or b on B·z is false of the table, or the pin's extension is
not 1, then over the pairs (α, β) of `elements`, the claim in, α·a + b + β, is the true batched sum on at most
|elements| of the |elements|² pairs, a share 1/|elements|. -/
theorem batch_apart [CharP F 2] (elements : List F) (nodup : elements.Nodup) (lagrange : F → Fin 64 → F)
    (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (wrong : ev.a ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) ∨
      ev.b ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) ∨
      lincheckWitness S ev.ρ z S.pin ≠ 1) :
    hits (Transfer.pairs elements elements) (fun p => ev.a * p.1 + ev.b + p.2 =
      sum (64 * 2 ^ (S.kLog - 6)) fun c => lincheckCircuit lagrange S ev.z ev.ρ p.1 p.2 c * lincheckWitness S ev.ρ z c) ≤
      elements.length := by
  simp only [← batch_split lagrange S z ev]
  set a := extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o))
  set b := extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o))
  set t := lincheckWitness S ev.ρ z S.pin
  by_cases pin : 1 - t = 0
  · have ab : ¬ (ev.a - a = 0 ∧ ev.b - b = 0) := fun ⟨h1, h2⟩ =>
      wrong.elim (· (by linear_combination h1)) (Or.elim · (· (by linear_combination h2)) (· (by linear_combination -pin)))
    rw [Transfer.pairs, hits.columns]
    refine Nat.le_trans (sum_le _ fun β _ => Nat.le_trans (hits.mono _ fun α h => ?_)
      (hits_affine elements nodup _ _ ab)) (by rw [sum_const, Nat.mul_one])
    linear_combination h - β * pin
  · rw [Transfer.pairs, hits.rows]
    refine Nat.le_trans (sum_le _ fun α _ => Nat.le_trans (hits.mono _ fun β h => ?_)
      (hits_affine elements nodup (1 - t) ((ev.a - a) * α + (ev.b - b)) fun h => pin h.1))
      (by rw [sum_const, Nat.mul_one])
    linear_combination h

/-! ## The pin -/

/-- **The pin.** If the pin is 0 in some block, its extension at the block coordinates is 1 on at most
blocksLog·|elements|^(blocksLog−1) of their draws. These are zerocheck's round coins on the block bits; at
`S.outer ρ` the extension is `lincheckWitness S ρ z S.pin` (`witness_at`). -/
theorem pin_apart [CharP F 2] (elements : List F) (nodup : elements.Nodup) (S : Constraints) (z : Table S)
    (fails : ∃ o, z o S.pin = false) :
    hits (draws elements S.blocksLog) (fun p =>
      (∑ o : Fin (2 ^ S.blocksLog), (if z o S.pin then (1 : F) else 0) * eqAt p o) = 1) ≤
      S.blocksLog * elements.length ^ (S.blocksLog - 1) := by
  obtain ⟨o₀, h₀⟩ := fails
  let d : ℕ → F := fun o => if h : o < 2 ^ S.blocksLog then (if z ⟨o, h⟩ S.pin then 1 else 0) - 1 else 0
  refine Nat.le_trans (hits.mono _ fun p h => ?_) (hits_eqAt elements nodup S.blocksLog d o₀ o₀.isLt (by simp [d, h₀]))
  have total := eqAt_sum S.blocksLog p
  rw [← Fin.sum_univ_eq_sum_range] at total ⊢
  simp only [d, Fin.is_lt, ↓reduceDIte, Fin.eta]
  simp only [sub_mul, one_mul, Finset.sum_sub_distrib, mul_comm (eqAt p _), h, total, sub_self]

/-- **The pin, over zerocheck's round coins.** If the pin is 0 in some block, the pin's extension at ρ's block
coordinates is 1 on at most blocksLog·|elements|^(blocksLog−1)·|elements|^(kLog−6) of the |elements|^(m−6) draws of
ρ, a share blocksLog/|elements|. -/
theorem pin_point [CharP F 2] (elements : List F) (nodup : elements.Nodup) (S : Constraints) (z : Table S)
    (fails : ∃ o, z o S.pin = false) :
    hits (draws elements (S.m - 6)) (fun ρ => lincheckWitness S ρ z S.pin = 1) ≤
      S.blocksLog * elements.length ^ (S.blocksLog - 1) * elements.length ^ (S.kLog - 6) := by
  have fit : S.kLog - 6 + S.blocksLog ≤ S.m - 6 := by have := S.six; unfold Constraints.m; omega
  have block := hits_block elements (S.m - 6) (S.kLog - 6) S.blocksLog fit fun p =>
    (∑ o : Fin (2 ^ S.blocksLog), (if z o S.pin then (1 : F) else 0) * eqAt p o) = 1
  rw [show S.m - 6 - S.blocksLog = S.kLog - 6 by have := S.six; unfold Constraints.m; omega] at block
  refine Nat.le_trans (hits.mono _ fun ρ h => ?_)
    (block.trans (Nat.mul_le_mul_right _ (pin_apart elements nodup S z fails)))
  rw [witness_at S ρ z S.pin] at h
  exact h

/-! ## The last coin -/

/-- **The last coin.** On the skip domain's polynomials (`SkipPolynomials`), if the row the prover sends before the
last coin is not the witness folded at the round coins, the claim out is true of the table at no more than 63 values of
the last coin. -/
theorem last_apart (elements : List F) (nodup : elements.Nodup) (lagrange : F → Fin 64 → F) (skip : SkipDomain F)
    (d : Fin 64 → F) (W O V : Fin 64 → F[X]) (P : SkipPolynomials lagrange skip d W O V) (S : Constraints) (z : Table S) (ρ : Fin (S.m - 6) → F)
    (r : Fin (S.kLog - 6) → F) (row : Fin 64 → F)
    (ne : row ≠ fun s : Fin 64 => lincheckFold (S.kLog - 6) r (lincheckWitness S ρ z) s.val) :
    hits elements (fun last =>
      (⟨dot row (skipWeights lagrange last), lagrange last, lincheckPoint S r ρ⟩ : Claim F F S).Holds z) ≤ 63 := by
  classical
  obtain ⟨hW, hWd, hL, -, -, -, -, -⟩ := P
  let true : Fin 64 → F := fun s => lincheckFold (S.kLog - 6) r (lincheckWitness S ρ z) s
  obtain ⟨s₀, hs₀⟩ := Function.ne_iff.mp ne
  let q : F[X] := ∑ s, Polynomial.C (row s - true s) * W s
  have weights : ∀ (u : Fin 64 → F) last, dot u (skipWeights lagrange last) = ∑ s, u s * (W s).eval last := by
    intro u last
    rw [dot_fin]
    exact sum_congr rfl fun s _ => by simp [skipWeights, s.isLt, hL]
  refine hits_roots elements nodup q (fun h => hs₀ ?_) 63
    (natDegree_fin_sum_le _ _ fun s => le_trans (natDegree_C_mul_le _ _) (hW s)) _ fun last h => ?_
  · have := congrArg (eval (d s₀)) h
    simp only [q, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C, hWd, mul_ite, mul_one, mul_zero, Finset.sum_ite_eq,
      Finset.mem_univ, ↓reduceIte, Polynomial.eval_zero] at this
    exact sub_eq_zero.mp this
  · have honest := lincheck_holds lagrange S z ⟨0, ρ, ρ, 0, 0, 0⟩ ⟨0, 0, last, r⟩
    simp only [Claim.Holds, lincheck, memo_fn, entryMod_eqTable, lincheckTables_eq] at honest h
    have : dot row (skipWeights lagrange last) = dot true (skipWeights lagrange last) := h.symm.trans honest
    rw [weights, weights] at this
    simp only [q, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C, sub_mul, Finset.sum_sub_distrib, this, sub_self]

/-- **The companion**, a plain implication, no event: if the rounds' last claim is false and the folded circuit's
equation holds, the row is not the witness folded at the round coins. -/
theorem last_claim_false {n : ℕ} (r : Fin n → F) (c w : ℕ → F) (row : Fin 64 → F) (final : F)
    (wrong : final ≠ lincheckTruth n (before r n) c w) (holds : dot row (lincheckFold n r c) = final) :
    row ≠ fun s : Fin 64 => lincheckFold n r w s.val := by
  intro h
  rw [h] at holds
  exact wrong (by rw [← holds, lincheckTruth_fold, dot_eq])

/-! ## The rounds' events, and the cover -/

/-- From two different claims, the lincheck's next claims agree at no more than 2 coins. -/
theorem update_apart [CharP F 2] (elements : List F) (nodup : elements.Nodup) (b b' : F) (m m' : F × F) (ne : b ≠ b') :
    hits elements (fun e => update b m e = update b' m' e) ≤ 2 := by
  have two : (2 : F) = 0 := CharP.cast_eq_zero F 2
  refine Nat.le_trans (hits.mono elements fun e h => (show (m.2 - m'.2) * e ^ 2 +
      ((b - b') + 2 * (m.1 - m'.1) + (m.2 - m'.2)) * e + ((b - b') + (m.1 - m'.1)) = 0 by
    simp only [update] at h; linear_combination h)) (hits_quadratic elements nodup _ _ _ ?_)
  rintro ⟨h2, h1, -⟩
  exact ne (by linear_combination h1 - h2 - (m.1 - m'.1) * two)

/-- **A lincheck round's event**, the rounds' own count restated on the claims: from a false claim before round
l.length, the claim after it is true at no more than 2 values of the round's coin. -/
theorem lincheckRound_event [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (c w : ℕ → F) (l : List F)
    (hl : l.length < n) (claim : F) (g : F × F) (ne : claim ≠ lincheckTruth n l c w) :
    hits elements (fun e => update claim g e = lincheckTruth n (l ++ [e]) c w) ≤ 2 :=
  lincheck_moves.few (fun _ _ => update_apart elements nodup) (fun _ => ()) (fun _ => trivial) c w l ⟨_, hl⟩ rfl claim g ne

/-- **The lincheck's rounds are sound for any messages that read only the coins before them**: over the draws of n coins,
a claim that is not Σ c·w ends at Σ c'·w' of the folded tables on at most n·2·|elements|^(n−1). -/
theorem lincheck_rounds_sound [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (c w : ℕ → F) (claim : F)
    (m : (Fin n → F) → Fin n → F × F)
    (causal : ∀ (i : Fin n) r r', (∀ j : Fin n, j.val < i.val → r j = r' j) → m r i = m r' i)
    (wrong : claim ≠ sum (64 * 2 ^ n) fun i => c i * w i) :
    hits (draws elements n) (fun r => lincheckRounds r claim (m r) = sum 64 fun s => lincheckFold n r c s * lincheckFold n r w s) ≤
      n * (2 * elements.length ^ (n - 1)) :=
  lincheck_moves.sound (fun _ _ => update_apart elements nodup) (fun _ => ()) (fun _ => trivial) c w claim m causal wrong

/-- **The lincheck's events**, for a table z, the claims in and any messages at any coins: the batched claim is true
though a claim in is false (`batch_apart`), some round turns a false claim true (`lincheckRound_event`), or the row is
wrong and the claim out true (`last_apart`). -/
def LincheckEvent (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (msg : LincheckResponse F S) (c : LincheckCoins F S) : Prop :=
  let circuit := lincheckCircuit lagrange S ev.z ev.ρ c.α c.β
  let witness := lincheckWitness S ev.ρ z
  let start := ev.a * c.α + ev.b + c.β
  let next := fun (_ : Fin (S.kLog - 6)) claim (g : F × F) r => update claim g r
  ((ev.a ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) ∨
    ev.b ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) ∨
    lincheckWitness S ev.ρ z S.pin ≠ 1) ∧ start = sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i) ∨
  (∃ i : Fin (S.kLog - 6), claims next msg.rounds c.rounds start i ≠
      lincheckTruth (S.kLog - 6) (before c.rounds i) circuit witness ∧
    claims next msg.rounds c.rounds start (i + 1) = lincheckTruth (S.kLog - 6) (before c.rounds (i + 1)) circuit witness) ∨
  (msg.row ≠ (fun s : Fin 64 => lincheckFold (S.kLog - 6) c.rounds witness s.val) ∧
    (⟨dot msg.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩ : Claim F F S).Holds z)

/-- **The lincheck's cover**, for a fixed table and any messages at any coins. If a claim in is false (a on A·z, b on
B·z, or the pin's extension 1), the folded circuit's equation holds and the claim out is true of the table, then one
of the events happened. -/
theorem lincheck_cover [CharP F 2] (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S)
    (ev : Evaluations F F S) (msg : LincheckResponse F S) (c : LincheckCoins F S)
    (wrong : ev.a ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) ∨
      ev.b ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) ∨
      lincheckWitness S ev.ρ z S.pin ≠ 1)
    (holds : Hold (checkLincheck lagrange S ev msg c).2) (out : (checkLincheck lagrange S ev msg c).1.Holds z) :
    LincheckEvent lagrange S z ev msg c := by
  unfold LincheckEvent
  intro circuit witness start next
  rw [checkLincheck_eq] at holds
  have equation : dot msg.row (lincheckFold (S.kLog - 6) c.rounds circuit) =
      lincheckRounds c.rounds start msg.rounds :=
    holds _ (List.mem_singleton_self _)
  by_cases batch : start = sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i
  · exact .inl ⟨wrong, batch⟩
  refine .inr ?_
  by_cases last : lincheckRounds c.rounds start msg.rounds = lincheckTruth (S.kLog - 6) (before c.rounds (S.kLog - 6)) circuit witness
  · exact .inl (rounds_flip lincheckHalve lincheckClaim next (fun _ => ()) circuit witness msg.rounds c.rounds start batch last)
  · exact .inr ⟨last_claim_false c.rounds circuit witness msg.row _ last equation, out⟩

end Constructions.FlockTyped
