import Proofs.Constructions.FlockTyped.ZerocheckEvents

/-! The lincheck's other coins for any prover, each counted for messages fixed before it: the batching coins α and β,
at which false claims on A·z, B·z or the pin batch to the true sum; the pin, which zerocheck's coins fix; the last
coin, at which a wrong row reads true; and the cover, from a false claim in to one of the events. -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Polynomial Verity Finset

variable {F : Type} [Field F]

/-! ## The batching coins -/

/-- **The batch, for any table**: Σ_c circuit(c)·witness(c) is α times A·z's extension at zerocheck's point, plus B·z's,
plus β times the pin's extension at the block coordinates. -/
theorem batch_split [CharP F 2] (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (α β : F) :
    extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) * α +
      extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) + β * lincheckWitness S ev.ρ z S.pin =
    sum (64 * 2 ^ (S.kLog - 6)) fun c => lincheckCircuit lagrange S ev.z ev.ρ α β c * lincheckWitness S ev.ρ z c := by
  have claim : ∀ M : Fin (2 ^ S.kLog) → Fin (2 ^ S.kLog) → Bool,
      extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply M (z o)) =
        ∑ o : Fin (2 ^ S.blocksLog), ∑ i : Fin (2 ^ S.kLog), ∑ c : Fin (2 ^ S.kLog),
          lagrange ev.z ⟨i.val % 64, Nat.mod_lt _ (by decide)⟩ * eqAt (S.inner ev.ρ) (i.val / 64) *
            eqAt (S.outer ev.ρ) o * ((if z o c then (1 : F) else 0) * if M i c then 1 else 0) := by
    intro M
    rw [extension_blocks, ← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun o _ => ?_
    rw [← Fin.sum_univ_eq_sum_range]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [bit_at S _ o.isLt i.isLt, ← boole_mul, apply_eq, Finset.sum_mul]
    simp only [Fin.eta]
    refine Finset.sum_congr rfl fun c _ => ?_
    ring
  rw [claim, claim, sum_eq, ← S.blocks.trans (Nat.mul_comm _ _), ← Fin.sum_univ_eq_sum_range]
  simp only [circuit_at, witness_at, add_mul, Finset.sum_add_distrib]
  have pin : (∑ c : Fin (2 ^ S.kLog), (if c = S.pin then β else 0) *
      ∑ o : Fin (2 ^ S.blocksLog), (if z o c then (1 : F) else 0) * eqAt (S.outer ev.ρ) o) =
        β * ∑ o : Fin (2 ^ S.blocksLog), (if z o S.pin then (1 : F) else 0) * eqAt (S.outer ev.ρ) o := by
    simp only [ite_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ite_true]
  rw [pin]
  congr 1
  symm
  simp only [Finset.sum_mul, Finset.mul_sum]
  refine (swap3 _).trans ?_
  simp only [← Finset.sum_add_distrib]
  refine Finset.sum_comm.trans (Finset.sum_congr rfl fun o _ => Finset.sum_congr rfl fun i _ =>
    Finset.sum_congr rfl fun c _ => ?_)
  ring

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

/-- The equality weights' sum against d, counted over the draws of the point, the first coordinate the low bit. -/
theorem hits_eqAt (elements : List F) (nodup : elements.Nodup) (n : ℕ) (d : ℕ → F) (j₀ : ℕ) (lt : j₀ < 2 ^ n)
    (nz : d j₀ ≠ 0) :
    hits (draws elements n) (fun r => ∑ u ∈ range (2 ^ n), eqAt r u * d u = 0) ≤ n * elements.length ^ (n - 1) := by
  refine hits_multilinear elements nodup (fun n r d => ∑ u ∈ range (2 ^ n), eqAt r u * d u) (fun _ v => v * 2 + 0)
    (fun _ v => v * 2 + 1) (fun r d => by simp [eqAt_prod]) (fun n e t d => ?_) (fun n j h => ?_) n d j₀ lt nz
  · have split : ∀ u, eqAt (Fin.cons e t : Fin (n + 1) → F) u =
        (if u.testBit 0 then e else 1 + e) * eqAt t (u / 2) := fun u => by
      simp only [eqAt_prod, Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, Fin.val_zero, Fin.val_succ,
        Nat.testBit_succ]
    rw [pow_succ, sum_range_mul]
    refine sum_congr rfl fun v _ => ?_
    simp only [sum_range_succ, sum_range_zero, zero_add, split]
    have h0 : (v * 2 + 0).testBit 0 = false := by simp [Nat.testBit_zero]
    have h1 : (v * 2 + 1).testBit 0 = true := by simp [Nat.testBit_zero]
    have d0 : (v * 2 + 0) / 2 = v := by omega
    have d1 : (v * 2 + 1) / 2 = v := by omega
    rw [h0, h1, d0, d1]
    simp only [Bool.false_eq_true, ↓reduceIte]
    ring
  · exact ⟨j / 2, by rw [pow_succ] at h; omega, by omega⟩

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

/-- **The last coin.** The skip weights are polynomials W of degree at most 63, the indicators of 64 points d. If the
row the prover sends before the last coin is not the witness folded at the round coins, the claim out is true of the
table at no more than 63 values of the last coin. -/
theorem last_apart (elements : List F) (nodup : elements.Nodup) (lagrange : F → Fin 64 → F) (d : Fin 64 → F)
    (W : Fin 64 → F[X]) (hW : ∀ s, (W s).natDegree ≤ 63) (hWd : ∀ s k, (W s).eval (d k) = if k = s then 1 else 0)
    (hL : ∀ e s, lagrange e s = (W s).eval e) (S : Constraints) (z : Table S) (ρ : Fin (S.m - 6) → F)
    (r : Fin (S.kLog - 6) → F) (row : Fin 64 → F)
    (ne : row ≠ fun s : Fin 64 => fold 64 (S.kLog - 6) r (lincheckWitness S ρ z) s.val) :
    hits elements (fun last =>
      (⟨dot row (skipWeights lagrange last), lagrange last, lincheckPoint S r ρ⟩ : Claim F F S).Holds z) ≤ 63 := by
  classical
  let true : Fin 64 → F := fun s => fold 64 (S.kLog - 6) r (lincheckWitness S ρ z) s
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
    simp only [Claim.Holds, lincheck, lincheckTables] at honest h
    have : dot row (skipWeights lagrange last) = dot true (skipWeights lagrange last) := h.symm.trans honest
    rw [weights, weights] at this
    simp only [q, Polynomial.eval_finsetSum, Polynomial.eval_mul, Polynomial.eval_C, sub_mul, Finset.sum_sub_distrib, this, sub_self]

/-- **The companion**, a plain implication, no event: if the rounds' last claim is false and the folded circuit's
equation holds, the row is not the witness folded at the round coins. -/
theorem last_claim_false {n : ℕ} (r : Fin n → F) (c w : ℕ → F) (row : Fin 64 → F) (final : F)
    (wrong : final ≠ lincheckTruth n (before r n) c w) (holds : dot row (fold 64 n r c) = final) :
    row ≠ fun s : Fin 64 => fold 64 n r w s.val := by
  intro h
  rw [h] at holds
  exact wrong (by rw [← holds, lincheckTruth_fold, dot_eq])

/-! ## The rounds' events, and the cover -/

/-- **A lincheck round's event**, the rounds' own count restated on the claims: from a false claim before round
l.length, the claim after it is true at no more than 2 values of the round's coin. -/
theorem lincheckRound_event [CharP F 2] (elements : List F) (nodup : elements.Nodup) {n : ℕ} (c w : ℕ → F) (l : List F)
    (hl : l.length < n) (claim : F) (g : F × F) (ne : claim ≠ lincheckTruth n l c w) :
    hits elements (fun e => update claim g e = lincheckTruth n (l ++ [e]) c w) ≤ 2 :=
  Nat.le_trans (hits.mono _ fun e h => by rwa [lincheckTruth_law n l e c w hl] at h)
    (update_apart elements nodup claim _ g ((lincheckReply n l c w).getD (0, 0)) ne)

/-- **The lincheck's cover**, for a fixed table and any messages at any coins. If a claim in is false (a on A·z, b on
B·z, or the pin's extension 1), the folded circuit's equation holds and the claim out is true of the table, then one
of the events happened: the batched claim is true (`batch_apart`), some round turns a false claim true
(`lincheckRound_event`), or the row is wrong and the claim out true (`last_apart`). -/
theorem lincheck_cover [CharP F 2] (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S)
    (ev : Evaluations F F S) (msg : LincheckResponse F S) (c : LincheckCoins F S)
    (wrong : ev.a ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.A (z o)) ∨
      ev.b ≠ extension (m := S.m) (lagrange ev.z) ev.ρ (bit (S := S) fun o => apply S.B (z o)) ∨
      lincheckWitness S ev.ρ z S.pin ≠ 1)
    (holds : Hold (checkLincheck lagrange S ev msg c).2) (out : (checkLincheck lagrange S ev msg c).1.Holds z) :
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
    (msg.row ≠ (fun s : Fin 64 => fold 64 (S.kLog - 6) c.rounds witness s.val) ∧
      (⟨dot msg.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩ : Claim F F S).Holds z) := by
  intro circuit witness start next
  have equation : dot msg.row (fold 64 (S.kLog - 6) c.rounds circuit) =
      Fin.foldl (S.kLog - 6) (fun a j => next j a (msg.rounds j) (c.rounds j)) start :=
    holds _ (List.mem_singleton_self _)
  have truth : ∀ (n : ℕ) (a b : ℕ → F), lincheckTruth n [] a b = sum (64 * 2 ^ n) fun i => a i * b i := by
    intro n; cases n <;> intros <;> rfl
  have empty : before c.rounds 0 = [] := by simp [before]
  by_cases batch : start = sum (64 * 2 ^ (S.kLog - 6)) fun i => circuit i * witness i
  · exact .inl ⟨wrong, batch⟩
  refine .inr ?_
  by_cases rounds : ∃ i : Fin (S.kLog - 6), claims next msg.rounds c.rounds start i ≠
        lincheckTruth (S.kLog - 6) (before c.rounds i) circuit witness ∧
      claims next msg.rounds c.rounds start (i + 1) = lincheckTruth (S.kLog - 6) (before c.rounds (i + 1)) circuit witness
  · exact .inl rounds
  refine .inr ⟨last_claim_false c.rounds circuit witness msg.row _ (fun e => rounds ?_) equation, out⟩
  obtain ⟨i, hi, f, t⟩ := flip (fun i => claims next msg.rounds c.rounds start i =
      lincheckTruth (S.kLog - 6) (before c.rounds i) circuit witness) (S.kLog - 6)
    (fun h => batch (h.trans (by rw [empty, truth]))) ((claims_all next msg.rounds c.rounds start).trans e)
  exact ⟨⟨i, hi⟩, f, t⟩

end Constructions.FlockTyped
