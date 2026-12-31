module

public import Proofs.Constructions.FlockTyped.LincheckTables

/-! The lincheck phase's law, at a field of characteristic 2: the check of the phase's own response returns its claim,
its equation holds, and from a table that satisfies its constraints and zerocheck's true claims it gives a true claim. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Finset

variable {F : Type} [Field F]

/-- The claim the phase leaves is true of the table: the row's entries at the last coin's skip weights are the
    table's extension at the rounds' point. -/
theorem lincheck_holds (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
    (c : LincheckCoins F S) : (lincheck lagrange S z ev c).1.Holds z := by
  have n64 : ∀ {u s : ℕ}, s < 64 → (u * 64 + s) % 64 = s ∧ (u * 64 + s) / 64 = u := fun h => by omega
  simp only [Claim.Holds, lincheck, memo_fn, entryMod_eqTable, lincheckTables_eq]
  rw [extension_blocks, inner_point, outer_point, dot_eq, sum_eq,
    show range (2 ^ S.kLog) = range (2 ^ (S.kLog - 6) * 64) by rw [S.blocks]]
  simp only [fold_eq, Finset.mul_sum, sum_range_mul]
  have wit : ∀ s ∈ range 64, ∀ u ∈ range (2 ^ (S.kLog - 6)),
      skipWeights lagrange c.last s * (eqAt (fun j => c.rounds j.rev) u * lincheckWitness S ev.ρ z (u * 64 + s)) =
        ∑ o ∈ range (2 ^ S.blocksLog), if bit z (o * 2 ^ S.kLog + (u * 64 + s)) then
          lagrange c.last ⟨(u * 64 + s) % 64, Nat.mod_lt _ (by decide)⟩ *
            (eqAt (fun j => c.rounds j.rev) ((u * 64 + s) / 64) * eqAt (S.outer ev.ρ) o) else 0 := by
    intro s hs u hu
    have hs := Finset.mem_range.mp hs
    have hu := Finset.mem_range.mp hu
    have lt : u * 64 + s < 2 ^ S.kLog := by rw [S.blocks]; generalize 2 ^ (S.kLog - 6) = N at hu; omega
    have at64 : (⟨(u * 64 + s) % 64, Nat.mod_lt _ (by decide)⟩ : Fin 64) = ⟨s, hs⟩ := Fin.ext (n64 hs).1
    simp only [foldedWitness, lt, ↓reduceIte, sum_eq, Finset.mul_sum, skipWeights, hs, ↓reduceDIte, at64,
      (n64 hs).2]
    refine Finset.sum_congr rfl fun o _ => ?_
    split <;> ring
  symm
  rw [Finset.sum_congr rfl fun s hs => Finset.sum_congr rfl fun u hu => wit s hs u hu, swap3]

/-- **The check's equation is the folded table's**: the row's sum against `lincheckCircuit` folded is the claim the
    rounds leave. -/
theorem checkLincheck_eq (lagrange : F → Fin 64 → F) {A : Type} [Sent F A] (S : Constraints) (ev : Evaluations F A S)
    (m : LincheckResponse A S) (c : LincheckCoins F S) :
    letI : Zero A := ⟨Sent.zero F⟩
    checkLincheck lagrange S ev m c =
      (⟨dot m.row (skipWeights lagrange c.last), lagrange c.last, lincheckPoint S c.rounds ev.ρ⟩,
        [(dot m.row (lincheckFold (S.kLog - 6) c.rounds (lincheckCircuit lagrange S ev.z ev.ρ c.α c.β)),
          lincheckRounds c.rounds (ev.a * c.α + ev.b + c.β) m.rounds)]) := by
  have row := foldedRow_eq lagrange S ev.z ev.ρ c.α c.β c.rounds
  simp only [checkLincheck]
  generalize foldedRow lagrange S ev.z ev.ρ c.α c.β c.rounds = w at row ⊢
  generalize lincheckFold (S.kLog - 6) c.rounds _ = v at row ⊢
  congr 3
  unfold dot
  congr 1
  funext s acc
  rw [← row s.val s.isLt]
  simp [Array.getD_eq_getD_getElem?]

variable [CharP F 2]

/-- **The batch, for any table**: Σ_c circuit(c)·witness(c) is α times A·z's extension at zerocheck's point, plus B·z's,
plus β times the pin's extension at the block coordinates. -/
theorem batch_split (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S)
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

/-- **The batch.** On a table that satisfies its constraints, where zerocheck's claims on A·z and B·z are true,
    α·a + b + β is the circuit's table at zerocheck's point against the witness folded over the blocks. -/
theorem batch_eq (lagrange : F → Fin 64 → F) (S : Constraints) (z : Table S) (ev : Evaluations F F S) (α β : F)
    (hz : Satisfies S z) (he : ev.Holds lagrange z) :
    ev.a * α + ev.b + β = sum (64 * 2 ^ (S.kLog - 6))
      fun c => lincheckCircuit lagrange S ev.z ev.ρ α β c * lincheckWitness S ev.ρ z c := by
  obtain ⟨ha, hb, -⟩ := he
  have pin : lincheckWitness S ev.ρ z S.pin = 1 := by
    simp only [witness_at, hz.2.1, ite_true, one_mul]
    rw [Fin.sum_univ_eq_sum_range (fun o => eqAt (S.outer ev.ρ) o), eqAt_sum]
  rw [← batch_split, ha, hb, pin, mul_one]

/-- **The lincheck phase's law**: the check of the phase's own response returns its claim, its one equation holds, and
    the claim is true of a table that satisfies its constraints and zerocheck's claims. -/
theorem lincheck_phase_correct (lagrange : F → Fin 64 → F) : LincheckCorrect lagrange := by
  intro S z ev c hz he
  have holds := lincheck_holds lagrange S z ev c
  rw [lincheck_eq] at holds ⊢
  refine ⟨rfl, ?_, holds⟩
  have key := lincheck_correct c.rounds (lincheckCircuit lagrange S ev.z ev.ρ c.α c.β) (lincheckWitness S ev.ρ z)
  simp only [lincheckTables_eq] at key
  rw [← batch_eq lagrange S z ev c.α c.β hz he] at key
  intro e he
  rw [checkLincheck_eq] at he
  rw [List.mem_singleton] at he
  subst he
  exact key

end Constructions.FlockTyped
