import Proofs.Flock.Argument.Table.Collisions
import Proofs.Flock.Masked.KnowledgeSound
import Proofs.Flock.Soundness.Discharge.ZkLink.StrictZ

/-!
# The masked table's prover terms as collision finders

The masked counterpart of `Table/Collisions.lean`. The masked knowledge error (`Masked.knowledgeError`) depends on the
prover `σ` through five quantities of its play after the cap: `advRSZ` at each rep and level (two continuations open
a level's position differently at its cap), `advPadsSZ` and `advTauSZ` at each rep (the same at the pads root and
the `τ` commitment), `adv₀SZ` (two runs open a level-0 position differently) and `Pr[SelfClashZ]` (one run opens a
position twice differently). Each is at most the probability `found` that a finder built from `σ` outputs a collision of
the Merkle hash, under any hashes: the finders are the deployed ones (`advRSFinderZ`, `advPadsSFinderZ`,
`advTauSFinderZ`, `adv₀SFinderZ`, `selfSFinderZ`), which `StrictZ.lean` bounds under `SHA512CRStrict`; here no
assumption on the hash is made.

* `advRZ_le_found`, `advPadsZ_le_found`, `advTauZ_le_found`, `adv₀Z_le_found`, `selfClashZ_le_found`: the
  reductions;
* `knowledgeError_le_found`: `Masked.knowledgeError` with every prover term replaced by its finder's.
-/

set_option autoImplicit false

namespace FlockArgument.Masked

open FlockSoundness FlockSoundness.Model FlockSoundness.Accounting FlockSoundness.StrictCR
open FlockSoundness.Discharge.ZkLink FlockSoundness.Discharge.ZkSession Verity Verity.Game

variable {F K : Type} [Field F] [Fintype F] [DecidableEq F] [Field K] [Fintype K] [DecidableEq K] {mPts : ℕ}
variable {D Sl : Type} [Inhabited D] [Inhabited Sl]

section Session

variable (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts)
  (pre post : List ((Fin 2 → Fin mPts → F) → Game (OutZC F D Sl))) (cap₀ : Cap D)

/-- **`advRSZ` is at most its finder's collision probability**, at every rep and level. -/
theorem advRZ_le_found (r ℓ : ℕ) (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) :
    advRSZ A Hs T pre post cap₀ r ℓ σ ≤ found Hs.H (advRSFinderZ A Hs T pre post cap₀ r ℓ σ) :=
  (forkE_capAcc_le Hs T (plurSZ Hs T pre.length) (slotOf r ℓ + 4) pre.length r ℓ
    (lockSessZ A Hs T pre post default cap₀) (pushStrat A Hs T cap₀ pre post σ)).trans
  (forkE_conflict_le Hs.H (plurSZ Hs T pre.length) (slotOf r ℓ + 4)
    (fun d (outs : List (OutZC F D Sl)) => opRZ Hs.H Hs.E Hs.Lf T.sch r ℓ d (outs.getD pre.length dfltOutZC))
    (fun d x p => opRZPair Hs.H Hs.E Hs.Lf T.sch r ℓ d (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC) p)
    (fun _ x _ h => opRZ_conflict_collision (x := (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC)) h)
    (lockSessZ A Hs T pre post default cap₀) (pushStrat A Hs T cap₀ pre post σ))

/-- **`advPadsSZ` is at most its finder's collision probability**, at every rep. -/
theorem advPadsZ_le_found (r : ℕ) (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) :
    advPadsSZ A Hs T pre post cap₀ r σ ≤ found Hs.H (advPadsSFinderZ A Hs T pre post cap₀ r σ) :=
  forkE_conflict_le Hs.H (plurSZ Hs T pre.length) r
    (fun d (outs : List (OutZC F D Sl)) => opPadsAtZ Hs T.N T.q r d (outs.getD pre.length dfltOutZC))
    (fun d x p => opPadsAtZPair Hs T.N T.q r d (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC) p)
    (fun _ x _ h => opPadsAtZ_conflict_collision (x := (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC)) h)
    (lockSessZ A Hs T pre post default cap₀) (pushStrat A Hs T cap₀ pre post σ)

/-- **`advTauSZ` is at most its finder's collision probability**, at every rep. -/
theorem advTauZ_le_found (r : ℕ) (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) :
    advTauSZ A Hs T pre post cap₀ r σ ≤ found Hs.H (advTauSFinderZ A Hs T pre post cap₀ r σ) :=
  forkE_conflict_le Hs.H (plurSZ Hs T pre.length) (2 + r)
    (fun d (outs : List (OutZC F D Sl)) => opTauZ Hs r d (outs.getD pre.length dfltOutZC))
    (fun _ x _ => tauPairZ Hs r (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC))
    (fun _ x _ h => opTauZ_conflict_collision (x := (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC)) h)
    (lockSessZ A Hs T pre post default cap₀) (pushStrat A Hs T cap₀ pre post σ)

omit [Fintype K] in
/-- **`adv₀SZ` is at most its finder's collision probability.** -/
theorem adv₀Z_le_found (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) :
    adv₀SZ A Hs T pre post cap₀ σ ≤ found Hs.H (adv₀SFinderZ A Hs T pre post cap₀ σ) :=
  expect₂_conflict_le Hs.H (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ
    (fun outs : List (OutZC F D Sl) => op₀Z Hs.H Hs.E Hs.Lf T cap₀ (outs.getD pre.length dfltOutZC))
    (fun x p => op₀ZPair Hs.H Hs.E Hs.Lf T cap₀ (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC) p)
    fun x _ h => op₀Z_conflict_collision (x := (x.1.getD pre.length dfltOutZC, x.2.getD pre.length dfltOutZC)) h

omit [Fintype K] in
/-- **`Pr[SelfClashZ]` is at most its finder's collision probability.** -/
theorem selfClashZ_le_found (σ : Strategy (sessAtZ pre post (tabAfterZC A Hs T cap₀))) :
    expect (ind fun outs : List (OutZC F D Sl) => SelfClashZ Hs T (outs.getD pre.length dfltOutZC))
      (sessAtZ pre post (tabAfterZC A Hs T cap₀)) σ ≤ found Hs.H (selfSFinderZ A Hs T pre post cap₀ σ) :=
  expect_one_le Hs.H _ σ (fun outs : List (OutZC F D Sl) => SelfClashZ Hs T (outs.getD pre.length dfltOutZC))
    (fun outs : List (OutZC F D Sl) => selfCandsZ Hs T (outs.getD pre.length dfltOutZC)) (fun _ h => h.cand)
    fun _ _ hc h => selfCandsZ_spec hc h

end Session

/-- **The masked table's knowledge error, every prover term a finder's collision probability.** At a strategy `σ`
of the masked table and `runs ≥ 1` reruns, the error is at most the table's bound, the square-root terms of each
rep's level caps, pads root and `τ` commitment, the self-clash and `runs` times the level-0 term, each at the deployed
finder built from `σ`'s play after its cap, and `2^{logLen₀}/(e·runs)`. -/
theorem knowledgeError_le_found (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) :
    knowledgeError A Hs T runs σ ≤
      T.bound.toReal +
        ∑ r ∈ Finset.range 2, ∑ ℓ ∈ Finset.Icc 1 T.sch.levels.length,
          Real.sqrt (2 ^ (lvOf T.sch ℓ).logLen * (lvOf T.sch ℓ).queries *
            found Hs.H (advRSFinderZ A Hs T [] [] (σ.1 0) r ℓ σ.2)) +
        ∑ r ∈ Finset.range 2, Real.sqrt (T.N * T.N * found Hs.H (advPadsSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) +
        ∑ r ∈ Finset.range 2, Real.sqrt (found Hs.H (advTauSFinderZ A Hs T [] [] (σ.1 0) r σ.2)) +
        found Hs.H (selfSFinderZ A Hs T [] [] (σ.1 0) σ.2) +
        (runs * found Hs.H (adv₀SFinderZ A Hs T [] [] (σ.1 0) σ.2) +
          2 ^ (lvOf T.sch 0).logLen / (Real.exp 1 * runs)) := by
  unfold knowledgeError epsSZ
  refine add_le_add (add_le_add (add_le_add (add_le_add (add_le_add le_rfl
      (Finset.sum_le_sum fun r _ => Finset.sum_le_sum fun ℓ _ => Real.sqrt_le_sqrt
        (mul_le_mul_of_nonneg_left (advRZ_le_found A Hs T [] [] (σ.1 0) r ℓ σ.2) (by positivity))))
      (Finset.sum_le_sum fun r _ => Real.sqrt_le_sqrt
        (mul_le_mul_of_nonneg_left (advPadsZ_le_found A Hs T [] [] (σ.1 0) r σ.2) (by positivity))))
      (Finset.sum_le_sum fun r _ => Real.sqrt_le_sqrt (advTauZ_le_found A Hs T [] [] (σ.1 0) r σ.2)))
    (selfClashZ_le_found A Hs T [] [] (σ.1 0) σ.2))
    (add_le_add (mul_le_mul_of_nonneg_left (adv₀Z_le_found A Hs T [] [] (σ.1 0) σ.2) (by positivity)) le_rfl)

/-- The masked knowledge error is no negative number. -/
theorem knowledgeError_nonneg (A : Arith F K) (Hs : Hashes F D Sl) (T : TabZK F mPts) (runs : ℕ)
    (σ : Strategy (maskedTable A Hs T)) : 0 ≤ knowledgeError A Hs T runs σ := by
  have h0 : 0 ≤ adv₀SZ A Hs T [] [] (σ.1 0) σ.2 := by
    unfold adv₀SZ expect₂
    exact expect_nonneg (fun _ => expect_nonneg (fun _ => ind_nonneg _ _) _ _) _ _
  have := epsSZ_nonneg A Hs T [] [] (σ.1 0) σ.2
  unfold knowledgeError
  positivity

end FlockArgument.Masked
