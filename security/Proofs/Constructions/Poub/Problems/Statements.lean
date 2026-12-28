import Definitions.Pouw.MerkleExtract

/-!
# PoUB-P2 as forced problems: the object and the single-run statement (signatures, unproved)

Statements only, as `Prop`s; nothing here is proved and nothing is assumed.
-/

namespace Verity.Constructions.Poub.Problems

/-- **PoUB's forced problems**, indexed by window `t < windows`, pass `i < passes` and unit `g` of pass `(t, i)`'s plan:
input the pass's seed, output the sketch `σ = S(seed) · u g`, shared across all `(t, i)` the unit `u g`. `fixed t i` is
the query index at which the seed is determined (the query that fixes `root (t, i-1)`, or the release of `challenge t`
for `i = 0`), `sent t i` the query index before which `root (t, i)` is fixed; `release t` and `deadline t` are the
attester's clock at the challenge and at `D_t`, `clock k` the clock at query `k`. -/
structure Forced (Seed U Sk : Type) where
  windows : ℕ
  passes : ℕ
  plan : ℕ → ℕ → Finset ℕ
  sketch : Seed → U → Sk
  u : ℕ → U
  seed : ℕ → ℕ → Seed
  fixed : ℕ → ℕ → ℕ
  sent : ℕ → ℕ → ℕ
  clock : ℕ → ℕ
  release : ℕ → ℕ
  deadline : ℕ → ℕ

/-- Problem `(t, i, g)` was solved in this run: some query `k` after the seed was fixed and before the root was, at a clock
reading inside `[release t, deadline t]`, is the receipt hash's input at the true sketch. -/
def Forced.Solved {Seed U Sk X : Type} (F : Forced Seed U Sk) (qry : ℕ → X) (input : Seed → ℕ → Sk → X)
    (t i g : ℕ) : Prop :=
  ∃ k, F.fixed t i < k ∧ k < F.sent t i ∧ F.release t ≤ F.clock k ∧ F.clock k ≤ F.deadline t ∧
    qry k = input (F.seed t i) g (F.sketch (F.seed t i) (F.u g))

open Classical in
/-- **The single-run statement** at error `err` and pooled fraction `wrong`: over the run's coins `ω`, with probability at
most `err`, the run is accepted and more than `wrong ω` of its planned problems were not solved in it. -/
def SingleRun {Ω Seed U Sk X : Type} [Fintype Ω] (F : Ω → Forced Seed U Sk) (qry : Ω → ℕ → X)
    (input : Seed → ℕ → Sk → X) (accepts : Ω → Prop) (wrong : Ω → ℕ) (err : ℚ) : Prop :=
  ((Finset.univ.filter fun ω => accepts ω ∧
      ∃ unsolved : Finset (ℕ × ℕ × ℕ), wrong ω < unsolved.card ∧
        ∀ x ∈ unsolved, x.1 < (F ω).windows ∧ x.2.1 < (F ω).passes ∧ x.2.2 ∈ (F ω).plan x.1 x.2.1 ∧
          ¬ (F ω).Solved (qry ω) input x.1 x.2.1 x.2.2).card : ℚ) ≤ err * Fintype.card Ω

open Pouw.MerkleExtract Classical in
/-- **The receipt trees bind in the lazy-sampling oracle** (unproved): over `R` roots on one stream of `q` answers of a
512-bit oracle, extraction of the commit strings fails, or two answers repeat, on at most a `(q² + ∑ q (2 τ_w + 1))/2^512`
share. This is `Proofs.Pouw.MerkleExtract.extract_of_ro_roots` once frame-v3-sha512's nodes and hm96's tree leaf form an
`Enc`; the commit string `b ‖ c` to the receipts and salt is a second extraction from the same log (`c`'s and `x`'s
preimages), which adds the hits of post-root queries on at most `2 τ_w` more targets. -/
def ReceiptTreesBind {X D W : Type} [Fintype D] [DecidableEq D] [Inhabited D] (E : Enc X D W) : Prop :=
  Fintype.card D = 2 ^ 512 → ∀ {q R : ℕ} {τ : Fin R → ℕ} (A : ∀ w, Prover X D q (τ w)),
    (Finset.univ.filter fun u => (∃ w, ExtractFails E (A w) u) ∨ ¬ Function.Injective u).card * 2 ^ 512 ≤
      (q * q + ∑ w, q * (4 * τ w + 1)) * Fintype.card (Fin q → D)

end Verity.Constructions.Poub.Problems
