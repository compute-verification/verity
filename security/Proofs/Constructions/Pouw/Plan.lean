module

public import Proofs.Constructions.Pouw.Verifier

/-! # PoUW: the statements still to prove -/

@[expose] public section

namespace Verity.Constructions.Pouw.Plan

open _root_.Pouw (pr drawsIn MissBound)
open PouwCommit _root_.Pouw.PearlC _root_.Pouw.PearlPlus.Bridge _root_.Pouw.PearlPlus.Sample
open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus

/-- (a) Accept gives the plan's every requested tile opened and accepted. -/
def AcceptChecks : Prop :=
  ∀ (i : Input) (opener : ℕ → ℕ → Except String TileOpening), (check i opener).accept = true →
    ∃ pl, plan i = .ok pl ∧ (check i opener).plan = some pl ∧ ∀ pi tid, (pi, tid) ∈ pl.todo →
      ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧ Accepted p tid o ∧
        (i.overInertBound = .reject → checkTile p (noiseOf p tid) tid o = .pass)

/-- (b) A sampled tile of an accepted run is good, or was found over its inert-work bound, or SHA-512 collides. -/
def AcceptGood : Prop :=
  ∀ {Q R S : Type} (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (i : Input)
    (opener : ℕ → ℕ → Except String TileOpening) (pl : Plan) (U : Workload) (τ : Trace) (ref : ℕ → ℕ → TileOpening),
    (check i opener).accept = true → plan i = .ok pl → Committed saltOf rootOf s pl.passes U τ ref →
    ∀ c ∈ cells pl.passes, c.weight.1 ∈ pl.todo → c.weight.2.1 ≠ 0 →
      GoodCell saltOf rootOf H s pl.passes U τ c ∨
      (∃ o why, opener c.i c.weight.1.2 = .ok o ∧
        checkTile c.p (noiseOf c.p c.weight.1.2) c.weight.1.2 o = .overInertBound why) ∨
      Break pl.passes opener U τ ref

/-- (c1) The published ε is a confidence bound at δ on the share of the tickets a set holds, from its number of samples. -/
def EpsilonMisses : Prop :=
  ∀ (t : ℕ) (δ : ℚ), 0 ≤ δ → MissBound t (fun x => ((epsilon t x δ : ℚ) : ℝ)) (δ : ℝ)

/-- (c2) Whatever tiles hold at most ε of the ticket weight, the published credit is at most the others' work. -/
def CreditFills : Prop :=
  ∀ (passes : List Pass) (t x : ℕ) (δ : ℚ) (bad : Cell → Prop) [DecidablePred bad],
    (∀ p ∈ passes, ∀ r ∈ p.records, 0 < r.matmul.n) →
    (((cells passes).filter fun c => bad c).map fun c => tileWeight c.r c.rows c.cols).sum ≤
      epsilon t x δ * ((cells passes).map fun c => tileWeight c.r c.rows c.cols).sum →
    ((creditAtAssumption passes t x δ).credited : ℚ) ≤
      (1 - 1 / 400) * (((cells passes).filter fun c => ¬ bad c).map fun c => (cellMacs c : ℚ)).sum

/-- (c) Over a uniform sample, a run is accepted, collision-free, and publishes more than its good tiles' work with
probability at most δ = 1/100. -/
def PublishedIsGood : Prop :=
  ∀ {Q R S : Type} (saltOf : S → List ℕ) (rootOf : ℕ → List ℕ) (H : Q → R) (s : S) (passes : List Pass) (U : Workload)
    (τ : Trace) (ref : ℕ → ℕ → TileOpening), Committed saltOf rootOf s passes U τ ref → ∀ t : ℕ,
    pr (fun c : Sample passes t => ∃ i opener pl n, ∃ h : pl.passes = passes, i.draws = t ∧ Publishes i opener pl n ∧
      Drew pl (h ▸ c) ∧ ¬ Break passes opener U τ ref ∧ ¬ CreditClaim saltOf rootOf H s passes U τ n) ≤ 1 / 100

/-- (d) Under the cost assumption, a prover that spends `T` is accepted, collision-free, on a published number above `T`
with probability at most `1/100 + (q + N)/2^128`, over the oracle, the salt and a uniform sample. -/
def PublishedIsCost : Prop :=
  ∀ {Q R S : Type} [Fintype Q] [DecidableEq Q] [Fintype R] [Fintype S] (CM : CostModel Q R S) (saltOf : S → List ℕ)
    (rootOf : ℕ → List ℕ), CostAssumption CM saltOf rootOf →
    ∀ U : Workload, U.layout.N ≤ 2 ^ 64 → pearlCDomainDev devH100 U.layout →
    ∀ (T : ℝ) (q : ℕ) (A : Adversary CM), 0 ≤ T → q ≤ 2 ^ 64 → A.Bounded U T q →
    ∀ (passes : (Q → R) → S → List Pass) (ref : (Q → R) → S → ℕ → ℕ → TileOpening),
      (∀ H s, Committed saltOf rootOf s (passes H s) U (A.trace U H s) (ref H s)) → ∀ t : ℕ,
      Claims.Ex (fun x : (Q → R) × S => pr (fun c : Sample (passes x.1 x.2) t =>
        ∃ i opener pl n, ∃ h : pl.passes = passes x.1 x.2, i.draws = t ∧ Publishes i opener pl n ∧ Drew pl (h ▸ c) ∧
          ¬ Break (passes x.1 x.2) opener U (A.trace U x.1 x.2) (ref x.1 x.2) ∧ T < n)) ≤
        1 / 100 + δPearlC q U.layout.N

/-- Completeness of the verdict: a planned run every one of whose requested tiles passes is accepted. -/
def AcceptOfTiles : Prop :=
  ∀ (i : Input) (opener : ℕ → ℕ → Except String TileOpening) (pl : Plan), plan i = .ok pl →
    (∀ pi tid, (pi, tid) ∈ pl.todo → ∃ p o, pl.passes[pi]? = some p ∧ opener pi tid = .ok o ∧
      checkTile p (noiseOf p tid) tid o = .pass) → (check i opener).accept = true

/-- Completeness, **open**: admissible operands always form. On rows of `k` finite words that pass the rules, the check's
noise, encoding and FP32 chain return values and no word is rejected as non-finite. -/
def AdmissibleForms : Prop :=
  ∀ (salt rootB : ByteArray) (index k : ℕ) (rows cols : List ℕ) (aRows bRows : List ByteArray),
    0 < k → k ≤ 2 ^ 16 → 128 ∣ k → aRows.length = rows.length → bRows.length = cols.length →
    (∀ b ∈ aRows ++ bRows, ∃ x s ρw αw βw, Words.parseRow b k = .ok x ∧ Words.s5Stats x = .ok (s, ρw, αw, βw) ∧
      Rule.rowPasses ρw αw x = true) →
    ∃ wn ops ch, Words.fixedNoise salt rootB k = .ok wn ∧
      Words.encode salt rootB wn index k rows aRows cols bRows = .ok ops ∧ Words.checked ops = .ok ch

end Verity.Constructions.Pouw.Plan
