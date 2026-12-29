module

public import Definitions.Poub.Guarantees.RemoteBinding
public import Proofs.Poub.Lemmas.RemoteBinding
public import Proofs.Hash.RowBinding
import Mathlib.Algebra.Order.Floor.Extended
import Mathlib.Algebra.Order.Interval.Basic
import Mathlib.Algebra.Order.Star.Real
import Mathlib.Analysis.Complex.UpperHalfPlane.Basic
import Mathlib.Analysis.SpecialFunctions.Bernstein
import Mathlib.Analysis.SpecialFunctions.Gamma.Basic
import Mathlib.Analysis.SpecialFunctions.Trigonometric.DerivHyp
import Mathlib.Combinatorics.Enumerative.DyckWord
import Mathlib.Combinatorics.SimpleGraph.Triangle.Removal
import Mathlib.Data.NNRat.Floor
import Mathlib.Data.Nat.Choose.Multinomial
import Mathlib.Geometry.Euclidean.Altitude
import Mathlib.NumberTheory.Chebyshev
import Mathlib.NumberTheory.Height.NumberField
import Mathlib.NumberTheory.Height.Projectivization
import Mathlib.NumberTheory.LucasLehmer
import Mathlib.NumberTheory.SelbergSieve
import Mathlib.RingTheory.Radical.NatInt
import Mathlib.Tactic.Echelon.Zsqrtd
import Mathlib.Tactic.NormNum.Irrational
import Mathlib.Tactic.NormNum.IsCoprime
import Mathlib.Tactic.NormNum.IsSquare
import Mathlib.Tactic.NormNum.LegendreSymbol
import Mathlib.Tactic.NormNum.ModEq
import Mathlib.Tactic.NormNum.NatFib
import Mathlib.Tactic.NormNum.NatLog
import Mathlib.Tactic.NormNum.NatSqrt
import Mathlib.Tactic.NormNum.Ordinal
import Mathlib.Tactic.NormNum.Parity
import Mathlib.Tactic.NormNum.Prime
import Mathlib.Tactic.NormNum.RealSqrt
import Mathlib.Topology.Sheaves.Init
import Proofs.Pouw.TS.Sampled
import Proofs.Pouw.RelativeSecurity
import Proofs.Pous.Prob

/-!
# The receipts' binding bound: the proof

Fix window `t` and a receipt `p`, and read a cut of coins and its continuations `cont t` (the other coins and the
earlier windows' openings coins kept, window `t`'s and the later ones fresh), which have `spliceAt`'s two identities
(`Binding.cont_left`, `Binding.cont_swap`).

* **The held row** (`Binding.held_cont`, `Binding.tally_le_held`). `Receipts.held` is the plurality of the rows the
  receipt shows over the cut's continuations (`ResourceAccounting.TS.plural`), so every continuation holds the cut's row, and
  no row is shown alone on more of them.
* **Per receipt** (`Plurality.moved_le_forked`, at `cont t`). A move shows the presented row against the plurality
  (`Plurality.Mov`), and the moves squared are at most the pairs of continuations showing two different rows
  (`Plurality.Frk`): `Pr[p moved]² ≤ Pr[p forked]`.
* **Over the window's receipts** (`Binding.window_le_draw`, at any draw). The union bound and Cauchy–Schwarz over `L_t` give
  `(Σ_p Pr[p moved])² ≤ |L_t|·Σ_p Pr[p forked]`. A run opens at most `s_t` receipts (`Binding.card_opened_le`), so
  `Σ_p Pr[p forked] ≤ s_t·Pr[some p forked]` (`Binding.sum_prob_le`). A forked receipt is accepted in both runs
  with two different rows: at one verifier, root and rank that is a SHA-512 collision among what the two checks hashed
  (`Hash.SecurityProofs.RowBinding`), the fork's break (`Receipts.Broken`), and otherwise the roots split
  (`Receipts.Split`).
* **Under `cr/sha-512`** (`Binding.fork_le_finder`). A break is a collision the window's fork finder outputs, so
  `fork_t ≤ Pr[finder succeeds] ≤ q_t²/2^513`.
* **Fixed roots** (`Binding.binding_le_of_fixed`). Where the window's cut fixes its receipts' roots, ranks and
  verifiers, `split_t = 0`, and `√(|L_t|·s_t·q_t²/2^513) = √(|L_t|·s_t)·q_t/2^256.5`.
-/

@[expose] public section

namespace ResourceAccounting.SecurityProofs.Remote

open Finset ResourceAccounting.TS ResourceAccounting.Remote.Sample Pouw.RelativeSecurity
open ResourceAccounting.SecurityProofs.TS.Plurality (Frk)

namespace Binding

/-- Events each of which names a member of a set of at most `k`: their probabilities sum to at most `k` times that of
some one of them. -/
theorem sum_prob_le {Y P : Type} [Fintype Y] (L : Finset P) (F : P → Y → Prop) (A : Y → Finset P) (k : ℕ)
    (hA : ∀ p y, F p y → p ∈ A y) (hk : ∀ y, (A y).card ≤ k) :
    ∑ p ∈ L, prob (F p) ≤ k * prob (fun y => ∃ p ∈ L, F p y) := by
  classical
  have key : ∀ y, (∑ p ∈ L, if F p y then 1 else 0 : ℕ) ≤ k * (if ∃ p ∈ L, F p y then 1 else 0) := by
    intro y
    split_ifs with h
    · rw [mul_one, ← Finset.card_filter]
      exact (Finset.card_le_card fun p hp => hA p y (Finset.mem_filter.1 hp).2).trans (hk y)
    · rw [mul_zero, Nat.le_zero]
      exact Finset.sum_eq_zero fun p hp => by simp [show ¬ F p y from fun hF => h ⟨p, hp, hF⟩]
  have hn : (∑ p ∈ L, (univ.filter (F p)).card : ℕ) ≤ k * (univ.filter fun y => ∃ p ∈ L, F p y).card := by
    calc (∑ p ∈ L, (univ.filter (F p)).card : ℕ) = ∑ p ∈ L, ∑ y, (if F p y then 1 else 0 : ℕ) := by
          simp only [Finset.card_filter]
      _ = ∑ y, ∑ p ∈ L, (if F p y then 1 else 0 : ℕ) := Finset.sum_comm
      _ ≤ ∑ y, k * (if ∃ p ∈ L, F p y then 1 else 0) := Finset.sum_le_sum fun y _ => key y
      _ = k * (univ.filter fun y => ∃ p ∈ L, F p y).card := by rw [← Finset.mul_sum, Finset.card_filter]
  unfold prob Claims.prUniform
  rw [← Finset.sum_div, mul_div_assoc']
  refine div_le_div_of_nonneg_right ?_ (Nat.cast_nonneg _)
  have := (Nat.cast_le (α := ℝ)).2 hn
  push_cast at this
  convert this using 2
  congr 2
  ext y
  simp

variable {n m : ℕ} {s : Fin n → ℕ} {κ : ℕ} {X : Type}

theorem cont_left (t : Fin n) (ω ζ ζ' : SampleCoins n κ X) : cont t (cont t ω ζ) ζ' = cont t ω ζ' := by
  unfold cont
  refine Prod.ext rfl (funext fun j => ?_)
  by_cases h : j < t <;> simp [h]

theorem cont_swap (t : Fin n) (ω ζ : SampleCoins n κ X) : cont t (cont t ω ζ) (cont t ζ ω) = ω := by
  unfold cont
  refine Prod.ext rfl (funext fun j => ?_)
  by_cases h : j < t <;> simp [h]

/-- **The held row reads only the cut**: every continuation of `ω` from window `t`'s cut holds `ω`'s row. -/
theorem held_cont [Fintype X] (D : Remote.Sample.Run n m s κ X) (R : Receipts n κ X)
    (prf : Fin n → Pous.Bits κ → Blocks m)
    (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (t : Fin n) (ω ζ : SampleCoins n κ X) (p : ℕ) :
    R.held (D.opened prf rest) t (cont t ω ζ) p = R.held (D.opened prf rest) t ω p :=
  ResourceAccounting.SecurityProofs.TS.Plurality.plural_sp (opens := R.Shows (D.opened prf rest) t p) (cont_left t) ω ζ

/-- **The held row is the likeliest**: no row is shown alone on more of window `t`'s continuations of `ω`. -/
theorem tally_le_held [Fintype X] (D : Remote.Sample.Run n m s κ X) (R : Receipts n κ X)
    (prf : Fin n → Pous.Bits κ → Blocks m)
    (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (t : Fin n) (ω : SampleCoins n κ X) (p : ℕ) (v : Hash.Row) :
    tally (cont t) (R.Shows (D.opened prf rest) t p) ω v ≤
      tally (cont t) (R.Shows (D.opened prf rest) t p) ω (R.held (D.opened prf rest) t ω p) :=
  ResourceAccounting.SecurityProofs.TS.Plurality.tally_le_plural ω v

theorem toReal_pr {α : Type} [Fintype α] (P : α → Prop) : (Pous.pr P).toReal = prob P := by
  unfold prob Claims.prUniform; simp only [Pous.pr_eq_card]
  rw [ENNReal.toReal_div, ENNReal.toReal_natCast, ENNReal.toReal_natCast]

theorem claims_pr {α : Type} [Fintype α] (P : α → Prop) : Claims.Pr P = prob P := by
  unfold Claims.Pr prob Claims.prUniform
  congr

/-- A window opens at most `s_t` receipts: its samples, `min(s_t, U_t)`. -/
theorem card_opened_le (D : Remote.Sample.Run n m s κ X) (prf : Fin n → Pous.Bits κ → Blocks m)
    (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (t : Fin n) (ω : SampleCoins n κ X) : (D.opened prf rest t ω).card ≤ s t := by
  unfold Run.opened openings
  exact Finset.card_image_le.trans ((Finset.card_range _).le.trans (by unfold Run.samples; exact min_le_left _ _))

/-- **Window `t`'s roots split under two accepted openings**: some receipt opened in `ω` and in its continuation on `ζ` is
accepted in both, at a verifier, root or rank that differs. -/
def SplitShown (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n)
    (ω ζ : SampleCoins n κ X) : Prop :=
  ∃ p ∈ O t ω, p ∈ O t (cont t ω ζ) ∧
    Hash.RowLeaf.accepts R.hash R.hash (R.verifier t ω p) (R.root t ω p) (R.rank t ω p) (R.opened t ω p) ∧
    Hash.RowLeaf.accepts R.hash R.hash (R.verifier t (cont t ω ζ) p) (R.root t (cont t ω ζ) p)
      (R.rank t (cont t ω ζ) p) (R.opened t (cont t ω ζ) p) ∧
    ¬ (R.verifier t (cont t ω ζ) p = R.verifier t ω p ∧ R.root t (cont t ω ζ) p = R.root t ω p ∧
      R.rank t (cont t ω ζ) p = R.rank t ω p)

theorem splitShown_le_split [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n) :
    prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) ≤ (R.split O t).toReal := by
  rw [Receipts.split, toReal_pr]
  exact prob_mono fun y ⟨p, hp, hp', _, _, h⟩ => ⟨p, hp, hp', h⟩

/-- **Window `t`'s share of the binding term, at any draw `O`** whose opened sets lie in `L` and hold at most `k`
receipts: at most `√(|L|·k·(fork_t + Pr[SplitShown]))`. -/
theorem window_le_draw [Fintype X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ) (t : Fin n)
    (L : Finset ℕ) (k : ℕ) (hL : ∀ ω, O t ω ⊆ L) (hk : ∀ ω, (O t ω).card ≤ k) :
    prob (fun ω => ∃ p ∈ O t ω, R.Moved O t ω p) ≤
      √(L.card * k * ((R.fork O t).toReal +
        prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) := by
  set a : ℕ → ℝ := fun p => prob (ResourceAccounting.SecurityProofs.TS.Plurality.Mov (cont t) (R.Shows O t p)) with ha
  set Fk : ℕ → SampleCoins n κ X × SampleCoins n κ X → Prop := fun p y => Frk (cont t) (R.Shows O t p) y.1 y.2
    with hFk
  have h1 : prob (fun ω => ∃ p ∈ O t ω, R.Moved O t ω p) ≤ ∑ p ∈ L, a p := by
    refine (prob_mono fun ω hω => ?_).trans
      (prob_exists_le L fun p ω => ResourceAccounting.SecurityProofs.TS.Plurality.Mov (cont t) (R.Shows O t p) ω)
    obtain ⟨p, hp, hacc, hne⟩ := hω
    exact ⟨p, hL ω hp, (R.opened t ω p).row, ⟨hp, hacc, rfl⟩, hne⟩
  have hsq : ∀ p, a p ^ 2 ≤ prob (Fk p) := fun p =>
    ResourceAccounting.SecurityProofs.TS.Plurality.moved_le_forked (opens := R.Shows O t p) (cont_left t) (cont_swap t)
  have hsum : ∑ p ∈ L, prob (Fk p) ≤ k * prob (fun y => ∃ p ∈ L, Fk p y) :=
    sum_prob_le L Fk (fun y => O t y.1) k (fun p y h => by
      obtain ⟨v, v', ⟨hp, -⟩, -⟩ := h
      exact hp) (fun y => hk y.1)
  have hbreak : prob (fun y => ∃ p ∈ L, Fk p y) ≤ (R.fork O t).toReal +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2) := by
    rw [Receipts.fork, toReal_pr]
    refine (prob_mono fun y hy => ?_).trans (prob_or_le _ _)
    obtain ⟨p, -, v, v', ⟨hp, hac, rfl⟩, ⟨hp', hac', rfl⟩, hne⟩ := hy
    by_cases hf : R.verifier t (cont t y.1 y.2) p = R.verifier t y.1 p ∧
        R.root t (cont t y.1 y.2) p = R.root t y.1 p ∧ R.rank t (cont t y.1 y.2) p = R.rank t y.1 p
    · left
      obtain ⟨hv, hr, hk'⟩ := hf
      rw [hv, hr, hk'] at hac'
      rcases Hash.SecurityProofs.RowBinding R.hash R.hash _ _ _ _ _ hac hac' with h | h | h
      · exact absurd h hne
      · exact ⟨p, hp, hp', Or.inl (by rw [hv, hk']; exact h)⟩
      · exact ⟨p, hp, hp', Or.inr (by rw [hv]; exact h)⟩
    · exact Or.inr ⟨p, hp, hp', hac, hac', hf⟩
  have hA : 0 ≤ ∑ p ∈ L, a p := Finset.sum_nonneg fun p _ => prob_nonneg _
  have hfin : (∑ p ∈ L, a p) ^ 2 ≤ L.card * k * ((R.fork O t).toReal +
      prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2)) := by
    calc (∑ p ∈ L, a p) ^ 2 ≤ L.card * ∑ p ∈ L, a p ^ 2 := sq_sum_le_card_mul_sum_sq
      _ ≤ L.card * ∑ p ∈ L, prob (Fk p) :=
          mul_le_mul_of_nonneg_left (Finset.sum_le_sum fun p _ => hsq p) (Nat.cast_nonneg _)
      _ ≤ L.card * (k * ((R.fork O t).toReal +
            prob (fun y : SampleCoins n κ X × SampleCoins n κ X => SplitShown R O t y.1 y.2))) :=
          mul_le_mul_of_nonneg_left (hsum.trans (mul_le_mul_of_nonneg_left hbreak (Nat.cast_nonneg _)))
            (Nat.cast_nonneg _)
      _ = _ := by ring
  exact h1.trans ((Real.sqrt_sq hA).symm.le.trans (Real.sqrt_le_sqrt hfin))

/-- A fork break is a collision the window's fork finder outputs, at any draw. -/
theorem fork_le_finder_draw [Fintype X] [Nonempty X] (R : Receipts n κ X) (O : Fin n → SampleCoins n κ X → Finset ℕ)
    (t : Fin n) (q : ℕ) : (R.fork O t).toReal ≤ (R.finder O t q).Pr (fun u => (R.hash u).bytes) := by
  rw [Receipts.fork, toReal_pr, Claims.Finder.Pr, claims_pr]
  refine prob_mono (Ω := SampleCoins n κ X × SampleCoins n κ X) fun y hy => ?_
  have hex : ∃ uv, R.Finds O t y.1 y.2 uv := by
    obtain ⟨p, hp, hp', h | h⟩ := hy
    · obtain ⟨u, hu, v, hv, hc⟩ := h
      exact ⟨(u, v), hc, p, hp, hp', Or.inl ⟨hu, hv⟩⟩
    · obtain ⟨u, hu, v, hv, hc⟩ := h
      exact ⟨(u, v), hc, p, hp, hp', Or.inr ⟨hu, hv⟩⟩
  refine ⟨hex.choose.1, hex.choose.2, ?_, hex.choose_spec.1⟩
  simp [Receipts.finder, hex]

/-- **Window `t`'s share of the binding term** is at most `√(|L_t|·s_t·(fork_t + split_t))`. -/
theorem window_le [Fintype X] (D : Remote.Sample.Run n m s κ X) (R : Receipts n κ X)
    (prf : Fin n → Pous.Bits κ → Blocks m)
    (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (L : Fin n → Finset ℕ) (hL : ∀ t ω, D.opened prf rest t ω ⊆ L t)
    (t : Fin n) :
    prob (fun ω => ∃ p ∈ D.opened prf rest t ω, R.Moved (D.opened prf rest) t ω p) ≤
      √((L t).card * s t * ((R.fork (D.opened prf rest) t).toReal + (R.split (D.opened prf rest) t).toReal)) :=
  (window_le_draw R (D.opened prf rest) t (L t) (s t) (hL t) (card_opened_le D prf rest t)).trans
    (Real.sqrt_le_sqrt (mul_le_mul_of_nonneg_left (add_le_add le_rfl (splitShown_le_split R (D.opened prf rest) t))
      (by positivity)))

/-- A fork break is a collision the window's fork finder outputs. -/
theorem fork_le_finder [Fintype X] [Nonempty X] (D : Remote.Sample.Run n m s κ X) (R : Receipts n κ X)
    (prf : Fin n → Pous.Bits κ → Blocks m) (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (t : Fin n) (q : ℕ) :
    (R.fork (D.opened prf rest) t).toReal ≤ (R.finder (D.opened prf rest) t q).Pr (fun u => (R.hash u).bytes) :=
  fork_le_finder_draw R (D.opened prf rest) t q

end Binding

/-- **The receipts' binding term, in its fork form** (`ResourceAccounting.Guarantees.Remote.ReceiptsBindingOfFork`). -/
theorem ReceiptsBindingOfFork : ResourceAccounting.Guarantees.Remote.ReceiptsBindingOfFork := by
  intro n m s κ X _ D R prf rest L hL
  rw [Receipts.binding, Binding.toReal_pr]
  refine (prob_mono fun ω hω => ?_).trans ((prob_exists_le Finset.univ fun t ω =>
    ∃ p ∈ D.opened prf rest t ω, R.Moved (D.opened prf rest) t ω p).trans
      (Finset.sum_le_sum fun t _ => Binding.window_le D R prf rest L hL t))
  obtain ⟨t, h⟩ := hω
  exact ⟨t, Finset.mem_univ _, h⟩

/-- **The receipts' binding term under `cr/sha-512`** (`ResourceAccounting.Guarantees.Remote.ReceiptsBindingOfCR`). -/
theorem ReceiptsBindingOfCR : ResourceAccounting.Guarantees.Remote.ReceiptsBindingOfCR := by
  intro n m s κ X _ _ D R prf rest L q hL hq
  refine (ReceiptsBindingOfFork D R prf rest L hL).trans (Finset.sum_le_sum fun t _ => Real.sqrt_le_sqrt ?_)
  refine mul_le_mul_of_nonneg_left (add_le_add ?_ le_rfl) (by positivity)
  exact (Binding.fork_le_finder D R prf rest t (q t)).trans (hq t (q t) fun _ => le_rfl)

namespace Binding

variable {n m : ℕ} {s : Fin n → ℕ} {κ : ℕ} {X : Type}

/-- **Fixed roots**: where every window's cut fixes its receipts' verifiers, roots and ranks, the roots never split,
and under `cr/sha-512` the binding term is at most `Σ_t √(|L_t|·s_t)·q_t/2^256.5`, `ledger.binding`'s charge. -/
theorem binding_le_of_fixed [Fintype X] [Nonempty X] (D : Remote.Sample.Run n m s κ X) (R : Receipts n κ X)
    (prf : Fin n → Pous.Bits κ → Blocks m) (rest : SampleCoins n κ X → Fin n → ℕ → ℕ) (L : Fin n → Finset ℕ)
    (q : Fin n → ℕ) (hL : ∀ t ω, D.opened prf rest t ω ⊆ L t)
    (hq : ∀ t, Claims.StrictBirthday (fun u => (R.hash u).bytes) (R.finder (D.opened prf rest) t (q t)))
    (hF : ∀ t ω ζ p, R.verifier t (cont t ω ζ) p = R.verifier t ω p ∧ R.root t (cont t ω ζ) p = R.root t ω p ∧
      R.rank t (cont t ω ζ) p = R.rank t ω p) :
    (R.binding (D.opened prf rest)).toReal ≤ ∑ t, √((L t).card * s t) * q t / 2 ^ (256.5 : ℝ) := by
  refine (ReceiptsBindingOfCR D R prf rest L q hL hq).trans (le_of_eq (Finset.sum_congr rfl fun t _ => ?_))
  have hs : (R.split (D.opened prf rest) t).toReal = 0 := by
    rw [Receipts.split, toReal_pr]
    have : (fun y : SampleCoins n κ X × SampleCoins n κ X => R.Split (D.opened prf rest) t y.1 y.2) = fun _ => False := by
      funext y
      exact propext ⟨fun ⟨p, _, _, h⟩ => h (hF t y.1 y.2 p), False.elim⟩
    rw [this]
    unfold prob Claims.prUniform
    simp
  have h2 : √((2 : ℝ) ^ (513 : ℝ)) = 2 ^ (256.5 : ℝ) := by
    rw [Real.sqrt_eq_rpow, ← Real.rpow_mul (by norm_num)]
    norm_num
  rw [hs, add_zero, Real.sqrt_mul (by positivity), Real.sqrt_div (by positivity), Real.sqrt_sq (by positivity), h2,
    mul_div_assoc]

end Binding

end ResourceAccounting.SecurityProofs.Remote
