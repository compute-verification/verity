module

public import Definitions.Slowdown.Fit

/-!
# A training bound (trusted)

A training bound (`Training`) is the one place an assumption about machine learning enters: premises on a reference
training algorithm divided into windows, and the count of counted multiplications they give for windows that each
read at most `S` bits of it. It reads no hardware and no amount. A route to a bound on training is one value of this
type, proved to hold (`Training.Holds`) once; the fit bound is `Training.fit` at a recipe.
-/

@[expose] public section

open InferenceOnly

namespace Slowdown.Security

open Verity ResourceAccounting Finset

/-- **A training bound**: premises on a reference training algorithm and the count they give. The algorithm is a
circuit `c` threaded by `T` and divided into `k` windows by a partition, each thread `u` started by the window
`start u`, with a set `I` of windows left out. `Prem` is the premises, which read nothing of the hardware or the
audits; `bound k S` is the most counted multiplications `k` windows hold when each reads at most `S` unregistered
input bits; and `Valid S` is the `S` at which the bound is defined. `Secure` is stated at any training bound that
holds (`Training.Holds`), so a route to a bound on training is one value of this type with that proof. -/
structure Training where
  Prem : ∀ {c : RegisteredCircuit} (T : Threading c) {k : ℕ}, Partition c.D k → Finset (Fin k) →
    (Fin T.m → Fin k) → Prop
  Valid : ℝ → Prop
  bound : ℕ → ℝ → ℝ
  bound_zero : ∀ S, bound 0 S = 0

open Classical in
/-- **The training bound holds**: for every circuit `c` threaded by `T`, every division `Q` of it into `k`
windows and every set `I` of windows left out, where the premises hold and each window outside `I` reads at most `S`
unregistered input bits, at an `S` the bound is defined at, the counted multiplications outside `I`'s windows number
at most `bound (k − |I|) S`. It is a statement about circuits alone. -/
def Training.Holds (tb : Training) : Prop :=
  ∀ {c : RegisteredCircuit} (T : Threading c) {k : ℕ} (Q : Partition c.D k) (I : Finset (Fin k))
    (start : Fin T.m → Fin k) (S : ℝ), tb.Valid S → tb.Prem T Q I start →
    (∀ j ∉ I, (freshInput c (Q.gates j) : ℝ) ≤ S) →
    ((T.M.filter fun g => ∀ j ∈ I, g ∉ Q.gates j).card : ℝ) ≤ tb.bound (k - I.card) S

/-- **A recipe**: the parameters of the fit bound's premises. `Nstar` is the fewest weights that reach the target
loss, `b_w` the bits a window reads for each weight it uses, `w_e` the bits it reads for each thread it works on but
didn't start, and `reuse` the most times a thread uses one weight. -/
structure Recipe where
  Nstar : ℕ
  b_w : ℝ
  w_e : ℝ
  reuse : ℕ

open Classical in
/-- **The fit bound**, a training bound at the recipe `p`. Its premises:

* a thread uses one weight at most `p.reuse` times;
* F3, the loss premise (`Assumptions.Reach` counted outside `I`): each thread started in a window outside `I` that
  works there uses at least `p.Nstar` distinct weights outside `I`'s windows;
* F1 and F4 (`Assumptions.Fits` at the windows outside `I`): each window outside `I` reads at least `p.b_w`
  unregistered input bits for each weight it uses and `p.w_e` for each thread it works on but didn't start.

The second and third are empirical premises about training, with `Assumptions.Reach`'s and `Assumptions.Fits`'s
failure cases. The count is `reuse · N* S² / (4 w_e (N* b_w − S))` a window, defined where `b_w ≥ 0`, `w_e > 0` and
`0 ≤ S < N* b_w`. -/
noncomputable abbrev Training.fit (p : Recipe) : Training where
  Prem := fun {c} T {_} Q I start => T.reuse ≤ p.reuse ∧
    (∀ u, start u ∉ I → (T.threadMults (Q.gates (start u)) u).Nonempty →
      p.Nstar ≤ (T.threadWeights (univ.filter fun g => ∀ j ∈ I, g ∉ Q.gates j) u).card) ∧
    ∀ j ∉ I, p.b_w * (T.weightsUsed (Q.gates j)).card + p.w_e * (T.entered Q start j).card ≤
      freshInput c (Q.gates j)
  Valid S := 0 ≤ p.b_w ∧ 0 < p.w_e ∧ 0 ≤ S ∧ S < p.Nstar * p.b_w
  bound k S := k * p.reuse * p.Nstar * S ^ 2 / (4 * p.w_e * (p.Nstar * p.b_w - S))
  bound_zero S := by simp

end Slowdown.Security
