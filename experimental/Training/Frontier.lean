import security.Composition
import Training.Task
import Training.Weights

/-! The empirical claim concerns all candidate learners in a fixed
    experiment. It carries no verifier, salts or declared circuit. -/
set_option autoImplicit false
namespace Verity.Learning
variable {U W : Type} {task shape : U → Prop} {size : U → Nat} {G : Nat}

theorem counterexample (a : U) (learns : task a) (cheap : size a < G)
    (structureOK : shape a) : ¬lowerBound task size shape G :=
  fun floor => Nat.not_le_of_gt cheap (floor a learns structureOK)

/-- Equivalent phrasing for a training experiment. A successful learner
    within budget B must violate the proposed structural constraint. -/
theorem below_iff {B : Nat} : lowerBound task size shape (B+1) ↔
    ∀ a, task a → size a ≤ B → ¬shape a := by
  constructor
  · exact fun floor a ok cheap fitsShape => Nat.not_le_of_gt (floor a ok fitsShape) cheap
  · intro necessary a ok eligible
    exact Nat.lt_of_not_ge fun cheap => necessary a ok cheap eligible

/-- A permitted alternative learner may cost extra. Reproducing an
    output licenses this step only if the task is preserved. -/
theorem lowerBound.transfer (floor : lowerBound task size shape G)
    {a b : U} {extra : Nat} (sameTask : task a → task b) (eligible : shape b)
    (cost : size b ≤ size a + extra) (ok : task a) : G ≤ size a + extra :=
  Nat.le_trans (floor b (sameTask ok) eligible) cost

/-- A learning task is a property of the fixed candidate, evaluated on
    its whole task family. Verdict randomness is a different population.
    The evidence must imply a family property, even on a single good run. -/
theorem lowerBound.sound (floor : lowerBound task size shape G)
    (a : U) {B δ : Nat} (gap : B < G)
    (runs : List W) (one evidence : W → Prop)
    (miss : hits runs (fun w => one w ∧ ¬evidence w) ≤ δ)
    (enforce : ∀ w, one w → evidence w → shape a) :
    hits runs (fun w => one w ∧ task a ∧ size a ≤ B) ≤ δ := by
  refine Nat.le_trans (hits.mono runs ?_) miss
  intro w h
  exact ⟨h.1,fun good => Nat.not_le_of_gt gap
    (Nat.le_trans (floor a h.2.1 (enforce w h.1 good)) h.2.2)⟩

/-- Rule out cheap successful training except on the original accounting
    exceptions. The structure of the empirical conjecture is fixed before
    any interaction. Its input family W is independent of the choice
    of verification trial V in the sense of quantifier order. -/
theorem weights_sound {Op : Nat → Type} {I V Check : Type} {p q t c k B : Nat}
    (eval : ∀ {a}, Op a → Bits a → Bool) (free : W → I → Bool)
    (code : U → CircuitDescription Op) (x : ∀ a, W → (code a).Trace)
    (macs : ∀ a, MACs (code a))
    (floor : lowerBound task (fun a => (PoUW.gates (code a)).length)
      (fun a => (macs a).phi3 eval free (fun w => (code a).evaluate eval (x a w)) p q (t*c) (t*k)) G)
    (a : U) (gap : B < G) (pos : 0 < p) (valid : p ≤ q)
    (runs : List V) (one : V → Prop) (checks : List Check)
    (claim : Check → V → Prop) (error : Check → Nat)
    (miss : ∀ i ∈ checks, hits runs (fun v => one v ∧ ¬claim i v) ≤ error i)
    (account : ∀ v, one v → (∀ i ∈ checks, claim i v) → ∃ r loss,
      (macs a).blockCover eval free (fun w => (code a).evaluate eval (x a w)) c k t r loss ∧
      r * (p * (macs a).total) ≤ q * ((macs a).total - loss)) :
    hits runs (fun v => one v ∧ task a ∧ (PoUW.gates (code a)).length ≤ B) ≤
      (checks.map error).sum := by
  let evidence := fun v => ∀ i ∈ checks, claim i v
  apply floor.sound a gap runs one evidence
  · exact Security.joint runs one checks claim error miss
  intro v yes ok
  obtain ⟨_,_,cover,share⟩ := account v yes ok
  exact (macs a).covered eval free _ cover pos valid share

end Verity.Learning

/-! enwik8-v1. An experimental instance of security.Models.Training.lowerBound.
    The input population, circuit inventory, evaluator and targets come from
    the study. [Training calibration](../../calibration/learning/README.md#training-calibration)
    estimates the loss thresholds from reference runs. The weights-only floor
    and decoder budgets below are trial settings, separate from the naive
    all-operand calculation. No benchmark numbers are postulated as axioms. -/
namespace Verity.Learning.Enwik8
variable {Op : Nat → Type} {A W I : Type} {n : Nat}

/-- A indexes precommitted continuation programs, W all allowed inputs.
    Each circuit reads constants and free bits, and returns one fixed-size
    predictor. Each limit is an inclusive micro-bpb threshold at the requested
    gain percentage, or none outside calibration support. -/
structure Study (Op : Nat → Type) (A W I : Type) (n : Nat) where
  eval : ∀ {a}, Op a → Bits a → Bool
  free : W → I → Bool
  code : A → CircuitDescription Op
  feed : ∀ a, (code a).Gate → Bool ⊕ I
  read : ∀ a, Fin n → (code a).Gate
  projections : ∀ a, MACs (code a)
  reference : A
  starts : Fin 8 → W
  loss : W → Bits n → Nat
  limit : Nat → Fin 10 → W → Option Nat

namespace Study
variable (s : Study Op A W I n)

def trace (a : A) (w : W) : (s.code a).Trace :=
  (s.code a).evaluate s.eval (Sum.elim id (s.free w) ∘ s.feed a)

def size (a : A) := (PoUW.gates (s.code a)).length

/-- The learner returns the predictor on the fixed output wires. The test
    sees this predictor and the start. The learner sees only the free inputs. -/
def train (a : A) (w : W) : Bits n := s.trace a w ∘ s.read a

/-- One task per gain in equivalent pre-training compute, expressed in percent.
    Calibration supplies the largest passing loss for each start and estimate.
    A missing threshold gives no evidence of a hit. The same candidate must
    clear each estimate, but the seven successful starts can differ. -/
def reaches (gainPct : Nat) (a : A) : Prop :=
  ∀ i : Fin 10, learns (List.finRange 8)
    (fun j model => ∃ threshold, s.limit gainPct i (s.starts j) = some threshold ∧
      s.loss (s.starts j) model ≤ threshold)
    7 (s.train a ∘ s.starts)

/-- The weights-only trial fixes the +10% milestone. -/
def passes (a : A) : Prop := s.reaches 10 a

/-- One forward pass worth of eligible projection gates, fixed across
    candidates. The reference is the full 16-update continuation. -/
def allowance := (s.projections s.reference).total / 16

def recoverable (a : A) : Prop :=
  (s.projections a).coversExcept s.eval s.free (s.trace a) s.allowance 64000000 1048576

/-- Trial floor, rounded up. This is an open conjecture, conditional on the
    stated study scope. Reference success is a separate calibration check. -/
def conjecture : Prop :=
  lowerBound s.passes s.size s.recoverable ((5 * s.size s.reference + 3) / 4)

/-- Blue's obstruction, expressed using the crossed arrow. -/
theorem blue_iff : s.conjecture ↔
    ∀ a, s.passes a → 4 * s.size a < 5 * s.size s.reference →
    ∀ S : List (s.projections a).Use, S.Nodup →
      (s.projections a).total ≤ (s.projections a).mass S + s.allowance →
      (s.free ↛[s.eval, 64000000, 1048576] (s.projections a).weights (s.trace a) S) := by
  constructor
  · intro floor a ok small S once cover decoder
    have h := floor a ok ⟨S,once,cover,decoder⟩
    omega
  · intro blocked a ok witness
    obtain ⟨S,once,cover,decoder⟩ := witness
    have h : ¬ 4 * s.size a < 5 * s.size s.reference :=
      fun small => blocked a ok small S once cover decoder
    omega

/-- Exact negation. Red needs one learner and one joint decoder. -/
theorem red_iff : ¬s.conjecture ↔
    ∃ a, s.passes a ∧ 4 * s.size a < 5 * s.size s.reference ∧ s.recoverable a := by
  classical
  constructor
  · intro no
    apply Classical.byContradiction
    intro absent
    apply no
    intro a ok witness
    have h : ¬ 4 * s.size a < 5 * s.size s.reference :=
      fun small => absent ⟨a,ok,small,witness⟩
    omega
  · rintro ⟨a,ok,small,witness⟩ floor
    have h := floor a ok witness
    omega

/-- Cancel unpriced operations at any common nonnegative gate prices. The
    experiment supplies the two cost decompositions, a learning result and
    the reconstruction witness. No bound on any individual price is needed. -/
theorem red_of_shared_cost {J : Type} (a : A)
    (ok : s.passes a) (witness : s.recoverable a)
    (priced : A → Nat) (ops : List J) (uses : A → J → Nat) (price : J → Nat)
    (candidate : s.size a ≤ priced a + (ops.map fun j => uses a j * price j).sum)
    (baseline : priced s.reference +
      (ops.map fun j => uses s.reference j * price j).sum ≤ s.size s.reference)
    (strict : 4 * priced a < 5 * priced s.reference)
    (shared : ∀ j ∈ ops, 4 * uses a j ≤ 5 * uses s.reference j) :
    ¬s.conjecture := by
  have rest : 4 * (ops.map fun j => uses a j * price j).sum ≤
      5 * (ops.map fun j => uses s.reference j * price j).sum := by
    clear candidate baseline
    induction ops with
    | nil => simp
    | cons j js ih =>
      have head := Nat.mul_le_mul_right (price j) (shared j (by simp))
      have tail := ih (fun k h => shared k (by simp [h]))
      simp only [List.map_cons, List.sum_cons, Nat.mul_add]
      rw [Nat.mul_assoc, Nat.mul_assoc] at head
      exact Nat.add_le_add head tail
  exact s.red_iff.mpr ⟨a, ok, by omega, witness⟩

end Study
end Verity.Learning.Enwik8
