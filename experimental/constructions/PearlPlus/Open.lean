import constructions.PearlPlus.Headline

/-! What is open, each item as a `Prop`, with what is proved toward it. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity

/-- The only η at which every sample is within its sources of uniform, whatever the scheme:
    η = `sources.length`, at which the headline says nothing. η = 0 fails for every scheme once the
    prover may pick a total above the number of sources (`sample_not_uniform`, `Satisfiable.lean`);
    what η a concrete hash meets at the totals a prover lays out is not bounded here. -/
theorem within_all {Src : Type} (draw : Src → List Nat) (t : Nat) (sources : List Src) (W : Nat) :
    Within draw t sources W sources.length := fun _ =>
  Nat.le_trans (Nat.mul_le_mul_right _ List.countP_le_length) (Nat.le_add_left _ _)

/-- Two distinct inputs on which a hash agrees. -/
def Collision (hash : List Nat → Nat) (x y : List Nat) : Prop := x ≠ y ∧ hash x = hash y

/-- **Open: a collision of the commitment gives one of its hash**, by the extractor `f`, and so does
    one salt for two sequences of declared roots, by `g`. The library returns the commitment's pair
    (`equation_binds`: `bindPair`) and computes the salt from the declaration; the reductions are of
    the deployed functions, to SHA-512. -/
def BreakCollides (S : Scheme) (hash : List Nat → Nat) (f : Pair → List Nat × List Nat) : Prop :=
  ∀ p : Pair, p.Collides S → Collision hash (f p).1 (f p).2

def SaltCollides (S : Scheme) (hash : List Nat → Nat) (g : Nat → List Nat → List Nat → List Nat × List Nat) :
    Prop :=
  ∀ coin roots roots', roots ≠ roots' → S.salt coin roots = S.salt coin roots' →
    Collision hash (g coin roots roots').1 (g coin roots roots').2

/-- The toy scheme's extractor: the two values when the paths agree, else the two paths. -/
def Toy.breakPair (p : Pair) : List Nat × List Nat :=
  if p.path = p.path' then (p.value, p.value') else (p.path, p.path')

attribute [local irreducible] Toy.mix in
/-- Toward them: both hold of the toy scheme and its hash. -/
theorem Toy.breakCollides : BreakCollides Toy.scheme Toy.mix Toy.breakPair := by
  rintro ⟨_, root, i, v, π, v', π'⟩ ⟨differ, h, h'⟩
  change (Toy.mix π == root && π[i]? == some (Toy.mix v)) = true at h
  change (Toy.mix π' == root && π'[i]? == some (Toy.mix v')) = true at h'
  simp only [Bool.and_eq_true, beq_iff_eq] at h h'
  unfold Toy.breakPair
  by_cases same : π = π'
  · subst same
    simp only [ite_true]
    exact ⟨differ, Option.some.inj (h.2.symm.trans h'.2)⟩
  · simp only [same, ite_false]
    exact ⟨same, h.1.trans h'.1.symm⟩

attribute [local irreducible] Toy.mix in
theorem Toy.saltCollides : SaltCollides Toy.scheme Toy.mix fun coin roots roots' => (coin :: roots, coin :: roots') := by
  intro coin roots roots' differ same
  refine ⟨fun e => differ ?_, same⟩
  injection e

/-- What an honest prover's work must satisfy to be served: its messages survive the wire, each
    call's operand is declared, the commitment opens what it commits, every tile's rows are rows of
    its call's matrices, every tile's product is defined and keeps the rules, and the ticket has
    tickets. -/
structure Servable (S : Scheme) (w : Work) (c1 : Message) : Prop where
  declaration : dec S.width (w.declaration S) = w.operands.map S.commit
  ticket : ∀ m, w.form S c1 = some m →
    dec S.width m = (w.ticket S (S.salt (unword c1) (w.operands.map S.commit))).words
  openings : ∀ c2 m os, w.openings S c1 c2 = some m → m = enc S.width os → dec S.width m = os
  declared : ∀ call ∈ w.calls, call.1 < w.operands.length
  opens : ∀ domain vs i v, vs[i]? = some v → S.opens domain (S.commit vs) i v (S.path vs i) = true
  inRange : ∀ c g a b, (c, g, a, b) ∈ w.laid S → (∀ i ∈ g.rows, i < a.length) ∧ ∀ j ∈ g.cols, j < b.length
  admissible : ∀ c g a b, (c, g, a, b) ∈ w.laid S →
    ∃ words, S.product (S.salt (unword c1) (w.operands.map S.commit)) (S.commit b) c.shape g
      (rowsAt a g.rows) (rowsAt b g.cols) = some words ∧ S.rule c.shape g words = true
  ticketed : 0 < total S (w.ticket S (S.salt (unword c1) (w.operands.map S.commit)))

/-- **An honest run is accepted**, for every servable work and both challenges at their widths.
    Proved where the sample draws below the total (`Accepted.lean`: `honestRunAccepted`). That
    admissible rows keep the product defined on the deployed arithmetic is `Servable.admissible`,
    a premise of the work. -/
def HonestRunAccepted (S : Scheme) (saltBits sampleBits : Nat) : Prop :=
  ∀ (w : Work) (c1 c2 : Message), c1.length = saltBits → c2.length = sampleBits → Servable S w c1 →
    verdict S saltBits sampleBits (honest S w) (w.declaration S) c1 c2 = some [true]

end Constructions.PearlPlus
