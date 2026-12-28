import constructions.PearlPlus.Headline

/-! What is open, each item as a `Prop`, with what is proved toward it. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds Rounds.Execution Verity

/-- **Open: the sample is uniform.** The tickets drawn from the sources are within no source of
    uniform, at every total. Exact of no sample derived by a hash; the headline takes the distance η
    as its error term instead, and nothing here bounds η for a concrete hash. -/
def SampleUniform (S : Scheme) (t : Nat) (sources : List Message) : Prop :=
  ∀ ticket W, 0 < W → Within (fun c2 => S.sample (unword c2) ticket W) t sources W 0

/-- Toward it: every sample is within all the sources of uniform. This is an error of one: at
    η = `sources.length` the headline says nothing. -/
theorem within_all {Src : Type} (draw : Src → List Nat) (t : Nat) (sources : List Src) (W : Nat) :
    Within draw t sources W sources.length := fun _ =>
  Nat.le_trans (Nat.mul_le_mul_right _ List.countP_le_length) (Nat.le_add_left _ _)

/-- **Open: the verifier supplies the tickets.** Were the second challenge the t tickets themselves,
    k bits each, under a ticket of 2^k tickets, the sample would be uniform with no error. Pearl+
    does not run this way: its sample is derived from the source by a hash, and a ticket's total is
    the prover's. -/
def Direct (k t : Nat) : Prop :=
  Within (fun c : Nat => (List.range t).map fun j => c / 2 ^ (k * j) % 2 ^ k) t (List.range (2 ^ (k * t)))
    (2 ^ k) 0

/-- **Open: a break of the commitment is a collision of its hash**, and so is one salt for two
    sequences of declared roots. The library returns the break (`equation_binds`) and computes the
    salt from the declaration; the reductions are of the deployed functions, to SHA-512. -/
def Collides (hash : List Nat → Nat) : Prop := ∃ x y, x ≠ y ∧ hash x = hash y

def BreakCollides (S : Scheme) (hash : List Nat → Nat) : Prop := Break S → Collides hash

def SaltCollides (S : Scheme) (hash : List Nat → Nat) : Prop :=
  ∀ coin roots roots', roots ≠ roots' → S.salt coin roots = S.salt coin roots' → Collides hash

attribute [local irreducible] Toy.mix in
/-- Toward them: both hold of the toy scheme and its hash. -/
theorem Toy.breakCollides : BreakCollides Toy.scheme Toy.mix := by
  rintro ⟨_, root, i, v, v', π, π', differ, h, h'⟩
  change (Toy.mix π == root && π[i]? == some (Toy.mix v)) = true at h
  change (Toy.mix π' == root && π'[i]? == some (Toy.mix v')) = true at h'
  simp only [Bool.and_eq_true, beq_iff_eq] at h h'
  by_cases same : π = π'
  · subst same
    exact ⟨v, v', differ, Option.some.inj (h.2.symm.trans h'.2)⟩
  · exact ⟨π, π', same, h.1.trans h'.1.symm⟩

attribute [local irreducible] Toy.mix in
theorem Toy.saltCollides : SaltCollides Toy.scheme Toy.mix := by
  intro coin roots roots' differ same
  refine ⟨coin :: roots, coin :: roots', fun e => differ ?_, same⟩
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
