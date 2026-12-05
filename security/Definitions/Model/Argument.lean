module

public import Definitions.Core.Draw

/-!
# The security argument (trusted)

One run of the protocol is an interaction of three programs, `(y, C, b) ← ⟨P*(z), A, V⟩`: the developer's program
`P*` on its input `z`, the attester `A` and the verifier `V`. `Interaction` is that run. Its game is the attester's
and the verifier's side: their coins, the messages they take from the developer, and their output, which is all the
verifier has when the run ends. The verdict `b` is a function of that output. A developer's program plays the game
(`play`), each of its messages a function of the coins flipped before it, and computes a circuit `C` (`circuit`),
which the output does not hold. `y`, what the developer delivers, is read by no statement here.

Everything else is a set of circuits. The feasible ones are a set `H` and the prohibited ones a set `B`, and a
subprotocol narrows the developer's circuit to a set. To the argument a subprotocol at its public parameters is that
narrowing (`Narrowing`): a verdict, the set it enforces, both read off the verifier's output, and an error. Its one
guarantee is that it enforces its set (`Narrowing.Enforces`): for every program, the verifier accepts while the
program's circuit is outside the set with probability at most the error. That is `Verity.Sound`, the tree's one form
of soundness, at the run against each program (`Interaction.run`), the game with the program's messages played, for
the claim that the program's circuit is in the set.

Guarantees are built from guarantees in five ways, and errors only add:

* together (`Narrowing.all`, `Guarantees.Composed`): a list accepts where each does and enforces what all do. A
  deployment is the list of the subprotocols it runs.
* behind a verdict (`Narrowing.behind`, `Guarantees.Stands`): a verdict that is sound for a subprotocol's verdict
  enforces its set. An outer proof that an inner verifier accepted is such a verdict, and so is a release by the ZK
  server.
* on a sample (`Guarantees.Sampled`): a check of the sample's units, of values fixed before the sample, is a
  guarantee about all the units: those that are wrong are a set the sample would have hit.
* at its own coins (`Guarantees.OwnCoins`): a guarantee over one part's coins, at every value of the others', is
  one over all the run's coins, for a developer who sends no message.
* weakened: a stricter verdict, a larger set, a larger error. An amount read off an enforced set is one.

A guarantee is proved one program at a time (`Guarantees.Fixed`): against a program the run is its coins alone, the
verifier's output a function of them (`Interaction.AtCoins`), and a guarantee at those coins for each program is
one over the run. So a subprotocol stated for a developer fixed before the coins is stated for the run, its verdict
the verifier's.

A subprotocol's own guarantee is stated in a game of its own, about a prover of that game. It reaches the run by
one premise, the subprotocol's tie (`Interaction.Plays`): the run is that game, and the program's circuit is in a
set of circuits the game fixes at its prover and outcome. With the tie the game's guarantee is the subprotocol's
over the run (`Guarantees.Played`).

The argument is `Guarantees.Argument`, the protocol's soundness: where a subprotocol enforces its set and no feasible
circuit in it is prohibited, the verifier accepts while the developer's circuit is feasible and prohibited with
probability at most the error.

Nothing here names a subprotocol, a hardware or a prohibited circuit. `Definitions.Model` gives `H`, `B` and the
sets that exclude `B` on `H`, and `Definitions.System` the subprotocols that enforce them.

An attester's record is part of the output. As a subprotocol (`Narrowing.attester`) it enforces the circuits of
which its record is what it observed, and that it does is the trust in the device. A deployment with no attester has
none in its list.
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v w

/-- **The game against a strategy**: `g` with the messages of `s` played, a game of the coins alone. -/
def Game.against {α : Type} : (g : Game α) → g.Strategy → Game α
  | .ret a, _ => .ret a
  | .send _ k, s => Game.against (k s.1) s.2
  | @Game.coin _ C _ _ k, s => .coin C fun c => Game.against (k c) (s c)

/-- **One run of the protocol**, `(y, C, b) ← ⟨P*(z), A, V⟩`, with outputs `α` and circuits `C`. -/
structure Interaction (α : Type) (C : Type u) where
  /-- the attester's and the verifier's side: their coins, the developer's messages and their output -/
  game : Game α
  /-- the developer's programs, each with its input -/
  Program : Type v
  /-- the messages a program sends, each a function of the coins before it -/
  play : Program → game.Strategy
  /-- the developer's circuit: what the program computes in the run that ends with the output `a` -/
  circuit : Program → α → C

namespace Interaction

variable {α : Type} {C : Type u}

/-- **The run against the program `P`**: the game with `P`'s messages played. -/
def run (I : Interaction.{u, v} α C) (P : I.Program) : Game α := I.game.against (I.play P)

/-- **The run of coins alone**: the developer sends no message, and `world ω` is its circuit at the coins `ω`. One
program, fixed before the coins: a statement at this run quantifies the developer outside it. -/
abbrev coins (Ω : Type) [Fintype Ω] [Nonempty Ω] (world : Ω → C) : Interaction.{u, 0} Ω C :=
  ⟨Game.draw Ω, Unit, fun _ _ => PUnit.unit, fun _ ω => world ω⟩

/-- **The run against `P` is the coins `Ω`**, the verifier's output at the coins `ω` being `out ω`: every event of
the output is as likely over the run as over a uniform `ω`. -/
def AtCoins (I : Interaction.{u, v} α C) (P : I.Program) {Ω : Type} [Fintype Ω] [Nonempty Ω] (out : Ω → α) : Prop :=
  ∀ Ev : α → Prop, Game.value Ev (I.run P) = Game.value (fun ω => Ev (out ω)) (Game.draw Ω)

/-- **The run is a subprotocol's own game, its circuit in the set that game fixes** (a tie). `G` is the
subprotocol's game, `strat A` the messages its prover `A` sends, and `K` the provers its guarantee is about. For
every program the run against it is coins `Ξ` of the other parts and then `G` against a prover `A ξ` of `K`, the
verifier's output `out ξ o` at the game's outcome `o`. The game accepts (`accept (A ξ) o`) wherever the verifier's
verdict does, and the program's circuit is in `S (A ξ) o`, the circuits the game fixes at that prover and
outcome. -/
def Plays (I : Interaction.{u, v} α C) {β : Type} {Adv : Type*} (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (verdict : α → Prop) : Prop :=
  ∀ P, ∃ (Ξ : Type) (_ : Fintype Ξ) (_ : Nonempty Ξ) (A : Ξ → Adv) (out : Ξ → β → α),
    (∀ Ev, Game.value Ev (I.run P) = Game.avg fun ξ => Game.prob (fun o => Ev (out ξ o)) G (strat (A ξ))) ∧
      ∀ ξ, A ξ ∈ K ∧ ∀ o, (verdict (out ξ o) → accept (A ξ) o) ∧ I.circuit P (out ξ o) ∈ S (A ξ) o

end Interaction

/-- **A narrowing**: what a subprotocol at its public parameters is to the argument, on the verifier's outputs `α`
and about circuits `C`. -/
structure Narrowing (α : Type) (C : Type*) where
  /-- its verdict at an output -/
  verdict : α → Prop
  /-- the circuits it enforces at an output -/
  enforced : α → Set C
  /-- its error -/
  error : ℝ≥0∞

namespace Narrowing

variable {α : Type} {C : Type u}

/-- **The subprotocol enforces its set** in the run `I`: for every program, the verifier accepts while the
program's circuit is outside the set with probability at most the error. -/
abbrev Enforces (p : Narrowing α C) (I : Interaction.{u, v} α C) : Prop :=
  ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ p.enforced a) p.error

/-- **Subprotocols run together**: the list accepts where each of its subprotocols does, enforces what all of them
enforce, and its error is theirs added. The empty list accepts every output and enforces every circuit. -/
def all (ps : List (Narrowing α C)) : Narrowing α C where
  verdict a := ∀ p ∈ ps, p.verdict a
  enforced a := {M | ∀ p ∈ ps, M ∈ p.enforced a}
  error := (ps.map (·.error)).sum

/-- **The subprotocol behind a verdict**: `verdict'` in place of its verdict, the same set, and to its error added
the error `κ` with which `verdict'` is sound for its verdict. -/
def behind (p : Narrowing α C) (verdict' : α → Prop) (κ : ℝ≥0∞) : Narrowing α C :=
  ⟨verdict', p.enforced, κ + p.error⟩

/-- **The subprotocol at a threshold**: it accepts where `p` does and the check `ok` of the output passes, and it
enforces the one set `D`, a public parameter, at every output. -/
def threshold (p : Narrowing α C) (ok : α → Prop) (D : Set C) : Narrowing α C :=
  ⟨fun a => p.verdict a ∧ ok a, fun _ => D, p.error⟩

/-- **The subprotocol at outputs `β`** that `f` takes into `α`. -/
def comap {β : Type} (f : β → α) (p : Narrowing α C) : Narrowing β C :=
  ⟨fun b => p.verdict (f b), fun b => p.enforced (f b), p.error⟩

/-- **An attester**: an auditor's device that observes `obs M` of the circuit `M`. `record a` is its record in the
output `a`, and `verdict` the verifier's check of that record. It enforces the circuits of which the record is the
observation. -/
def attester {R : Type*} (verdict : α → Prop) (obs : C → R) (record : α → R) (error : ℝ≥0∞) : Narrowing α C :=
  ⟨verdict, fun a => {M | obs M = record a}, error⟩

end Narrowing

namespace Guarantees

/-- **Subprotocols that each enforce their set enforce them together, with the errors added.** In one run `I`:
where each subprotocol of `ps` enforces its set, the verifier accepts for all of them while the program's circuit is
outside one of the sets with probability at most their errors' sum. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (ps : List (Narrowing α C)),
    (∀ p ∈ ps, p.Enforces I) → (Narrowing.all ps).Enforces I

/-- **A verdict that is sound for a subprotocol's verdict enforces its set.** Where against every program the run
is sound for "`p` accepts" under the verdict `verdict'` with error `κ`, and `p` enforces its set, `p` behind
`verdict'` does, with the errors added. -/
def Stands : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Narrowing α C) (verdict' : α → Prop) (κ : ℝ≥0∞),
    (∀ P, Sound (I.run P) verdict' p.verdict κ) → p.Enforces I → (p.behind verdict' κ).Enforces I

/-- **A subprotocol that enforces a set read off the output enforces a public one.** Where `p` enforces its set
and, at every output that passes the check `ok`, its set is within `D`, `p` at the threshold enforces `D`, with the
same error. An amount an audit reports becomes a threshold the verifier compares it with. -/
def Thresholded : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Narrowing α C) (ok : α → Prop) (D : Set C),
    p.Enforces I → (∀ a, ok a → p.enforced a ⊆ D) → (p.threshold ok D).Enforces I

/-- **A check of a sample is a guarantee about every unit.** The run: the developer commits (`g`, with output `a`),
which fixes the units `bad a` at which the committed values are wrong; the verifier flips the coins of the design
`L`; and the sample's units are checked (`check a ω`, with the verdict `accept a ω`). Where at every commitment and
sample the check is sound for "no unit of the sample is bad" with error `ε`, the run is sound against every
strategy, at every cutoff `δ`, for "the bad units are a set the sample misses with probability more than `δ`", with
error `δ + ε`. -/
def Sampled : Prop :=
  ∀ {α β U : Type} (g : Game α) (L : SamplingDesign U) (check : α → L.Ω → Game β) (accept : α → L.Ω → β → Prop)
    (bad : α → Finset U) (ε : ℝ≥0∞),
    (∀ a ω, Sound (check a ω) (accept a ω) (fun _ => Disjoint (L.draw ω) (bad a)) ε) →
    ∀ δ, Sound (g.bind fun a => .coin L.Ω fun ω => (check a ω).map fun b => (a, ω, b))
      (fun x => accept x.1 x.2.1 x.2.2) (fun x => δ < L.missProb (bad x.1)) (δ + ε)

/-- **A guarantee over a part's own coins is one over all the coins.** The run's coins are a coin `Ω t` for each
of its `T` parts, uniform and independent, the developer sends no message, and `world ξ` is its circuit at the coins
`ξ`. Where at every value `ξ` of the coins the subprotocol `p` enforces its set over part `t`'s coin, the others' as
in `ξ`, it enforces it over all the coins, with the same error. The other parts' coins are advice the guarantee
holds against. -/
def OwnCoins : Prop :=
  ∀ {T : ℕ} {Ω : Fin T → Type} [∀ t, Fintype (Ω t)] [∀ t, Nonempty (Ω t)] {C : Type*} (world : (∀ t, Ω t) → C)
    (p : Narrowing (∀ t, Ω t) C) (t : Fin T),
    (∀ ξ, (p.comap (Function.update ξ t)).Enforces
      (Interaction.coins (Ω t) fun a => world (Function.update ξ t a))) →
    p.Enforces (Interaction.coins (∀ t, Ω t) world)

/-- **A guarantee for each program at its coins is one over the run.** Where for every program `P` the run
against it is some coins `Ω` with the verifier's output `out ω` (`Interaction.AtCoins`), and at those coins `p`
enforces its set of `P`'s circuit, `p` enforces its set in the run. -/
def Fixed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Narrowing α C),
    (∀ P, ∃ (Ω : Type) (_ : Fintype Ω) (_ : Nonempty Ω) (out : Ω → α), I.AtCoins P out ∧
      (p.comap out).Enforces (Interaction.coins Ω fun ω => I.circuit P (out ω))) → p.Enforces I

/-- **A guarantee in a subprotocol's own game is one over the run.** The run is the game `G`, its circuit in the
set `S` the game fixes (`Interaction.Plays`). `good` is what the game's own guarantee is sound for, of a prover and
an outcome: few incorrect proof blocks, a cost of at least the certificate. Where against every prover of `K` the
game accepts while `good` fails with probability at most `p`'s error, and where `good` holds the set the game fixes
is within `p`'s at every output, `p` enforces its set in the run. -/
def Played : Prop :=
  ∀ {α β : Type} {Adv : Type w} {C : Type u} (I : Interaction.{u, v} α C) (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (good : Adv → β → Prop) (p : Narrowing α C),
    I.Plays G strat K accept S p.verdict →
    (∀ A ∈ K, Game.prob (fun o => accept A o ∧ ¬ good A o) G (strat A) ≤ p.error) →
    (∀ A o a, good A o → S A o ⊆ p.enforced a) → p.Enforces I

/-- **The security argument**, the protocol's soundness: `M ∈ H ∧ M ∈ p.enforced → M ∉ B`, over a run. Where the
subprotocol `p` enforces its set and, at every output, no circuit in `H` that is in the set is in `B`, the verifier
accepts while the program's circuit is in `H` and in `B` with probability at most `p`'s error, for every program.
`H` is the feasible circuits and `B a` the prohibited ones, which a count read off the output `a` may fix. -/
def Argument : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Narrowing α C) (H : Set C) (B : α → Set C),
    p.Enforces I → (∀ a, ∀ M ∈ p.enforced a, M ∈ H → M ∉ B a) →
    ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ H → I.circuit P a ∉ B a) p.error

end Guarantees

end Verity
