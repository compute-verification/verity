module

public import Definitions.Core.Draw

/-!
# The security argument (trusted)

The inner protocol's objects, as soundness reads them.

An execution is `(D, t, M) ← ⟨P*, V⟩` (`Interaction`): a prover `P*`, everything the developer runs, against the
verifier `V`, the auditor's side of every subprotocol. Its game is the verifier's side: the challenges it samples,
the messages it takes, each part of the declared circuit `D` among them, and its output, `D` and the transcripts `t`
with every value the verifier outputs, which is all the auditor has when the execution ends. The game is public coin
by its type: a challenge is a coin, sent as sampled. A prover plays the game (`play`), each of its messages a
function of the challenges before it, and its hardware computes the actual computation `M` (`circuit`), which the
output does not hold. An auditor's device is neither party: its record is a message, and that the record is what
the device observed is its layer's soundness (`Layer.attester`).

A layer adds one subprotocol. Soundness reads three things of it (`Layer`): its verdict, that every bit its sessions
output is 1; its set `𝒜` of pairs `(D, M)`, a set of computations at each output; and its error `δ`. A set reads the
output, so an amount the verifier outputs may fix it. A layer's map on workloads and its prover's functions are read
by completeness alone (`Definitions.Model.Goals`).

The protocol is sound for a layer's set (`Layer.Enforces`) where, for every prover,
`Pr[⟨P*, V⟩ = 1 ∧ (D, M) ∉ 𝒜] ≤ δ`. That is `Verity.Sound`, the tree's one form of soundness, at the execution
against each prover (`Interaction.run`), the game with the prover's messages played.

A layer of a stack is sound (`Layer.SoundOver`) where, for every prover, the verifier accepts in it and in the layers
beneath it while `(D, M)` is in every set beneath it and outside its own, with probability at most its error. Its
proof may use the outputs and the sets beneath it, and nothing above it. The composition claim
(`Guarantees.Composed`): a stack whose layers are each sound is sound for the intersection of their sets
(`Layer.all`), with the errors added. A layer that is sound alone is sound in every stack.

Guarantees are built from guarantees in four more ways, and errors only add:

* behind a verdict (`Layer.behind`, `Guarantees.Stands`): a verdict that is sound for a layer's verdict is sound for
  its set. Compilation is this rule: the auditor reads an outer proof that the inner verifier accepted, or a release
  by the ZK server, in place of the inner verdict.
* on a sample (`Guarantees.Sampled`): a check of the sample's units, of values fixed before the sample, is a
  guarantee about all the units: those that are wrong are a set the sample would have hit.
* at its own coins (`Guarantees.OwnCoins`): a guarantee over one part's coins, at every value of the others', is
  one over all the execution's coins, for a prover who sends no message.
* weakened: a stricter verdict, a larger set, a larger error. An amount read off a set is one
  (`Guarantees.Thresholded`).

A guarantee is proved one prover at a time (`Guarantees.Fixed`): against a prover the execution is its coins alone,
the verifier's output a function of them (`Interaction.AtCoins`), and a guarantee at those coins for each prover is
one over the execution.

A subprotocol's own guarantee is stated in a game of its own, about a prover of that game. It reaches the execution
by one premise, the subprotocol's tie (`Interaction.Plays`): the execution is that game, and the actual computation
is in a set of computations the game fixes at its prover and outcome. With the tie the game's guarantee is the
layer's soundness (`Guarantees.Played`). The tie is the step from the declared circuit to the actual computation.

The argument is `Guarantees.Argument`: where the protocol is sound for a set and no feasible computation in it is
prohibited, the verifier accepts while the actual computation is feasible and prohibited with probability at most
the error.

Nothing here names a subprotocol, a hardware or a prohibited computation. `Definitions.Model` gives `H`, `B` and the
sets that exclude `B` on `H`, and `Definitions.System` the layers.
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

/-- **An execution**, `(D, t, M) ← ⟨P*, V⟩`, with the verifier's outputs `α` and computations `C`. -/
structure Interaction (α : Type) (C : Type u) where
  /-- the verifier's side: the challenges it samples, the messages it takes and its output -/
  game : Game α
  /-- the provers: each is everything the developer runs, with its input -/
  Program : Type v
  /-- the messages a prover sends, each a function of the challenges before it -/
  play : Program → game.Strategy
  /-- the actual computation: what the prover's hardware computes in the execution that ends with the output `a` -/
  circuit : Program → α → C

namespace Interaction

variable {α : Type} {C : Type u}

/-- **The execution against the prover `P`**: the game with `P`'s messages played. -/
def run (I : Interaction.{u, v} α C) (P : I.Program) : Game α := I.game.against (I.play P)

/-- **The execution of coins alone**: the prover sends no message, and `world ω` is its computation at the coins
`ω`. One prover, fixed before the coins: a statement at this execution quantifies the prover outside it. -/
abbrev coins (Ω : Type) [Fintype Ω] [Nonempty Ω] (world : Ω → C) : Interaction.{u, 0} Ω C :=
  ⟨Game.draw Ω, Unit, fun _ _ => PUnit.unit, fun _ ω => world ω⟩

/-- **The execution against `P` is the coins `Ω`**, the verifier's output at the coins `ω` being `out ω`: every
event of the output is as likely over the execution as over a uniform `ω`. -/
def AtCoins (I : Interaction.{u, v} α C) (P : I.Program) {Ω : Type} [Fintype Ω] [Nonempty Ω] (out : Ω → α) : Prop :=
  ∀ Ev : α → Prop, Game.value Ev (I.run P) = Game.value (fun ω => Ev (out ω)) (Game.draw Ω)

/-- **The execution is a subprotocol's own game, its computation in the set that game fixes** (a tie). `G` is the
subprotocol's game, `strat A` the messages its prover `A` sends, and `K` the provers its guarantee is about. For
every prover `P` the execution against it is coins `Ξ` of the other parts and then `G` against a prover `A ξ` of
`K`, the verifier's output `out ξ o` at the game's outcome `o`. The game accepts (`accept (A ξ) o`) wherever the
verifier's verdict does, and `P`'s computation is in `S (A ξ) o`, the computations the game fixes at that prover
and outcome. -/
def Plays (I : Interaction.{u, v} α C) {β : Type} {Adv : Type*} (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (verdict : α → Prop) : Prop :=
  ∀ P, ∃ (Ξ : Type) (_ : Fintype Ξ) (_ : Nonempty Ξ) (A : Ξ → Adv) (out : Ξ → β → α),
    (∀ Ev, Game.value Ev (I.run P) = Game.avg fun ξ => Game.prob (fun o => Ev (out ξ o)) G (strat (A ξ))) ∧
      ∀ ξ, A ξ ∈ K ∧ ∀ o, (verdict (out ξ o) → accept (A ξ) o) ∧ I.circuit P (out ξ o) ∈ S (A ξ) o

end Interaction

/-- **A layer**, as soundness reads it, on the verifier's outputs `α` and about computations `C`: one subprotocol
at its public parameters. -/
structure Layer (α : Type) (C : Type*) where
  /-- its verdict at an output: every bit its sessions output is 1 -/
  verdict : α → Prop
  /-- its set at an output -/
  enforced : α → Set C
  /-- its soundness error -/
  error : ℝ≥0∞

namespace Layer

variable {α : Type} {C : Type u}

/-- **The protocol is sound for the layer's set** in the execution `I`: for every prover, the verifier accepts
while the prover's computation is outside the set with probability at most the error. -/
abbrev Enforces (p : Layer α C) (I : Interaction.{u, v} α C) : Prop :=
  ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ p.enforced a) p.error

/-- **A stack of layers**: it accepts where each of its layers does, its set is the intersection of theirs, and
its error is theirs added. The empty stack accepts every output, and its set is every computation. -/
def all (ps : List (Layer α C)) : Layer α C where
  verdict a := ∀ p ∈ ps, p.verdict a
  enforced a := {M | ∀ p ∈ ps, M ∈ p.enforced a}
  error := (ps.map (·.error)).sum

/-- **A sound layer**: `p` on the layers `below`, in the execution `I`. For every prover, the verifier accepts in
`below` and in `p` while the prover's computation is in every set of `below` and outside `p`'s, with probability at
most `p`'s error. -/
def SoundOver (p : Layer α C) (I : Interaction.{u, v} α C) (below : List (Layer α C)) : Prop :=
  ∀ P, Sound (I.run P) (fun a => (all below).verdict a ∧ p.verdict a)
    (fun a => I.circuit P a ∈ (all below).enforced a → I.circuit P a ∈ p.enforced a) p.error

/-- **The layer behind a verdict**: `verdict'` in place of its verdict, the same set, and to its error added
the error `κ` with which `verdict'` is sound for its verdict. -/
def behind (p : Layer α C) (verdict' : α → Prop) (κ : ℝ≥0∞) : Layer α C :=
  ⟨verdict', p.enforced, κ + p.error⟩

/-- **The layer at a threshold**: it accepts where `p` does and the check `ok` of the output passes, and its set
is the one set `D`, a public parameter, at every output. -/
def threshold (p : Layer α C) (ok : α → Prop) (D : Set C) : Layer α C :=
  ⟨fun a => p.verdict a ∧ ok a, fun _ => D, p.error⟩

/-- **The layer at outputs `β`** that `f` takes into `α`. -/
def comap {β : Type} (f : β → α) (p : Layer α C) : Layer β C :=
  ⟨fun b => p.verdict (f b), fun b => p.enforced (f b), p.error⟩

/-- **An attester**: an auditor's device that observes `obs M` of the computation `M`. `record a` is its record in
the output `a`, and `verdict` the verifier's check of that record. Its set is the computations of which the record
is the observation. -/
def attester {R : Type*} (verdict : α → Prop) (obs : C → R) (record : α → R) (error : ℝ≥0∞) : Layer α C :=
  ⟨verdict, fun a => {M | obs M = record a}, error⟩

end Layer

namespace Guarantees

/-- **The composition claim.** In one execution `I`: where each layer of the stack `ps` is sound on the layers
beneath it, the ones before it in `ps`, the protocol is sound for the intersection of their sets, with the errors
added. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (ps : List (Layer α C)),
    (∀ (below : List (Layer α C)) (p : Layer α C) (above : List (Layer α C)),
      ps = below ++ p :: above → p.SoundOver I below) → (Layer.all ps).Enforces I

/-- **A verdict that is sound for a layer's verdict is sound for its set.** Where against every prover the
execution is sound for "`p` accepts" under the verdict `verdict'` with error `κ`, and the protocol is sound for
`p`'s set, it is sound for it behind `verdict'`, with the errors added. -/
def Stands : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C) (verdict' : α → Prop) (κ : ℝ≥0∞),
    (∀ P, Sound (I.run P) verdict' p.verdict κ) → p.Enforces I → (p.behind verdict' κ).Enforces I

/-- **A layer whose set is read off the output gives a public one.** Where the protocol is sound for `p`'s set
and, at every output that passes the check `ok`, the set is within `D`, it is sound for `D` at the threshold, with
the same error. An amount an audit reports becomes a threshold the verifier compares it with. -/
def Thresholded : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C) (ok : α → Prop) (D : Set C),
    p.Enforces I → (∀ a, ok a → p.enforced a ⊆ D) → (p.threshold ok D).Enforces I

/-- **A check of a sample is a guarantee about every unit.** The execution: the prover commits (`g`, with output
`a`), which fixes the units `bad a` at which the committed values are wrong; the verifier flips the coins of the
design `L`; and the sample's units are checked (`check a ω`, with the verdict `accept a ω`). Where at every
commitment and sample the check is sound for "no unit of the sample is bad" with error `ε`, the execution is sound
against every strategy, at every cutoff `δ`, for "the bad units are a set the sample misses with probability more
than `δ`", with error `δ + ε`. -/
def Sampled : Prop :=
  ∀ {α β U : Type} (g : Game α) (L : SamplingDesign U) (check : α → L.Ω → Game β) (accept : α → L.Ω → β → Prop)
    (bad : α → Finset U) (ε : ℝ≥0∞),
    (∀ a ω, Sound (check a ω) (accept a ω) (fun _ => Disjoint (L.draw ω) (bad a)) ε) →
    ∀ δ, Sound (g.bind fun a => .coin L.Ω fun ω => (check a ω).map fun b => (a, ω, b))
      (fun x => accept x.1 x.2.1 x.2.2) (fun x => δ < L.missProb (bad x.1)) (δ + ε)

/-- **A guarantee over a part's own coins is one over all the coins.** The execution's coins are a coin `Ω t` for
each of its `T` parts, uniform and independent, the prover sends no message, and `world ξ` is its computation at
the coins `ξ`. Where at every value `ξ` of the coins the protocol is sound for `p`'s set over part `t`'s coin, the
others' as in `ξ`, it is sound for it over all the coins, with the same error. The other parts' coins are advice
the guarantee holds against. -/
def OwnCoins : Prop :=
  ∀ {T : ℕ} {Ω : Fin T → Type} [∀ t, Fintype (Ω t)] [∀ t, Nonempty (Ω t)] {C : Type*} (world : (∀ t, Ω t) → C)
    (p : Layer (∀ t, Ω t) C) (t : Fin T),
    (∀ ξ, (p.comap (Function.update ξ t)).Enforces
      (Interaction.coins (Ω t) fun a => world (Function.update ξ t a))) →
    p.Enforces (Interaction.coins (∀ t, Ω t) world)

/-- **A guarantee for each prover at its coins is one over the execution.** Where for every prover `P` the
execution against it is some coins `Ω` with the verifier's output `out ω` (`Interaction.AtCoins`), and at those
coins the protocol is sound for `p`'s set of `P`'s computation, it is sound for it in the execution. -/
def Fixed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C),
    (∀ P, ∃ (Ω : Type) (_ : Fintype Ω) (_ : Nonempty Ω) (out : Ω → α), I.AtCoins P out ∧
      (p.comap out).Enforces (Interaction.coins Ω fun ω => I.circuit P (out ω))) → p.Enforces I

/-- **A guarantee in a subprotocol's own game is the layer's soundness.** The execution is the game `G`, its
computation in the set `S` the game fixes (`Interaction.Plays`). `good` is what the game's own guarantee is sound
for, of a prover and an outcome: few incorrect proof blocks, a cost of at least the certificate. Where against
every prover of `K` the game accepts while `good` fails with probability at most `p`'s error, and where `good`
holds the set the game fixes is within `p`'s at every output, the protocol is sound for `p`'s set. -/
def Played : Prop :=
  ∀ {α β : Type} {Adv : Type w} {C : Type u} (I : Interaction.{u, v} α C) (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (good : Adv → β → Prop) (p : Layer α C),
    I.Plays G strat K accept S p.verdict →
    (∀ A ∈ K, Game.prob (fun o => accept A o ∧ ¬ good A o) G (strat A) ≤ p.error) →
    (∀ A o a, good A o → S A o ⊆ p.enforced a) → p.Enforces I

/-- **The security argument**: `M ∈ H ∧ M ∈ p.enforced → M ∉ B`, over an execution. Where the protocol is sound
for `p`'s set and, at every output, no computation in `H` that is in the set is in `B`, the verifier accepts while
the prover's computation is in `H` and in `B` with probability at most `p`'s error, for every prover. `H` is the
feasible computations and `B a` the prohibited ones, which a count read off the output `a` may fix. -/
def Argument : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C) (H : Set C) (B : α → Set C),
    p.Enforces I → (∀ a, ∀ M ∈ p.enforced a, M ∈ H → M ∉ B a) →
    ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ H → I.circuit P a ∉ B a) p.error

end Guarantees

end Verity
