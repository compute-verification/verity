module

public import Definitions.Core.Draw

/-!
# The security argument (trusted)

The protocol's objects, as soundness reads them.

Three parties run the protocol at its public parameters `pp`. The prover `P*` is the developer's: everything its
hardware computes, with its auxiliary input. The verifier `V` is the auditor's, away from the datacenter. The
attester `A` is the auditor's devices at the machine's boundary. The verifier and the attester are honest, each with
random strings and a clock of its own.

One run is `t ← ⟨P*, A, V⟩(pp; r)` (`Interaction`). Its game is the honest parties' side: the random strings `r`
they sample, the messages they take, and its output, the transcript `t`: everything the honest parties hold when
the run ends, the messages, the random strings, the timestamps and the attester's records. The transcript is the
run's one outcome. The verifier's outputs, bits and amounts, are functions of it, and the declared circuit `D` is
some of its messages. The game is public coin by its type: a random string is a coin, sent as sampled. A prover
plays the game (`play`), each of its messages a function of the random strings before it; its own randomness and
its auxiliary input are part of the prover, so a probability over a run is over `r` and nothing else. Its hardware
computes the actual computation `M` (`circuit`), which is read off the prover: the transcript does not hold it.

The attester (`Interaction.Attester`) observes the actual computation at the boundary where it sits, and its record
of what it observed is in the transcript. It is honest: its record is what it observed. So the protocol is sound,
with no error, for the computations of which the record is the observation (`Guarantees.Attested`), and a
subprotocol that reads an attester's record takes no premise for it.

A subprotocol adds rounds to the protocol. Soundness reads three things of it (`Layer`): its verdict, that every bit
the verifier outputs in it is 1; its enforced set `𝓔`, a set of computations at each transcript, so an amount in the
transcript may fix it; and its error `δ`. Its prover's functions are read by completeness alone
(`Definitions.Model.Goals`).

The protocol is sound for a layer's set (`Layer.Enforces`) where, for every prover,
`Pr_r[V(t_r) = 1 ∧ M_r ∉ 𝓔(t_r)] ≤ δ`. That is `Verity.Sound`, the tree's one form of soundness, at the run
against each prover (`Interaction.run`), the game with the prover's messages played.

A layer of a stack is sound (`Layer.SoundOver`) where, for every prover, the verifier accepts in it and in the layers
beneath it while `M` is in every set beneath it and outside its own, with probability at most its error. Its
proof may use the transcript and the sets beneath it, and nothing above it. The composition claim
(`Guarantees.Composed`): a stack whose layers are each sound is sound for the intersection of their sets
(`Layer.all`), with the errors added. A layer that is sound alone is sound in every stack. The stack with no layer
accepts every transcript and enforces nothing.

Guarantees are built from guarantees in five more ways, and errors only add:

* behind a verdict (`Layer.behind`, `Guarantees.Stands`): a verdict that is sound for a layer's verdict is sound for
  its set. Compilation is this rule: the auditor reads an outer proof that the inner verifier accepted, or a release
  by the ZK server, in place of the inner verdict.
* on a sample (`Guarantees.Sampled`): a check of the sample's units, of values fixed before the sample, is a
  guarantee about all the units: those that are wrong are a set the sample would have hit.
* at its own coins (`Guarantees.OwnCoins`): a guarantee over one part's coins, at every value of the others', is
  one over all the run's coins, for a prover who sends no message.
* weakened: a stricter verdict, a larger set, a larger error. A check the verifier adds to a layer's verdict is one
  (`Layer.check`): an amount an audit reports, compared with a public threshold.
* as one (`Layer.over`): a finite family of layers, one at each window, is one layer, its verdict and its set all
  of theirs and its error theirs added.

A guarantee is proved one prover at a time (`Guarantees.Fixed`): against a prover the run is its coins alone,
the transcript a function of them (`Interaction.AtCoins`), and a guarantee at those coins for each prover is
one over the run.

A subprotocol's own guarantee is stated in a game of its own, about a prover of that game. It reaches the run
by one premise, the subprotocol's tie (`Interaction.Plays`): the run is that game, and the actual computation
is in a set of computations the game fixes at its prover and outcome. With the tie the game's guarantee is the
layer's soundness (`Guarantees.Played`). The tie is the step from the transcript to the actual computation.

The argument is `Guarantees.Argument`: where the protocol is sound for a set and, at every transcript the verifier
accepts, no feasible computation in it is prohibited, the verifier accepts while the actual computation is feasible
and prohibited with probability at most the error. The feasible set `𝓗` is the hardware's, and it meets the
enforced set in this step alone.

`Guarantees.Secure` is the two together, the one statement, over every value of the public parameters
(`Parameters`). The public parameters fix the subprotocols that are enabled, in order, the feasible computations
and the prohibited ones; the protocol at them is the enabled subprotocols together (`Parameters.protocol`). Where
each is sound on the ones before it (`Layer.SoundIn`) and no feasible computation in all their sets is prohibited
(`Parameters.Excludes`), `Pr_r[V(t_r) = 1 ∧ M_r ∈ 𝓗 ∩ 𝓑(t_r)] ≤ δ_1 + … + δ_n` for every prover
(`Parameters.Secure`). A configuration is a value of the public parameters, and its statement this one at it.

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

/-- **One run of the protocol**, `t ← ⟨P*, A, V⟩(pp; r)`, with transcripts `α` and computations `C`. -/
structure Interaction (α : Type) (C : Type u) where
  /-- the honest parties' side: the random strings they sample, the messages they take and the transcript -/
  game : Game α
  /-- the provers: each is everything the developer runs, with its input -/
  Program : Type v
  /-- the messages a prover sends, each a function of the random strings before it -/
  play : Program → game.Strategy
  /-- the actual computation: what the prover's hardware computes in the run that ends with the transcript `a` -/
  circuit : Program → α → C

namespace Interaction

variable {α : Type} {C : Type u}

/-- **The run against the prover `P`**: the game with `P`'s messages played. -/
def run (I : Interaction.{u, v} α C) (P : I.Program) : Game α := I.game.against (I.play P)

/-- **The run of coins alone**: the prover sends no message, and `world ω` is its computation at the coins
`ω`. One prover, fixed before the coins: a statement at this run quantifies the prover outside it. -/
abbrev coins (Ω : Type) [Fintype Ω] [Nonempty Ω] (world : Ω → C) : Interaction.{u, 0} Ω C :=
  ⟨Game.draw Ω, Unit, fun _ _ => PUnit.unit, fun _ ω => world ω⟩

/-- **The run against `P` is the coins `Ω`**, the transcript at the coins `ω` being `out ω`: every event of the
transcript is as likely over the run as over a uniform `ω`. -/
def AtCoins (I : Interaction.{u, v} α C) (P : I.Program) {Ω : Type} [Fintype Ω] [Nonempty Ω] (out : Ω → α) : Prop :=
  ∀ Ev : α → Prop, Game.value Ev (I.run P) = Game.value (fun ω => Ev (out ω)) (Game.draw Ω)

/-- **The run is a subprotocol's own game, its computation in the set that game fixes** (a tie). `G` is the
subprotocol's game, `strat A` the messages its prover `A` sends, and `K` the provers its guarantee is about. For
every prover `P` the run against it is coins `Ξ` of the other parts and then `G` against a prover `A ξ` of
`K`, the transcript `out ξ o` at the game's outcome `o`. The game accepts (`accept (A ξ) o`) wherever the
verifier's verdict does, and `P`'s computation is in `S (A ξ) o`, the computations the game fixes at that prover
and outcome. -/
def Plays (I : Interaction.{u, v} α C) {β : Type} {Adv : Type*} (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (verdict : α → Prop) : Prop :=
  ∀ P, ∃ (Ξ : Type) (_ : Fintype Ξ) (_ : Nonempty Ξ) (A : Ξ → Adv) (out : Ξ → β → α),
    (∀ Ev, Game.value Ev (I.run P) = Game.avg fun ξ => Game.prob (fun o => Ev (out ξ o)) G (strat (A ξ))) ∧
      ∀ ξ, A ξ ∈ K ∧ ∀ o, (verdict (out ξ o) → accept (A ξ) o) ∧ I.circuit P (out ξ o) ∈ S (A ξ) o

/-- **An attester of the run**: an honest party, the auditor's device at the machine's boundary. Where it sits
fixes what it observes of the actual computation `M`, `observes M`, and `record a` is its record in the transcript
`a`. `honest` is trust in the device and its host (`trusted-device`): against every prover, its record is what it
observed. -/
structure Attester (I : Interaction.{u, v} α C) {R : Type w} (observes : C → R) where
  record : α → R
  honest : ∀ P, Game.value (fun a => observes (I.circuit P a) ≠ record a) (I.run P) = 0

end Interaction

/-- **A layer**, as soundness reads it, on transcripts `α` and about computations `C`: one subprotocol at its
public parameters. -/
structure Layer (α : Type) (C : Type*) where
  /-- its verdict at a transcript: every bit the verifier outputs in it is 1 -/
  verdict : α → Prop
  /-- its enforced set `𝓔` at a transcript -/
  enforced : α → Set C
  /-- its soundness error -/
  error : ℝ≥0∞

namespace Layer

variable {α : Type} {C : Type u}

/-- **The protocol is sound for the layer's set** in the run `I`: for every prover, the verifier accepts
while the prover's computation is outside the set with probability at most the error. -/
abbrev Enforces (p : Layer α C) (I : Interaction.{u, v} α C) : Prop :=
  ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ p.enforced a) p.error

/-- **A stack of layers**: it accepts where each of its layers does, its set is the intersection of theirs, and
its error is theirs added. The empty stack accepts every transcript, and its set is every computation. -/
def all (ps : List (Layer α C)) : Layer α C where
  verdict a := ∀ p ∈ ps, p.verdict a
  enforced a := {M | ∀ p ∈ ps, M ∈ p.enforced a}
  error := (ps.map (·.error)).sum

/-- **The layers of a finite family, as one**: it accepts where each does, its set is the intersection of theirs
and its error is theirs added. A subprotocol run at each window is one. -/
noncomputable def over {ι : Type} [Fintype ι] (p : ι → Layer α C) : Layer α C :=
  ⟨fun a => ∀ k, (p k).verdict a, fun a => {M | ∀ k, M ∈ (p k).enforced a}, ∑ k, (p k).error⟩

/-- **The layer with a check added**: it accepts where `p` does and the check `ok` of the transcript passes. An
amount in the transcript is compared with a public threshold so. -/
def check (p : Layer α C) (ok : α → Prop) : Layer α C :=
  ⟨fun a => p.verdict a ∧ ok a, p.enforced, p.error⟩

/-- **A sound layer**: `p` on the layers `below`, in the run `I`. For every prover, the verifier accepts in
`below` and in `p` while the prover's computation is in every set of `below` and outside `p`'s, with probability at
most `p`'s error. -/
def SoundOver (p : Layer α C) (I : Interaction.{u, v} α C) (below : List (Layer α C)) : Prop :=
  ∀ P, Sound (I.run P) (fun a => (all below).verdict a ∧ p.verdict a)
    (fun a => I.circuit P a ∈ (all below).enforced a → I.circuit P a ∈ p.enforced a) p.error

/-- **A stack of sound layers**, in the run `I`: each layer of `ps` is sound on the ones before it. -/
def SoundIn (ps : List (Layer α C)) (I : Interaction.{u, v} α C) : Prop :=
  ∀ (below : List (Layer α C)) (p : Layer α C) (above : List (Layer α C)),
    ps = below ++ p :: above → p.SoundOver I below

/-- **The layer behind a verdict**: `verdict'` in place of its verdict, the same set, and to its error added
the error `κ` with which `verdict'` is sound for its verdict. -/
def behind (p : Layer α C) (verdict' : α → Prop) (κ : ℝ≥0∞) : Layer α C :=
  ⟨verdict', p.enforced, κ + p.error⟩

/-- **The layer at transcripts `β`** that `f` takes into `α`. -/
def comap {β : Type} (f : β → α) (p : Layer α C) : Layer β C :=
  ⟨fun b => p.verdict (f b), fun b => p.enforced (f b), p.error⟩

/-- **An attester's layer**: the device observes `obs M` of the computation `M`, `record a` is its record in the
transcript `a`, and `verdict` the verifier's check of that record. Its set is the computations of which the record
is the observation. -/
def attester {R : Type*} (verdict : α → Prop) (obs : C → R) (record : α → R) (error : ℝ≥0∞) : Layer α C :=
  ⟨verdict, fun a => {M | obs M = record a}, error⟩

end Layer

/-- **Public parameters** `pp`, as the security argument reads them: the subprotocols they enable, in order, each
at its own parameters; the feasible computations `𝓗`; and the prohibited computations `𝓑`, which a count in the
transcript may fix. A configuration is a value of them. -/
structure Parameters (α : Type) (C : Type*) where
  /-- the subprotocols `pp` enables, in order -/
  enabled : List (Layer α C)
  /-- the feasible computations `𝓗` -/
  feasible : Set C
  /-- the prohibited computations `𝓑` at a transcript -/
  prohibited : α → Set C

namespace Parameters

variable {α : Type} {C : Type u}

/-- **The protocol at `pp`**: every subprotocol `pp` enables. -/
abbrev protocol (pp : Parameters α C) : Layer α C := Layer.all pp.enabled

/-- **No feasible computation in every enabled subprotocol's set is prohibited**, `𝓗 ∩ ⋂ 𝓔_k ∩ 𝓑 = ∅`, at every
transcript the protocol accepts. It is a statement about sets, with no coin or probability in it. -/
def Excludes (pp : Parameters α C) : Prop :=
  ∀ a, pp.protocol.verdict a → ∀ M ∈ pp.protocol.enforced a, M ∈ pp.feasible → M ∉ pp.prohibited a

/-- **What the protocol at `pp` is to enforce**, as one layer: it accepts where every enabled subprotocol does,
its set is the computations that are not both feasible and prohibited, and its error is the subprotocols' added. -/
def security (pp : Parameters α C) : Layer α C :=
  ⟨pp.protocol.verdict, fun a => {M | M ∈ pp.feasible → M ∉ pp.prohibited a}, pp.protocol.error⟩

/-- **The protocol at `pp` is secure** in the run `I`: for every prover,
`Pr_r[V(pp, t_r) = 1 ∧ M_r ∈ 𝓗 ∩ 𝓑(t_r)] ≤ δ_1 + … + δ_n`. -/
abbrev Secure (pp : Parameters α C) (I : Interaction.{u, v} α C) : Prop := pp.security.Enforces I

end Parameters

namespace Guarantees

/-- **The composition claim.** In one run `I`: where each layer of the stack `ps` is sound on the layers
beneath it, the ones before it in `ps` (`Layer.SoundIn`), the protocol is sound for the intersection of their
sets, with the errors added. -/
def Composed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (ps : List (Layer α C)),
    Layer.SoundIn ps I → (Layer.all ps).Enforces I

/-- **A verdict that is sound for a layer's verdict is sound for its set.** Where against every prover the
run is sound for "`p` accepts" under the verdict `verdict'` with error `κ`, and the protocol is sound for
`p`'s set, it is sound for it behind `verdict'`, with the errors added. -/
def Stands : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C) (verdict' : α → Prop) (κ : ℝ≥0∞),
    (∀ P, Sound (I.run P) verdict' p.verdict κ) → p.Enforces I → (p.behind verdict' κ).Enforces I

/-- **A check of a sample is a guarantee about every unit.** The run: the prover commits (`g`, with output
`a`), which fixes the units `bad a` at which the committed values are wrong; the verifier flips the coins of the
design `L`; and the sample's units are checked (`check a ω`, with the verdict `accept a ω`). Where at every
commitment and sample the check is sound for "no unit of the sample is bad" with error `ε`, the run is sound
against every strategy, at every cutoff `δ`, for "the bad units are a set the sample misses with probability more
than `δ`", with error `δ + ε`. -/
def Sampled : Prop :=
  ∀ {α β U : Type} (g : Game α) (L : SamplingDesign U) (check : α → L.Ω → Game β) (accept : α → L.Ω → β → Prop)
    (bad : α → Finset U) (ε : ℝ≥0∞),
    (∀ a ω, Sound (check a ω) (accept a ω) (fun _ => Disjoint (L.draw ω) (bad a)) ε) →
    ∀ δ, Sound (g.bind fun a => .coin L.Ω fun ω => (check a ω).map fun b => (a, ω, b))
      (fun x => accept x.1 x.2.1 x.2.2) (fun x => δ < L.missProb (bad x.1)) (δ + ε)

/-- **A guarantee over a part's own coins is one over all the coins.** The run's coins are a coin `Ω t` for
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

/-- **A guarantee for each prover at its coins is one over the run.** Where for every prover `P` the
run against it is some coins `Ω` with the transcript `out ω` (`Interaction.AtCoins`), and at those
coins the protocol is sound for `p`'s set of `P`'s computation, it is sound for it in the run. -/
def Fixed : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C),
    (∀ P, ∃ (Ω : Type) (_ : Fintype Ω) (_ : Nonempty Ω) (out : Ω → α), I.AtCoins P out ∧
      (p.comap out).Enforces (Interaction.coins Ω fun ω => I.circuit P (out ω))) → p.Enforces I

/-- **A guarantee in a subprotocol's own game is the layer's soundness.** The run is the game `G`, its
computation in the set `S` the game fixes (`Interaction.Plays`). `good` is what the game's own guarantee is sound
for, of a prover and an outcome: few incorrect proof blocks, a cost of at least the certificate. Where against
every prover of `K` the game accepts while `good` fails with probability at most `p`'s error, and where `good`
holds the set the game fixes is within `p`'s at every transcript, the protocol is sound for `p`'s set. -/
def Played : Prop :=
  ∀ {α β : Type} {Adv : Type w} {C : Type u} (I : Interaction.{u, v} α C) (G : Game β) (strat : Adv → G.Strategy)
    (K : Set Adv) (accept : Adv → β → Prop) (S : Adv → β → Set C) (good : Adv → β → Prop) (p : Layer α C),
    I.Plays G strat K accept S p.verdict →
    (∀ A ∈ K, Game.prob (fun o => accept A o ∧ ¬ good A o) G (strat A) ≤ p.error) →
    (∀ A o a, good A o → S A o ⊆ p.enforced a) → p.Enforces I

/-- **An honest attester's record is enforced, with no error.** In a run with the attester `A`, the protocol is
sound for the computations of which `A`'s record is the observation, under any verdict. -/
def Attested : Prop :=
  ∀ {α : Type} {C : Type u} {R : Type w} (I : Interaction.{u, v} α C) {observes : C → R} (A : I.Attester observes)
    (verdict : α → Prop), (Layer.attester verdict observes A.record 0).Enforces I

/-- **The security argument**: `M ∈ H ∧ M ∈ p.enforced → M ∉ B`, over a run. Where the protocol is sound
for `p`'s set and, at every transcript `p` accepts, no computation in `H` that is in the set is in `B`, the
verifier accepts while the prover's computation is in `H` and in `B` with probability at most `p`'s error, for
every prover. `H` is the feasible computations and `B a` the prohibited ones, which a count in the transcript `a`
may fix. -/
def Argument : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (p : Layer α C) (H : Set C) (B : α → Set C),
    p.Enforces I → (∀ a, p.verdict a → ∀ M ∈ p.enforced a, M ∈ H → M ∉ B a) →
    ∀ P, Sound (I.run P) p.verdict (fun a => I.circuit P a ∈ H → I.circuit P a ∉ B a) p.error

/-- **An accepted run is not prohibited**, at every value of the public parameters: `Composed`, then `Argument`.
Where each subprotocol `pp` enables is sound on the ones before it and no feasible computation in all their sets
is prohibited (`Parameters.Excludes`), the protocol at `pp` is secure. A configuration's statement is this at its
value of `pp`. -/
def Secure : Prop :=
  ∀ {α : Type} {C : Type u} (I : Interaction.{u, v} α C) (pp : Parameters α C),
    Layer.SoundIn pp.enabled I → pp.Excludes → pp.Secure I

end Guarantees

end Verity
