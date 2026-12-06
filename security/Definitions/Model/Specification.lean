module

public import Definitions.Model.Argument

/-!
# Protocol specifications and subprotocols (trusted)

A subprotocol (`ProtocolCompiler`) is a compiler of protocols: the rounds it adds (`Specification`), what its
outputs must be for the verifier to accept, an enforced set and an error. The protocol is the subprotocols its
public parameters enable, applied in order to the protocol with no rounds (`ProtocolCompiler.Stack`).

Round `i` of a specification, at public parameters `pp`, the transcript `x` of the protocol beneath and the
prover's auxiliary input `w`:

1. the prover samples `ρ_i` from `ΩP_i` and sends `m_i = P_i(pp, x, w, r_1, …, r_(i-1), ρ_1, …, ρ_i)`;
2. the verifier receives it and outputs `o_i = V_i(pp, x, m_1, r_1, …, m_(i-1), r_(i-1), m_i)`;
3. the verifier samples `r_i` from `ΩV_i` and sends it.

The verifier writes a timestamp when it receives a message and when it sends a random string. A round's `deadline`
and `sentAt` read the public parameters and the verifier's earlier timestamps, and no content. The tick at which
a message reaches the verifier is given with the message, so soundness is over every timing of the prover's
messages.

A guarantee in a subprotocol's own game reaches a run that runs the game (`Game.Extends`, `Guarantees.Specified`)
with one step that is not the game's: where the transcript is good, the actual computation is in the set. A
subprotocol whose own guarantee reads the prover reaches a run by its tie (`Interaction.Plays`).
-/

@[expose] public section

namespace Verity

open scoped ENNReal

universe u v

/-- **A round of the messages**: the prover's message and the round's random string. -/
structure Entry (Msg ΩV : Type) where
  message : Msg
  random : ΩV

/-- **A protocol specification**: the rounds left to run, at public parameters `PP`, transcripts `X` of the
protocol beneath and auxiliary inputs `W`. `A` is what the prover's functions have read before them, its randomness
and the random strings of the rounds so far, and `B` the messages so far. A specification from its first round has
`A = B = PUnit`. -/
inductive Specification (PP X W : Type) : Type → Type → Type 1
  /-- no round is left -/
  | done {A B : Type} : Specification PP X W A B
  /-- a round, with the kinds `Msg` of its message and `Out` of its output, and then the rounds after it. `P`
  reads the transcript beneath, the auxiliary input, the rounds before and the round's randomness. `V` reads the
  transcript beneath, the messages before the round and the round's message. `deadline` reads the verifier's
  timestamps before the round, in order, and `sentAt` those and the round's `received_at`. -/
  | round {A B : Type} (ΩP ΩV Msg Out : Type) [Fintype ΩP] [Nonempty ΩP] [Fintype ΩV] [Nonempty ΩV]
      (P : PP → X → W → A → ΩP → Msg) (V : PP → X → B → Msg → Out)
      (deadline : PP → List ℕ → Option ℕ) (sentAt : PP → List ℕ → ℕ)
      (rest : Specification PP X W (A × ΩP × ΩV) (B × Entry Msg ΩV)) : Specification PP X W A B

namespace Specification

variable {PP X W : Type}

/-- **The verifier writes a timestamp** after its timestamps `ts`: the tick `τ`, or its last timestamp where
that is later. Its clock never goes back. -/
def stamp (ts : List ℕ) (τ : ℕ) : List ℕ := ts ++ [max τ (ts.getLastD 0)]

/-- **The messages**, `(m_1, r_1, …, m_n, r_n)` after the messages so far. -/
def Messages : {A B : Type} → Specification PP X W A B → Type
  | _, B, .done => B
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ rest => rest.Messages

/-- **The transcripts**: the messages, and the verifier's timestamps in order,
`(received_at_1, sent_at_1, …, received_at_n, sent_at_n)`. -/
def Transcript {A B : Type} (S : Specification PP X W A B) : Type := S.Messages × List ℕ

/-- **The outputs**, `(o_1, …, o_n)`. -/
def Outputs : {A B : Type} → Specification PP X W A B → Type
  | _, _, .done => PUnit
  | _, _, @round _ _ _ _ _ _ _ _ Out _ _ _ _ _ _ _ _ rest => Out × rest.Outputs

/-- **The prover's randomness**, `(ρ_1, …, ρ_n)`. -/
def Randomness : {A B : Type} → Specification PP X W A B → Type
  | _, _, .done => PUnit
  | _, _, @round _ _ _ _ _ ΩP _ _ _ _ _ _ _ _ _ _ _ rest => ΩP × rest.Randomness

/-- The messages before the specification's rounds, of the messages after them. -/
def before : {A B : Type} → (S : Specification PP X W A B) → S.Messages → B
  | _, _, .done, t => t
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ rest, t => (rest.before t).1

/-- **The verifier's side** at the public parameters `pp`, after the messages `b` and the verifier's timestamps
`ts`: in each round it takes a message, with the tick at which the message reaches it, and writes the message's
`received_at`; it samples the round's random string and writes its `sent_at`, the tick the round's `sentAt` gives.
It ends with the transcript, and reads no transcript beneath. -/
def game : {A B : Type} → (S : Specification PP X W A B) → PP → B → List ℕ → Game S.Transcript
  | _, _, .done, _, b, ts => .ret (b, ts)
  | _, _, @round _ _ _ _ _ _ ΩV Msg _ _ _ _ _ _ _ _ sentAt rest, pp, b, ts =>
    .send (Msg × ℕ) fun m => .coin ΩV fun r =>
      rest.game pp (b, ⟨m.1, r⟩) (stamp (stamp ts m.2) (sentAt pp (stamp ts m.2)))

/-- **The verifier's outputs** at the public parameters `pp`, the transcript beneath `x` and the messages `t`:
`o_i = V_i(pp, x, m_1, r_1, …, m_(i-1), r_(i-1), m_i)`. -/
def outputs : {A B : Type} → (S : Specification PP X W A B) → PP → X → S.Messages → S.Outputs
  | _, _, .done, _, _, _ => PUnit.unit
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ _ V _ _ rest, pp, x, t =>
    (V pp x (rest.before t).1 (rest.before t).2.message, rest.outputs pp x t)

/-- **The transcript is on time**: after the verifier's timestamps `ts`, each round left has its `received_at`
and its `sent_at` among the timestamps left, and its `received_at` is no later than its deadline. -/
def onTime : {A B : Type} → Specification PP X W A B → PP → List ℕ → List ℕ → Prop
  | _, _, .done, _, _, _ => True
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ deadline _ rest, pp, ts, a :: s :: left =>
    (∀ d ∈ deadline pp ts, a ≤ d) ∧ rest.onTime pp (ts ++ [a, s]) left
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _ _, _, _, _ => False

/-- **The honest prover**, at the transcript beneath `x`, its auxiliary input `w` and its randomness `ρ`, where its
messages reach the verifier at the ticks `reached`: in each round it sends
`m_i = P_i(pp, x, w, r_1, …, r_(i-1), ρ_1, …, ρ_i)`. -/
def honest : {A B : Type} → (S : Specification PP X W A B) → (pp : PP) → X → W → (ℕ → ℕ) → A →
    S.Randomness → (b : B) → (ts : List ℕ) → (S.game pp b ts).Strategy
  | _, _, .done, _, _, _, _, _, _, _, _ => PUnit.unit
  | _, _, @round _ _ _ _ _ _ _ _ _ _ _ _ _ P _ _ sentAt rest, pp, x, w, reached, a, ρ, b, ts =>
    ⟨(P pp x w a ρ.1, reached 0), fun r =>
      rest.honest pp x w (fun i => reached (i + 1)) (a, ρ.1, r) ρ.2 (b, ⟨P pp x w a ρ.1, r⟩)
        (stamp (stamp ts (reached 0)) (sentAt pp (stamp ts (reached 0))))⟩

end Specification

/-- **The game `q` runs the game `p`**, at an input fixed before `p`'s first random string. `own b` is `p`'s
transcript in `q`'s transcript `b`, and `input b` the input. Whatever a prover brings about in `own b` at
`input b` while it plays `q`, with probability more than `δ`, a prover that plays `p` alone brings about at some
input. -/
def Game.Extends {α β X : Type} (q : Game β) (p : Game α) (input : β → X) (own : β → α) : Prop :=
  ∀ (Ev : X → α → Prop) (δ : ℝ≥0∞), (∀ x, Game.value (Ev x) p ≤ δ) →
    Game.value (fun b => Ev (input b) (own b)) q ≤ δ

/-- **A subprotocol**: the rounds it adds to a protocol whose transcripts are `X`, at public parameters `PP` and
auxiliary inputs `W`, with its enforced set and its error, about computations `C`. -/
structure ProtocolCompiler (PP X W : Type) (C : Type u) where
  /-- the rounds it adds -/
  spec : Specification PP X W PUnit PUnit
  /-- every bit its outputs hold is 1 -/
  accepts : spec.Outputs → Prop
  /-- its enforced set `𝓔` at the public parameters, the transcript beneath and its own -/
  enforced : PP → X → spec.Transcript → Set C
  /-- its soundness error `δ` -/
  error : PP → ℝ≥0∞

namespace ProtocolCompiler

variable {PP X W : Type} {C : Type u}

/-- **The verifier's side of the rounds it adds**, from the first. -/
abbrev game (K : ProtocolCompiler PP X W C) (pp : PP) : Game K.spec.Transcript := K.spec.game pp PUnit.unit []

/-- **The subprotocol accepts its transcript** `t` at the transcript beneath `x`: its outputs accept and it is
on time. -/
def accepted (K : ProtocolCompiler PP X W C) (pp : PP) (x : X) (t : K.spec.Transcript) : Prop :=
  K.accepts (K.spec.outputs pp x t.1) ∧ K.spec.onTime pp [] t.2

/-- **The subprotocol applied to a protocol**: the game `g` of the protocol beneath, then the subprotocol's
rounds. Its transcript is the one beneath and the subprotocol's own. -/
def after (K : ProtocolCompiler PP X W C) (pp : PP) (g : Game X) : Game (X × K.spec.Transcript) :=
  g.bind fun x => (K.game pp).map fun t => (x, t)

/-- **The subprotocol in a run**, as soundness reads it, where the run's transcript `a` holds the transcript
beneath `(view a).1` and the subprotocol's own `(view a).2`. -/
def layer (K : ProtocolCompiler PP X W C) (pp : PP) {α : Type} (view : α → X × K.spec.Transcript) : Layer α C :=
  ⟨fun a => K.accepted pp (view a).1 (view a).2, fun a => K.enforced pp (view a).1 (view a).2, K.error pp⟩

end ProtocolCompiler

/-- **Subprotocols applied in order** to the protocol with no rounds, which accepts every transcript and enforces
nothing. `T` is the transcripts of the result. Public parameters that enable different subprotocols give different
values of it. -/
inductive ProtocolCompiler.Stack (PP W : Type) (C : Type u) : Type → Type (max 1 u)
  /-- the protocol with no rounds -/
  | none : ProtocolCompiler.Stack PP W C PUnit
  /-- the subprotocol `K` applied to the protocol `beneath` -/
  | apply {T : Type} (beneath : ProtocolCompiler.Stack PP W C T) (K : ProtocolCompiler PP T W C) :
      ProtocolCompiler.Stack PP W C (T × K.spec.Transcript)

namespace ProtocolCompiler.Stack

variable {PP W : Type} {C : Type u}

/-- **The honest parties' side** of the protocol. -/
def game : {T : Type} → ProtocolCompiler.Stack PP W C T → PP → Game T
  | _, .none, _ => .ret PUnit.unit
  | _, .apply S K, pp => K.after pp (S.game pp)

/-- **Its subprotocols**, in order, as soundness reads them. -/
def layers : {T : Type} → ProtocolCompiler.Stack PP W C T → PP → List (Layer T C)
  | _, .none, _ => []
  | _, .apply S K, pp => (S.layers pp).map (Layer.comap Prod.fst) ++ [K.layer pp id]

/-- **Each subprotocol is sound in its own game and tied to the machines**, in a run `I` whose transcript `a`
holds the protocol's `view a`: each subprotocol `K` has a `good` of the transcript beneath and its own that `K`'s
game is sound for at `K`'s error, and that puts the actual computation in `K`'s set. -/
def Tied : {T : Type} → ProtocolCompiler.Stack PP W C T → PP → {α : Type} → Interaction.{u, v} α C → (α → T) →
    Prop
  | _, .none, _, _, _, _ => True
  | _, .apply S K, pp, _, I, view => S.Tied pp I (fun a => (view a).1) ∧
      ∃ good : _ → K.spec.Transcript → Prop,
        (∀ x, Sound (K.game pp) (K.accepted pp x) (good x) (K.error pp)) ∧
          ∀ P a, good (view a).1 (view a).2 → I.circuit P a ∈ K.enforced pp (view a).1 (view a).2

end ProtocolCompiler.Stack

namespace Guarantees

/-- **A guarantee in a subprotocol's own game is its soundness in a run that runs it** (`Game.Extends`): where
the game is sound for `good`, of the transcript beneath and its own, and a `good` transcript of the run has the
actual computation in the subprotocol's set, the protocol is sound for that set in the run. -/
def Specified : Prop :=
  ∀ {PP X W α : Type} {C : Type u} (K : ProtocolCompiler PP X W C) (pp : PP) (I : Interaction.{u, v} α C)
    (view : α → X × K.spec.Transcript) (good : X → K.spec.Transcript → Prop),
    I.game.Extends (K.game pp) (fun a => (view a).1) (fun a => (view a).2) →
    (∀ x, Sound (K.game pp) (K.accepted pp x) (good x) (K.error pp)) →
    (∀ P a, good (view a).1 (view a).2 → I.circuit P a ∈ K.enforced pp (view a).1 (view a).2) →
    (K.layer pp view).Enforces I

/-- **The protocol is sound for all its subprotocols' sets**, with the errors added, in a run whose game runs the
protocol's and whose transcript `a` holds its transcript `view a`, where each subprotocol is sound in its own game
and tied to the machines (`ProtocolCompiler.Stack.Tied`). -/
def StackSound : Prop :=
  ∀ {PP W T α : Type} {C : Type u} (S : ProtocolCompiler.Stack PP W C T) (pp : PP) (I : Interaction.{u, v} α C)
    (view : α → T),
    I.game.Extends (S.game pp) (fun _ => PUnit.unit) view → S.Tied pp I view →
    (Layer.all ((S.layers pp).map (Layer.comap view))).Enforces I

end Guarantees

end Verity
