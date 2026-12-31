module

public import constructions.FlockTyped.Conversation
public import Proofs.Constructions.FlockTyped.SoundBounds
public import Proofs.Constructions.FlockTyped.Network

/-! Transport Flock's extraction guarantee from a conversation to a fixed
endpoint. Only the sessions in the verifier's experiment need replay. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common

variable {E Digest : Type} [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E]
  [DecidableEq Digest] (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E)
  (packing : Packing E) (ω : Nat → E) (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (saltBits : Nat) (low : E → Nat)

/-- The same extractor and the same four error terms apply to endpoints
that reproduce the replies on every supported session. This applies to
any verdict on the parsed transcript, including a stronger byte check. -/
theorem Network.sessionKnowledgeSound {P W : Type}
    (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
    {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (commit : Commitment Blind width)
    (constraints : DecidedStatement D commit → Constraints) (s : DecidedStatement D commit)
    (points : List (LinkPoints E (constraints s))) (coins : List (RepetitionCoins E (constraints s))) (reruns : Nat)
    (strategy : P → Strategy) (play : P → Run (E := E) (Digest := Digest) (constraints s))
    (replay : ∀ p, ∀ c ∈ sessions points coins,
      response coin numberBits digest digestBits D commit constraints s (strategy p) c = play p c)
    (relation : Unit → W → Prop) (accepts : Unit → RunTranscript (E := E) (Digest := Digest) (constraints s) → Prop) :
    let respond := response coin numberBits digest digestBits D commit constraints s
    let within := withinBound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (fun w k c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (k - 1))) points coins reruns
    KnowledgeSound relation id (fun σ c _ => (c,respond σ c)) accepts UsesSeed (fun σ => within (respond σ)) →
    KnowledgeSound relation id (fun p c _ => (c,play p c)) accepts UsesSeed (fun p => within (play p)) :=
  knowledgeSoundOn (response coin numberBits digest digestBits D commit constraints s) strategy play
    (· ∈ sessions points coins)
    (fun seed => ∀ c ∈ seed, c ∈ sessions points coins) replay relation accepts UsesSeed _
    (withinBound_onSupport lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (fun w k c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (k - 1))) points coins reruns)
    (fun _ h => h.onSupport _)

end Constructions.FlockTyped
