import Proofs.Constructions.FlockTyped.SoundSkeleton
import Proofs.Constructions.FlockTyped.ConversationLaw

/-! Flock's knowledge soundness on its conversation, for any prover (`conversation_knowledge_sound`): the composition
`knowledge_sound` at the response any prover sends (`response`), with the words above level 0 functions of the coins
drawn before their level's cap is sent (`coinsBefore`, `closeMove`). Its acceptance is the conversation's verdict on
coins of the schedule's lengths (`run_law`). -/
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : CircuitStatement D commit → Constraints)
  (decode : (s : CircuitStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **Flock's knowledge soundness on its conversation, for any prover**, from the layer below. Hypotheses by kind. Of
    the statement: `decodes`. Of the list decoder: `complete` within `radius`, `few` at most `list` tables. Of the
    extractor's cost: `cheap`. Of the draws: `fit`, the repetitions' opening coins of the
    schedule's lengths; `frontSound` and `openingSound` at the run of every prover σ of the
    conversation, `linkSound`. No order hypothesis: the conversation's order law is what the two leaves rest on. -/
theorem conversation_knowledge_sound (s : CircuitStatement D commit)
    (decodeList : (s : CircuitStatement D commit) → (Nat → List Word) → List (Table (constraints s)))
    (radius list : Nat) (points : List (LinkPoints E (constraints s)))
    (coins : List (RepetitionCoins E (constraints s))) (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (complete : ListComplete packing ω (constraints s) radius (decodeList s))
    (few : ∀ w, (decodeList s w).length ≤ list)
    (cheap : efficient fun _ => extractor lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (decodeList s) (decode s))
    (fit : ∀ rc ∈ coins, rc.opening.Fit (constraints s))
    (frontSound : ∀ σ, FrontSound lagrange skip pinned packing (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ) coins
      (e.zerocheck + e.lincheck + e.ringSwitch))
    (linkSound : LinkSound (constraints s) points e.link)
    (openingSound : ∀ σ, OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) radius coins
      e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip pinned
      packing ω node leaf saltBits low s points coins seeds efficient e list :=
  knowledge_sound lagrange skip pinned packing ω node leaf saltBits low D eval commit constraints decode s
    (response coin numberBits digest digestBits D commit constraints s)
    (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) decodeList radius list
    points coins seeds efficient e decodes complete few cheap fit frontSound linkSound openingSound

end Constructions.FlockTyped
