module

public import Proofs.Constructions.FlockTyped.SoundSkeleton
public import Proofs.Constructions.FlockTyped.ConversationLaw
public import Proofs.Constructions.FlockTyped.FrontSound
public import Proofs.Constructions.FlockTyped.LinkSound

/-! Flock's knowledge soundness on its conversation, for any prover (`conversation_knowledge_sound`): the composition
`knowledge_sound` at the response any prover sends (`response`), with the words above level 0 functions of the coins
drawn before their level's cap is sent (`coinsBefore`, `closeMove`). Its acceptance is the conversation's verdict on
coins of the schedule's lengths (`run_law`). At the front's draws paired with opening coins, its front count is
`front_sound`'s (`conversation_knowledge_sound_front`); at the decoder that searches every table, with the link's
count `link_sound`'s, it is soundness with an extractor whose running time is not bounded
(`conversation_sound_exhaustive`). -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Rounds Rounds.Execution Common

variable {E Digest : Type} (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
  [Add E] [Mul E] [OfNat E 0] [OfNat E 1] [Inv E] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **Flock's knowledge soundness on its conversation, for any prover**, from the layer below. Hypotheses by kind. Of
    the statement: `decodes`. Of the list decoder: `complete` within `radius`, `few` at most `list` tables. Of the
    extractor's cost: `cheap`. Of the draws: `fit`, the repetitions' opening coins of the
    schedule's lengths; `frontSound` and `openingSound` at the run of every prover σ of the
    conversation, `linkSound`. No order hypothesis: the conversation's order law is what the two leaves rest on. -/
theorem conversation_knowledge_sound (s : DecidedStatement D commit)
    (decodeList : (s : DecidedStatement D commit) → (Nat → List Word) → List (Table (constraints s)))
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

section front
variable {E Digest : Type} [Field E] [CharP E 2] [Extension E] [DecidableEq E] [DecidableEq Digest]
  (coin : Codec E) (numberBits : Nat) (digest : Codec Digest) (digestBits : Nat)
  {Op : Nat → Type} {Blind : Type} {width : Nat} (D : CircuitDescription Op) (eval : ∀ {n}, Op n → Bits n → Bool)
  (commit : Commitment Blind width) (constraints : DecidedStatement D commit → Constraints)
  (decode : (s : DecidedStatement D commit) → Table (constraints s) → Opening D (Blind := Blind))
  (lagrange : E → Fin 64 → E) (skip : SkipDomain E) (pinned : Fin 7 → E) (packing : Packing E)
  (ω : Nat → E) (node : Digest → Digest → Digest) (leaf : List Word → List Bool → Digest) (saltBits : Nat)
  (low : E → Nat)

/-- **Flock's knowledge soundness on its conversation, for any prover, its front counted**: `conversation_knowledge_sound`
    at the front's draws from `elements` paired with `openings`, its front count `front_sound`'s. Hypotheses by kind. Of
    the statement: `decodes`. Of the parameters: `hm`, `none`, `indep`, `P`, `facts`. Of the list decoder: `complete`
    within `radius`, `few` at most `list` tables. Of the extractor's cost: `cheap`. Of the draws: `nodup`, `fit` (the
    opening coins of the schedule's lengths), `front` (the front's part of the error at least
    `frontBound · |openings|`), `linkSound`. A `Prop` still to be proved: `openingSound` at the run of every prover σ. -/
theorem conversation_knowledge_sound_front (s : DecidedStatement D commit)
    (decodeList : (s : DecidedStatement D commit) → (Nat → List Word) → List (Table (constraints s)))
    (radius list : Nat) (points : List (LinkPoints E (constraints s))) (elements : List E)
    (openings : List (OpeningCoins E)) (seeds : List (List (SessionCoins E (constraints s))))
    (efficient : (Unit → List (SessionCoins E (constraints s)) → Extractor (SessionCoins E (constraints s))
      (RunTranscript (E := E) (Digest := Digest) (constraints s)) (Opening D (Blind := Blind))) → Prop)
    (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (hm : 13 ≤ (constraints s).m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → E) (W O V : Fin 64 → Polynomial E) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing)
    (complete : ListComplete packing ω (constraints s) radius (decodeList s))
    (few : ∀ w, (decodeList s w).length ≤ list)
    (cheap : efficient fun _ => extractor lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (decodeList s) (decode s))
    (nodup : elements.Nodup) (fit : ∀ oc ∈ openings, oc.Fit (constraints s))
    (front : frontBound (constraints s) elements.length * openings.length ≤ e.zerocheck + e.lincheck + e.ringSwitch)
    (linkSound : LinkSound (constraints s) points e.link)
    (openingSound : ∀ σ, OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) radius
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t)
      e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip pinned
      packing ω node leaf saltBits low s points
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t) seeds
      efficient e list :=
  conversation_knowledge_sound coin numberBits digest digestBits D eval commit constraints decode lagrange skip pinned
    packing ω node leaf saltBits low s decodeList radius list points _ seeds efficient e decodes complete few cheap
    (fun rc h => by
      simp only [Transfer.pairs, List.mem_map, List.mem_flatMap] at h
      obtain ⟨_, ⟨t, -, oc, mem, rfl⟩, rfl⟩ := h
      exact fit oc mem)
    (fun σ w c₀ z fw fz => (front_sound coin numberBits digest digestBits D commit constraints s σ lagrange skip
      pinned packing elements nodup openings hm none indep d W O V P facts w c₀ z fw fz).trans front)
    linkSound openingSound

/-! ## Soundness with the decoder that searches every table -/

open Classical in
/-- **The decoder that searches every table**: the tables whose level-0 codeword differs from the word at no more than
    `radius` of level 0's positions. It enumerates every table, so its running time is not bounded. -/
noncomputable def searchDecoder (S : Constraints) (radius : Nat) (w : Nat → List Word) : List (Table S) :=
  (Finset.univ : Finset (Table S)).toList.filter fun z =>
    decide (hits (List.range (2 ^ ((schedule S.m).getD 0 noLevel).d)) (fun q => w q ≠ codeword packing ω S z q) ≤
      radius)

omit [CharP E 2] [Extension E] [DecidableEq E] in
/-- **The search lists every table within the radius**: `ListComplete` outright. -/
theorem searchDecoder_complete (S : Constraints) (radius : Nat) :
    ListComplete packing ω S radius (searchDecoder packing ω S radius) := fun w z near => by
  unfold searchDecoder
  exact List.mem_filter.mpr ⟨Finset.mem_toList.mpr (Finset.mem_univ z), decide_eq_true near⟩

omit [CharP E 2] [Extension E] [DecidableEq E] in
/-- **The search's lists are as long as the tables near a word**: at most `list` where any distinct tables within the
    radius of a word number at most `list`. -/
theorem searchDecoder_few (S : Constraints) (radius list : Nat)
    (size : ∀ (w : Nat → List Word) (zs : List (Table S)), zs.Nodup →
      (∀ z ∈ zs, hits (List.range (2 ^ ((schedule S.m).getD 0 noLevel).d))
        (fun q => w q ≠ codeword packing ω S z q) ≤ radius) → zs.length ≤ list)
    (w : Nat → List Word) : (searchDecoder packing ω S radius w).length ≤ list := by
  refine size w _ ((Finset.nodup_toList _).filter _) fun z mem => ?_
  unfold searchDecoder at mem
  exact of_decide_eq_true (List.mem_filter.mp mem).2

/-- **Flock's soundness on its conversation, for any prover, with an extractor whose running time is not bounded**:
    `conversation_knowledge_sound_front` at the decoder that searches every table (`searchDecoder`), the extractor's
    output determined by the replies on its seed and the link points drawn from
    `elements`. It is NOT knowledge soundness with an efficient extractor: the witness is extracted by a search over
    every table. That needs an efficient list decoder for the code within the radius, which stays the hypothesis `cheap`
    of `conversation_knowledge_sound`. Hypotheses by kind. Of the statement: `decodes`. Of the parameters: `hm`, `none`,
    `indep`, `P`, `facts`. Of the draws: `nodup`, `fit` (the opening coins of the schedule's lengths), `front` and
    `link` (the error's parts at least the front's and the link's counts). `Prop`s still to be proved: `size`, the
    tables within the radius of a word, distinct, number at most `list` (to become `ListSize` at level 0, beside `Near`
    in `OpeningSound.lean`, through the packing of a table into its level-0 word); and `openingSound` at the run of
    every prover σ. -/
theorem conversation_sound_exhaustive (s : DecidedStatement D commit) (radius list : Nat) (elements : List E)
    (openings : List (OpeningCoins E)) (seeds : List (List (SessionCoins E (constraints s)))) (e : Errors)
    (decodes : DecodeCorrect D eval commit constraints decode)
    (hm : 13 ≤ (constraints s).m) (none : ∀ i, pinned i ≠ 1) (indep : PinnedIndependent pinned)
    (d : Fin 64 → E) (W O V : Fin 64 → Polynomial E) (P : SkipPolynomials lagrange skip d W O V)
    (facts : PackingFacts packing)
    (size : ∀ (w : Nat → List Word) (zs : List (Table (constraints s))), zs.Nodup →
      (∀ z ∈ zs, hits (List.range (2 ^ ((schedule (constraints s).m).getD 0 noLevel).d))
        (fun q => w q ≠ codeword packing ω (constraints s) z q) ≤ radius) → zs.length ≤ list)
    (nodup : elements.Nodup) (fit : ∀ oc ∈ openings, oc.Fit (constraints s))
    (front : frontBound (constraints s) elements.length * openings.length ≤ e.zerocheck + e.lincheck + e.ringSwitch)
    (link : ((24 + (constraints s).blocksLog) * elements.length ^ (23 + (constraints s).blocksLog)) ^ 2 ≤ e.link)
    (openingSound : ∀ σ, OpeningSound lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (response coin numberBits digest digestBits D commit constraints s σ)
      (fun w l c => coinsBefore coin numberBits c (closeMove (constraints s) numberBits w (l - 1))) radius
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t)
      e.opening) :
    ConversationKnowledgeSoundness coin numberBits digest digestBits D eval commit constraints lagrange skip pinned
      packing ω node leaf saltBits low s (draws (draws elements (24 + (constraints s).blocksLog)) 2)
      ((Transfer.pairs (frontCoinDraws elements (constraints s)) openings).map fun (t, oc) => frontCoins oc t) seeds
      UsesSeed e list :=
  conversation_knowledge_sound_front coin numberBits digest digestBits D eval commit constraints decode lagrange skip
    pinned packing ω node leaf saltBits low s (fun s => searchDecoder packing ω (constraints s) radius) radius list
    _ elements openings seeds UsesSeed e decodes hm none indep d W O V P facts
    (searchDecoder_complete packing ω _ radius) (searchDecoder_few packing ω _ radius list size)
    (extractor_usesSeed lagrange skip pinned packing ω node leaf saltBits low (constraints s)
      (searchDecoder packing ω (constraints s) radius) (decode s)) nodup fit front
    (fun z fails => (link_sound elements nodup (constraints s) z fails).trans link) openingSound

end front

end Constructions.FlockTyped
