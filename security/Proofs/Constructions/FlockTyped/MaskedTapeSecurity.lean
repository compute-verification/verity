module
public import Proofs.Constructions.FlockTyped.MaskedBitHonest
public import Proofs.Constructions.FlockTyped.MaskedTapeVerifier
public import Proofs.Constructions.FlockTyped.EncodedSeed
import security.Proofs.Transfer.Finite

public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common Endpoint
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least limit : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "Draw" => MaskedSessionCoins F128 (shape)
local notation "Cap" => Bool × Fin (levelsAt (Constraints.m (shape)) - 1)
local notation "Witness" => Opening D (Blind := Bits blindBits)
local notation "Tape" => Window F128 shape (maskSlot C s) 1536
local notation "frames" => Format.maskedSession numberCodec 128 digestCodec 512 (shape)

/-- Uniform independent verifier bits suffice for the same completeness
bound, including the rank test. The public limit covers each honest frame. -/
theorem maskedTape_complete (large : 25 ≤ least) (small : least ≤ 35)
    (blocks : blockLog C s + 4 ≤ least) (tapes : List Tape)
    (fits : ∀ a : Witness, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ t ∈ tapes, ∀ c ∈ everyMaskedSession everyNumber (shape),
      ∀ m ∈ (frames).write (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    let draws := Transfer.pairs tapes (seqs [false,true] (maskedChallengeBits (shape)))
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => maskedBits C s least a t) id (recordMaskedTape C s least limit)
      (fun _ t => verifyMaskedTape C s least limit t = true)
      (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 + 4 * (shape).m * draws.length / 2 ^ 128) := by
  intro draws x a rel
  let cs := everyMaskedSession everyNumber (shape)
  let encode := Prod.map (id : Tape → Tape) (maskedChallengeTape (shape))
  have full : FullSize everyNumber 128 := ⟨Finset.nodup_toList _,length_everyNumber⟩
  have perm : ((Transfer.pairs tapes cs).map encode).Perm draws := by
    have p := (List.Perm.refl tapes).flatMap (fun t _ => (maskedChallengeTape_perm (shape) full).map (Prod.mk t))
    simpa only [Transfer.pairs,List.map_flatMap,List.map_map,encode,Prod.map,Function.comp_def,id_eq,cs,draws] using p
  have base := projectedMasked_complete C s least limit large small blocks tapes fits x a rel
  have same (ev : Tape × Message → Prop) : hits draws ev = hits (Transfer.pairs tapes cs) (fun a => ev (encode a)) := by
    rw [← hits_map encode (Transfer.pairs tapes cs) ev]
    unfold hits
    exact perm.symm.countP_eq _
  rw [same,← perm.length_eq,List.length_map]
  refine le_trans (hits.mono_mem _ ?_) base
  rintro ⟨t,c⟩ mem
  have fit := fit_maskedSession (Transfer.pairs_mem.mp mem).2
  cases x
  dsimp only [Function.comp_apply,encode,Prod.map,id_eq]
  rw [verifyMaskedTape_run,maskedTapeVerifier_eq C s least limit c fit]
  exact id

/-- A single message prover agrees with the frames actually read on
every fitting challenge. The extractor itself receives only the private
verifier tape and the incoming bits. See masked_verifier_tapes for the
joint law of the main run and all reruns. -/
theorem maskedTape_knowledge_sound {A : Type} (second : Bool)
    (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35) :
    let cs := everyMaskedSession coinList (shape)
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (run σ c)
    let write := maskedChallengeTape (shape)
    ∃ represent : Endpoint Party Bool A → Strategy,
      (∀ p c, c.Fit → run (represent p) c =
        (projectedMaskedReplies (shape) limit p c).bind (Replies.all (frames).parse)) ∧
    ∃ d : MaskedSessionResponse (ByteDigest 64) F128 (shape),
      (d.first.covered.opening.Shaped (shape).m ∧ d.second.covered.opening.Shaped (shape).m) ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (recordMaskedTape C s least limit) (fun _ t => verifyMaskedTape C s least limit t = true)
        UsesSeed (fun p x bad => recordedWithin C s least second d rate (represent p) x
          (fun r => bad (Prod.map write (List.map write) r))) := by
  intro cs run entries write
  let strategy := (maskedSessionPhase numberCodec 128 digestCodec 512 (shape)).bitStrategy (A := A) limit
  obtain ⟨d,shaped,rate,rates,sound⟩ :=
    maskedProverBits_knowledge_sound (A := A) C s least limit second large small
  refine ⟨strategy,?_,d,(maskedSessionPhase_shaped ..).mp shaped,rate,rates,?_⟩
  · intro p c fit
    rw [← Replies.maskedSession_eq]
    exact (maskedBitStrategy_response C s least limit p c fit).symm
  let read := completeMaskedCoins numberCodec 128 (shape)
  refine Network.encodeChallenges (fun c => c ∈ cs) write read (Prod.map read id)
    (fun c h => completeMaskedCoins_tape _ c (fit_maskedSession h)) ?_ ?_ ?_ sound
  · intro p c x hc
    have fit := fit_maskedSession hc
    dsimp only [recordMaskedTape,Prod.map,id_eq,write,read]
    rw [completeMaskedCoins_tape _ _ fit,maskedTapeVerifier_eq _ _ _ _ _ fit]
  · intro p c x hc
    have fit := fit_maskedSession hc
    dsimp only [write,recordMaskedTape]
    rw [verifyMaskedTape_eq _ _ _ _ _ fit,maskedTapeVerifier_eq _ _ _ _ _ fit]
  · intro p
    exact recordedWithin.onSupport C s least second d rate (strategy p)

end Constructions.FlockTyped.Deployed
