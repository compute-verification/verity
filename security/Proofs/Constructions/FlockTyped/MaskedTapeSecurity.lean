module
public import Proofs.Constructions.EndpointWire
public import Proofs.Constructions.EndpointCommitment
public import Proofs.Constructions.FlockTyped.MaskedBitHonest
public import Proofs.Constructions.FlockTyped.MaskedTapeVerifier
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

/-- Correctly opened challenges preserve the verifier's verdict for
every inner endpoint, including one that refuses a transfer. -/
theorem checkedMasked_verdict {A : Type} (p : Endpoint Party Bool A) (bs : Message)
    (size : Nat) (cert : Nat → Message) (test : Nat → Bool → Message → Bool)
    (valid : ∀ i v, bs[i]? = some v → (cert i).length = size ∧ test i v (cert i) = true) :
    let v := maskedTapeVerifier C s least limit bs
    (runAgainst verifier prover (openChallenges cert v) (checkChallenges verifier size test p)).any Prod.fst =
      (runAgainst verifier prover v p).any Prod.fst := by
  dsimp only
  unfold maskedTapeVerifier
  split
  · rename_i len
    obtain ⟨h,eq,_⟩ := maskedChallengeTape_complete (shape) bs len
    have fit := fit_maskedSession h
    apply openChallenges_verdict prover verifier cert verifier_ne_prover.symm size test p _ bs valid
    rw [← eq,supply_masked _ _ _ fit]
    exact maskedSession_lastInput _ _ _ fit
  · rfl

/-- The same uniform challenges and prover windows suffice after framing.
The receipt for each slot is fixed before the exchange. Completeness
needs valid openings only, with no hiding or binding assumption. -/
theorem checkedMasked_complete {M : Type} (size : Nat) (receipt : Message → Nat → M)
    (cert : Message → Nat → Message) (check : Nat → M → Bool → Message → Bool)
    (valid : ∀ bs ∈ seqs [false,true] (maskedChallengeBits (shape)), ∀ i v, bs[i]? = some v →
      (cert bs i).length = size ∧ check i (receipt bs i) v (cert bs i) = true)
    (large : 25 ≤ least) (small : least ≤ 35)
    (blocks : blockLog C s + 4 ≤ least) (tapes : List Tape)
    (fits : ∀ a : Witness, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ t ∈ tapes, ∀ c ∈ everyMaskedSession everyNumber (shape),
      ∀ m ∈ (frames).write (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    let draws := Transfer.pairs tapes (seqs [false,true] (maskedChallengeBits (shape)))
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => maskedBits C s least a t)
      (fun bs => (receipt bs,openChallenges (cert bs) (maskedTapeVerifier C s least limit bs)))
      (fun p v _ => runAgainst verifier prover v.2
        (checkChallenges verifier size (fun i => check i (v.1 i)) p))
      (fun _ result => result.any Prod.fst = true)
      (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 + 4 * (shape).m * draws.length / 2 ^ 128) := by
  intro draws x a rel
  refine le_trans (hits.mono_mem draws ?_) (maskedTape_complete C s least limit large small blocks tapes fits x a rel)
  rintro ⟨t,bs⟩ mem
  cases x
  dsimp only [id_eq]
  rw [verifyMaskedTape_run,checkedMasked_verdict C s least limit _ bs size (cert bs)
    (fun i => check i (receipt bs i)) (valid bs (Transfer.pairs_mem.mp mem).2)]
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
        QueriesSeed (fun p x bad => recordedWithin C s least second d rate (represent p) x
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
  refine KnowledgeSound.encodeChallenges (fun c => c ∈ cs) write read (Prod.map read id)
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

variable {A : Type}

/-- Actual inputs to the framed verifier, including every partial reply.
Opening lengths and values need not be valid for this recording law. -/
def recordCheckedMasked (cert : Message → Nat → Message) (p : Endpoint Party Bool A)
    (bs : Message) (_ : Unit) :=
  (bs,incoming verifier prover (openChallenges (cert bs) (maskedTapeVerifier C s least limit bs)) p)

theorem verifyCheckedMasked_run (cert : Message → Nat → Message)
    (p : Endpoint Party Bool A) (bs : Message) :
    verifyMaskedTape C s least limit (recordCheckedMasked C s least limit cert p bs ()) =
      (runAgainst verifier prover (openChallenges (cert bs) (maskedTapeVerifier C s least limit bs)) p).any
        Prod.fst := by
  by_cases len : bs.length = maskedChallengeBits (shape)
  · obtain ⟨h,eq,_⟩ := maskedChallengeTape_complete (shape) bs len
    have fit := fit_maskedSession h
    rw [← eq,recordCheckedMasked,verifyMaskedTape_eq _ _ _ _ _ fit,maskedTapeVerifier_eq _ _ _ _ _ fit]
    exact (openChallenges_replay prover verifier verifier_ne_prover.symm _ (maskedSession_lastInput _ _ _ fit)
      (verifyMaskedMessages setup s _) 0 p).symm
  · cases p <;> simp [verifyMaskedTape,recordCheckedMasked,maskedTapeVerifier,len,openChallenges,
      incoming,connect,sentValues,runAgainst,fromInputs]

/-- Fix one prover before the tape is drawn. Simulate its opening data
from each delivered prefix. The same endpoint works on all reruns. -/
def unframeMasked (opening : Message → Message) (p : Endpoint Party Bool A) :=
  unframe prover verifier opening
    (projectedMaskedSession (shape) limit (zeroMaskedCoins (shape))) p []

theorem recordCheckedMasked_eq (opening : Message → Message) (cert : Message → Nat → Message)
    (p : Endpoint Party Bool A) (bs : Message) (x : Unit)
    (causal : ∀ i, i < bs.length → cert bs i = opening (bs.take (i+1))) :
    recordCheckedMasked C s least limit cert p bs x =
      recordMaskedTape C s least limit (unframeMasked C s least limit opening p) bs x := by
  let q := projectedMaskedSession (shape) limit (zeroMaskedCoins (shape))
  unfold recordCheckedMasked recordMaskedTape maskedTapeVerifier
  split
  · rw [openChallenges_return]
    unfold incoming
    rw [connect_return_log,connect_return_log]
    exact Prod.ext rfl (incoming_openChallenges prover verifier opening verifier_ne_prover.symm
      (cert bs) q p none bs [] 0 (by simpa using causal))
  · cases p <;> cases unframeMasked C s least limit opening _ <;> rfl

section
open Verity.Commitment
variable {R M : Type}
local notation "Slot" => Fin (maskedChallengeBits (shape))

/-- The prover is chosen before the draw and receives every receipt up
front. The verifier opens only the challenge currently being issued. -/
def recordCommittedMasked (issue : Slot → Bool → R → M) (write : Slot → Bool → R → Message)
    (p : (Slot → M) → Endpoint Party Bool A) (z : Message × (Slot → R)) (x : Unit) :=
  recordCheckedMasked C s least limit (fun bs => openings write bs z.2)
    (p fun i => issue i (z.1[i.val]?.getD false) (z.2 i)) z.1 x

/-- Perfect hiding gives one extractor for arbitrary wire provers.
The main run has honest uniform slot randomness by rerandomize_uniform.
The seed uses the same base draw to keep receipts fixed across queries.
Neither finding this coupling nor decoding the replies is time bounded. -/
theorem checkedMasked_knowledge_sound [Fintype R] [Nonempty R]
    (issue : Slot → Bool → R → M) (write : Slot → Bool → R → Message)
    (hide : ∀ i, (PMF.uniformOfFintype R).map (issue i false) =
      (PMF.uniformOfFintype R).map (issue i true))
    {within : Endpoint Party Bool Unit → Unit → (Message × List Message → Prop) → Prop}
    (sound : KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordMaskedTape C s least limit) (fun _ t => verifyMaskedTape C s least limit t = true)
      QueriesSeed within) :
    ∃ shift : Slot → Bool → Equiv.Perm R,
      (∀ i b r, issue i b (shift i b r) = issue i false r) ∧
      KnowledgeSound (Statement := Unit) (Prover := (Slot → M) → Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (recordCommittedMasked C s least limit issue write)
        (fun _ t => verifyMaskedTape C s least limit t = true)
        QueriesSeed (fun p x bad => ∀ r : Slot → R,
          let draw := fun bs => (bs,rerandomize shift bs r)
          within (unframeMasked C s least limit (online write shift r) (p fun i => issue i false (r i))) x
            (fun z => bad (Prod.map draw (List.map draw) z))) := by
  obtain ⟨shift,fixed⟩ := relabel issue hide
  let play := fun (p : (Slot → M) → Endpoint Party Bool A) (r : Slot → R) =>
    unframeMasked C s least limit (online write shift r) (p fun i => issue i false (r i))
  refine ⟨shift,fixed,KnowledgeSound.sharedRandomness (rerandomize shift) play ?_ sound⟩
  intro p r bs x
  have receipts : (fun i : Slot => issue i (bs[i.val]?.getD false) (rerandomize shift bs r i)) =
      fun i => issue i false (r i) := funext fun i => fixed _ _ _
  unfold recordCommittedMasked
  dsimp only
  rw [receipts]
  exact recordCheckedMasked_eq C s least limit (online write shift r)
    (fun ys => openings write ys (rerandomize shift ys r)) _ bs x (openings_online write shift r bs)

end
end Constructions.FlockTyped.Deployed
