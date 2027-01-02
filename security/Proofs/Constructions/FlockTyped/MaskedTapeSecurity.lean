module
public import security.Proofs.Endpoint.Argument
public import Proofs.Constructions.EndpointWire
public import Proofs.Constructions.EndpointCommitment
public import Proofs.Constructions.FlockTyped.MaskedBitHonest
public import Proofs.Constructions.FlockTyped.MaskedTapeVerifier
public import Proofs.Constructions.FlockTyped.RecordedProbability
public import Proofs.Constructions.Reruns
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
      (fun _ a t => maskedBits C s least a t) id (recordTape verifier prover (fun _ : Unit => maskedTapeVerifier shape limit))
      (fun _ t => verifyTape prover (maskedTapeVerifier shape limit) t = true)
      (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 + 4 * (shape).m * draws.length / 2 ^ 128) := by
  intro draws x a rel
  let cs := everyMaskedSession everyNumber (shape)
  let encode := Prod.map (id : Tape → Tape) (maskedChallengeTape (shape))
  have perm : ((Transfer.pairs tapes cs).map encode).Perm draws := by
    have p := (List.Perm.refl tapes).flatMap (fun t _ => (maskedChallengeTape_perm (shape) everyNumber_full).map (Prod.mk t))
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
  rw [verifyMaskedTape_run,maskedTapeVerifier_eq shape limit c fit]
  exact id

/-- Correctly opened challenges preserve the verifier's verdict for
every inner endpoint, including one that refuses a transfer. -/
theorem checkedMasked_verdict {A : Type} (p : Endpoint Party Bool A) (bs : Message)
    (size : Nat) (cert : Nat → Message) (test : Nat → Bool → Message → Bool)
    (valid : ∀ i v, bs[i]? = some v → (cert i).length = size ∧ test i v (cert i) = true) :
    let v := maskedTapeVerifier shape limit bs
    (runAgainst verifier prover (openChallenges cert v) (checkChallenges verifier size test p)).any Prod.fst =
      (runAgainst verifier prover v p).any Prod.fst := by
  dsimp only
  unfold maskedTapeVerifier
  split
  · exact openChallenges_verdict prover verifier cert verifier_ne_prover.symm size test p _ bs valid
      ((maskedSession_lastInput (shape) limit (zeroMaskedCoins (shape))).supply bs) _
  · rfl

/-- The same uniform challenges and prover windows suffice after framing.
The receipt for each slot is fixed before the exchange. Completeness
needs valid openings only, with no hiding or binding assumption. -/
theorem checkedMasked_complete {M : Type} (width : Nat) (decode : Message → Option (Nat → M))
    (header : Message → Message) (size : Nat) (receipt : Message → Nat → M)
    (cert : Message → Nat → Message) (check : Nat → M → Bool → Message → Bool)
    (read : ∀ bs ∈ seqs [false,true] (maskedChallengeBits (shape)),
      (header bs).length = width ∧ decode (header bs) = some (receipt bs))
    (valid : ∀ bs ∈ seqs [false,true] (maskedChallengeBits (shape)), ∀ i v, bs[i]? = some v →
      (cert bs i).length = size ∧ check i (receipt bs i) v (cert bs i) = true)
    (large : 25 ≤ least) (small : least ≤ 35)
    (blocks : blockLog C s + 4 ≤ least) (tapes : List Tape)
    (fits : ∀ a : Witness, Relation D RowOp.eval commit s.toCircuitStatement a →
      ∀ t ∈ tapes, ∀ c ∈ everyMaskedSession everyNumber (shape),
      ∀ m ∈ (frames).write (compiledMaskedResponse C s least a t c), m.length ≤ limit) :
    let draws := Transfer.pairs tapes (seqs [false,true] (maskedChallengeBits (shape)))
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => checkCommittedChallenges verifier (receiveFixed verifier decode width) size check
        (fun _ => maskedBits C s least a t))
      (fun bs => commitChallenges prover (header bs) (cert bs) (maskedTapeVerifier shape limit bs))
      (fun p v _ => runAgainst verifier prover v p)
      (fun _ result => result.any Prod.fst = true)
      (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 + 4 * (shape).m * draws.length / 2 ^ 128) := by
  intro draws x a rel
  refine le_trans (hits.mono_mem draws ?_) (maskedTape_complete C s least limit large small blocks tapes fits x a rel)
  rintro ⟨t,bs⟩ mem
  cases x
  dsimp only [id_eq]
  obtain ⟨len,decoded⟩ := read bs (Transfer.pairs_mem.mp mem).2
  rw [verifyMaskedTape_run,commitChallenges,checkCommittedChallenges,← len,
    runAgainst_frame verifier_ne_prover,decoded,Option.elim_some,checkedMasked_verdict C s least limit _ bs size (cert bs)
    (fun i => check i (receipt bs i)) (valid bs (Transfer.pairs_mem.mp mem).2)]
  exact id

@[expose] noncomputable def recoverMaskedTape (second : Bool) :=
  recoverMaskedFrames C s least second ∘ List.map (replayTape prover
    (fun bs => ((Draws.maskedSession (Format.number numberCodec 128) (shape)).all bs).getD
      (zeroMaskedCoins (shape))) (projectedMaskedSession (shape) limit))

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
    ∃ d : MaskedSessionResponse (ByteDigest 64) F128 (shape),
      (d.first.covered.opening.Shaped (shape).m ∧ d.second.covered.opening.Shaped (shape).m) ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (recordTape verifier prover (fun _ : Unit => maskedTapeVerifier shape limit)) (fun _ t => verifyTape prover (maskedTapeVerifier shape limit) t = true)
        (UsesDecoder fun _ => recoverMaskedTape C s least limit second)
        (fun p x bad => recordedWithin C s least second d rate (maskedBitStrategy (shape) limit p) x
          (fun r => bad (Prod.map write (List.map write) r))) := by
  intro cs run entries write
  let strategy := maskedBitStrategy (A := A) (shape) limit
  obtain ⟨d,shaped,rate,rates,sound⟩ :=
    projectedMasked_knowledge_sound (A := A) C s least limit second large small
  refine ⟨d,(maskedSessionPhase_shaped ..).mp shaped,rate,rates,?_⟩
  let read := fun bs =>
    ((Draws.maskedSession (Format.number numberCodec 128) (shape)).all bs).getD (zeroMaskedCoins (shape))
  refine KnowledgeSound.fromInputs verifier_ne_prover (fun c => c ∈ cs) write read ?_
    (projectedMaskedSession (shape) limit) (fun c => verifyMaskedMessages shape (write c))
    (maskedTapeVerifier shape limit) (fun c hc => maskedTapeVerifier_eq _ _ c (fit_maskedSession hc))
    (fun c _ => maskedSession_lastInput (shape) limit c)
    (fun p => recordedWithin.onSupport C s least second d rate (strategy p)) sound
  intro c hc
  dsimp only [read,write]
  rw [decode_maskedChallengeTape _ c (fit_maskedSession hc)]
  rfl

variable {A : Type}

/-- Actual inputs to the framed verifier, including every partial reply.
Opening lengths and values need not be valid for this recording law. -/
def recordCheckedMasked (header : Message) (cert : Nat → Message) :=
  recordTape (A := A) verifier prover (fun (_ : Unit) b => commitChallenges prover header cert (maskedTapeVerifier shape limit b))

theorem verifyCheckedMasked_run (header : Message) (cert : Nat → Message)
    (p : Endpoint Party Bool A) (bs : Message) :
    verifyTape prover (maskedTapeVerifier shape limit)
        (recordCheckedMasked C s least limit header cert p bs ()) =
      (runAgainst verifier prover
        (commitChallenges prover header cert (maskedTapeVerifier shape limit bs)) p).any Prod.fst := by
  unfold recordCheckedMasked verifyTape recordTape maskedTapeVerifier commitChallenges
  dsimp only
  split
  · obtain ⟨last,empty⟩ := maskedSession_required (shape) limit (zeroMaskedCoins (shape))
    obtain ⟨tail,stop⟩ := last.supply_spec bs
    have safe := LastInput.bind prover (sendAll prover header)
      (fun _ => openChallenges cert (supply none (projectedMaskedSession (shape) limit
        (zeroMaskedCoins (shape))) bs)) (fun _ => ⟨tail.openChallenges prover cert 0,
          by rw [fromInputs_openChallenges]; exact stop empty⟩)
    rw [← fromInputs_openChallenges prover cert _ 0,← fromInputs_sendAll prover header,
      openChallenges_return,← bind_assoc]
    exact LastInput.verdict verifier_ne_prover safe.1 _ p
  · rw [incoming_afterSend verifier_ne_prover,runAgainst_bind]
    cases afterSend verifier prover header p <;>
      cases runAgainst verifier prover (sendAll prover header) p <;> rfl

/-- Fix one prover before the tape is drawn. Simulate its opening data
from each delivered prefix. The same endpoint works on all reruns. -/
def unframeMasked (opening : Message → Message) (p : Endpoint Party Bool A) :=
  unframe prover verifier opening
    (projectedMaskedSession (shape) limit (zeroMaskedCoins (shape))) p []

theorem recordCheckedMasked_eq (header : Message) (opening : Message → Message) (cert : Nat → Message)
    (p : Endpoint Party Bool A) (bs : Message) (x : Unit)
    (causal : ∀ i, i < bs.length → cert i = opening (bs.take (i+1))) :
    recordCheckedMasked C s least limit header cert p bs x =
      recordTape verifier prover (fun _ : Unit => maskedTapeVerifier shape limit) (unframeMasked C s least limit opening
        (afterSend verifier prover header p)) bs x := by
  let q := projectedMaskedSession (shape) limit (zeroMaskedCoins (shape))
  dsimp only [recordCheckedMasked,recordTape,maskedTapeVerifier,commitChallenges]
  rw [incoming_afterSend verifier_ne_prover]
  split
  · rw [openChallenges_return]
    unfold incoming
    rw [connect_return_log,connect_return_log]
    exact Prod.ext rfl (incoming_openChallenges prover verifier opening verifier_ne_prover.symm
      cert q (afterSend verifier prover header p) none bs [] 0 (by simpa using causal))
  · cases afterSend verifier prover header p <;> cases unframeMasked C s least limit opening _ <;> rfl

section
open Verity.Commitment
variable {R M : Type} {n : Nat}
local notation "Slot" => Fin n

/-- Send the encoded receipts before the first request. The prover is a
single endpoint, free to stop even during this initial frame. -/
def recordCommittedMasked (issue : Slot → Bool → R → M) (write : Slot → Bool → R → Message)
    (pack : (Slot → M) → Message)
    (p : Endpoint Party Bool A) (z : Message × (Slot → R)) (x : Unit) :=
  recordCheckedMasked C s least limit (pack fun i => issue i (z.1[i.val]?.getD false) (z.2 i))
    (openings write z.1 z.2) p z.1 x

/-- Perfect hiding gives one extractor for arbitrary wire provers.
The main run has honest uniform slot randomness by rerandomize_uniform.
The seed uses the same base draw to keep receipts fixed across queries.
Neither finding this coupling nor decoding the replies is time bounded. -/
theorem checkedMasked_knowledge_sound [Fintype R] [Nonempty R] {second : Bool}
    (issue : Slot → Bool → R → M) (write : Slot → Bool → R → Message)
    (pack : (Slot → M) → Message)
    (hide : ∀ i, (PMF.uniformOfFintype R).map (issue i false) =
      (PMF.uniformOfFintype R).map (issue i true))
    {within : Endpoint Party Bool Unit → Unit → (Message × List Message → Prop) → Prop}
    (sound : KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordTape verifier prover (fun _ : Unit => maskedTapeVerifier shape limit)) (fun _ t => verifyTape prover (maskedTapeVerifier shape limit) t = true)
      (UsesDecoder fun _ => recoverMaskedTape C s least limit second) within) :
    ∃ shift : Slot → Bool → Equiv.Perm R,
      (∀ i b r, issue i b (shift i b r) = issue i false r) ∧
      KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
        (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
        (recordCommittedMasked C s least limit issue write pack)
        (fun _ t => verifyTape prover (maskedTapeVerifier shape limit) t = true)
        (UsesDecoder fun _ => recoverMaskedTape C s least limit second)
        (fun p x bad => ∀ r : Slot → R,
          let draw := fun bs => (bs,rerandomize shift bs r)
          within (unframeMasked C s least limit (online write shift r) (afterSend verifier prover (pack fun i => issue i false (r i)) p)) x
            (fun z => bad (Prod.map draw (List.map draw) z))) := by
  obtain ⟨shift,fixed⟩ := relabel issue hide
  let play := fun (p : Endpoint Party Bool A) (r : Slot → R) =>
    unframeMasked C s least limit (online write shift r) (afterSend verifier prover (pack fun i => issue i false (r i)) p)
  refine ⟨shift,fixed,KnowledgeSound.sharedRandomness (rerandomize shift) play ?_ sound⟩
  intro p r bs x
  have receipts : (fun i : Slot => issue i (bs[i.val]?.getD false) (rerandomize shift bs r i)) =
      fun i => issue i false (r i) := funext fun i => fixed _ _ _
  unfold recordCommittedMasked
  dsimp only
  rw [receipts]
  exact recordCheckedMasked_eq C s least limit _ (online write shift r)
    (openings write bs (rerandomize shift bs r)) _ bs x (openings_online write shift r bs)


/-- Every answer, even from an arbitrary list of malformed records,
is a valid opening. Thus a retry may stop at the first answer. -/
theorem recoverMaskedTape_valid (second : Bool) (ts : List (Message × Message)) (a : Witness)
    (found : recoverMaskedTape C s least limit second ts = some a) :
    Relation D RowOp.eval commit s.toCircuitStatement a := by
  unfold recoverMaskedTape recoverMaskedFrames recoverMaskedOpening at found
  simp only [Function.comp_apply,recover] at found
  obtain ⟨z,picked,rfl⟩ := Option.map_eq_some_iff.mp found
  exact decode_correct C least s z (by simpa using List.find?_some picked)

/-- Independent extraction at a committed challenge endpoint. Each of
k batches has its own fresh receipt randomness and m reruns with that
receipt. The live run shares no randomness with the extractor. The
permutation and the cost of local decoding remain unpriced. -/
theorem independentMasked_knowledge_sound [Fintype R] [Nonempty R]
    (issue : Slot → Bool → R → M) (write : Slot → Bool → R → Message)
    (pack : (Slot → M) → Message)
    (hide : ∀ i, (PMF.uniformOfFintype R).map (issue i false) =
      (PMF.uniformOfFintype R).map (issue i true))
    (second : Bool) (large : 25 ≤ (shape).m) (small : (shape).m ≤ 35)
    (regions : (shape).regions.length ≤ 2 ^ 10)
    (m k : ℕ) (hm : 0 < m) (hk : 0 < k) :
    let cs := everyMaskedSession coinList (shape)
    let run := maskedRunResponse numberCodec 128 digestCodec 512 D commit setup s
    let entries := fun (i : (Cap)) σ c => laterEntries low i.1 c (run σ c)
    ∃ d : MaskedSessionResponse (ByteDigest 64) F128 (shape),
      (d.first.covered.opening.Shaped (shape).m ∧ d.second.covered.opening.Shaped (shape).m) ∧
    ∃ rate : (Cap) → Strategy → ℕ → ℝ,
      (∀ i, IsRowCollisionRate sizedNode sizedLeaf 1536 cs (entries i) i.1 i.2.val (rate i)) ∧
    ∃ shift : Slot → Bool → Equiv.Perm R,
      (∀ i b r, issue i b (shift i b r) = issue i false r) ∧
    let tapes := seqs [false,true] (maskedChallengeBits (shape))
    let batch := Transfer.pairs tapes (seqs tapes m)
    let bases := (Finset.univ : Finset (Slot → R)).toList
    let draw := fun r bs => (bs,rerandomize shift bs r)
    let trials := bases.flatMap fun r => batch.map (Prod.map (draw r) (List.map (draw r)))
    let draws := Transfer.pairs trials (seqs trials k)
    let strategy := fun (p : Endpoint Party Bool A) r => maskedBitStrategy (shape) limit
      (unframeMasked C s least limit (online write shift r)
        (afterSend verifier prover (pack fun i => issue i false (r i)) p))
    KnowledgeSound (Statement := Unit) (Prover := Endpoint Party Bool A)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (recordCommittedMasked C s least limit issue write pack)
      (fun _ t => verifyTape prover (maskedTapeVerifier shape limit) t = true)
      (fun E => E = fun _ => Extractor.retry (fun seed : List (Message × (Slot → R)) =>
        Extractor.rerunAll seed (recoverMaskedTape C s least limit second)))
      (fun p _ bad => ∀ (u v : ℕ), 0 < u → 0 < v → ∀ budget : (Cap) → ℕ, (∀ i, 0 < budget i) →
        let collisions := fun r => (collisionRates C s least second d rate (strategy p r) u v m budget).sum
        (hits draws (fun z => bad (z.1.1,z.2.map Prod.snd)) : ℝ) ≤
          (1 / 2 ^ 96 + missingRate (shape) u v m budget +
            (bases.map collisions).sum / bases.length + 1 / (Real.exp 1 * k)) * draws.length) := by
  intro cs run entries
  obtain ⟨d,shaped,rate,rates,sound⟩ :=
    maskedTape_knowledge_sound (A := Unit) C s least limit second large small
  obtain ⟨shift,fixed,joint⟩ :=
    checkedMasked_knowledge_sound (A := A) C s least limit issue write pack hide sound
  refine ⟨d,shaped,rate,rates,shift,fixed,?_⟩
  intro tapes batch bases draw trials draws strategy
  obtain ⟨E,eq,h⟩ := KnowledgeSound.independent
    (fun _ => recoverMaskedTape_valid C s least limit second) trials k hk joint
  refine ⟨E,eq,fun p x u v hu hv budget positive => ?_⟩
  intro collisions
  apply h p x (1 / 2 ^ 96 + missingRate (shape) u v m budget +
    (bases.map collisions).sum / bases.length)
  intro event allowed
  refine hits.mixture bases batch (fun r => Prod.map (draw r) (List.map (draw r))) event _ collisions ?_
  intro r
  have many : 0 < (batch.length : ℝ) := by
    simp only [batch,tapes,Transfer.pairs_length,length_seqs,List.length_cons,List.length_nil]
    positivity
  exact (div_le_iff₀ many).mp (recordedWithin.tape_probability C s least second d rate
    (strategy p r) (fun z => event (Prod.map (draw r) (List.map (draw r)) z)) (allowed r)
    large small regions u v m hu hv hm budget positive)

end
end Constructions.FlockTyped.Deployed
