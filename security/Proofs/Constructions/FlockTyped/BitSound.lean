module
public import Proofs.Constructions.FlockTyped.CapOrder
public import Proofs.Constructions.FlockTyped.ChallengeTape
public import Proofs.Constructions.FlockTyped.RequestLayout
public import Proofs.Constructions.FlockTyped.HonestCoins

public import Proofs.Constructions.FlockTyped.BitChannel
public import Proofs.Constructions.FlockTyped.FrontEndpoint
public import Proofs.Constructions.FlockTyped.DeployedEndpoint
public import Proofs.Constructions.FlockTyped.WireReplay
public import Proofs.Constructions.FlockTyped.DeployedCodecs

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Rounds Rounds.Execution Common
open _root_.Flock (F128)

variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
    {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
    (s : DecidedStatement D commit) (least : Nat)

local notation "setup" => (constraints C · least)
local notation "shape" => constraints C s least
local notation "phase" => sessionPhase numberCodec 128 digestCodec 512 shape

theorem session_last (S : Constraints) (bits : Nat) : ∃ pre, sessionTurns S bits = pre ++ [.send] :=
  twicePhase_last ..

theorem bitStrategy_response {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 shape) (fit : c.Fit) :
    response numberCodec 128 digestCodec 512 D commit setup s (bitStrategy shape limit p) c =
      projectedExchange shape limit p c := by
  rw [projectedExchange,projectedReplies,projectedSession,← Replies.session_eq]
  exact (phase).bitStrategy_exchange ((plainFraming shape).tests.map (Frame.receiveChecked prover limit)) p c
    (Network.request_layout numberCodec 128 number_length shape (zeroCoins_fit shape) fit)
    (sessionRequest_eq shape c fit) (.inr (session_last shape 128))
    (sessionPhase_backs numberCodec 128 digestCodec 512 deployed_codecs.long deployed_codecs.back shape)
    ((sessionPhase_fits ..).mpr fit)

/-- The initial table is fixed before any challenge. Later tables can
depend on exactly the bits released before their commitment frame. -/
def capHistory (S : Constraints) (w : Fin 2) : Nat → SessionCoins F128 S → Message
  | 0, _ => []
  | i+1, c => (challengeTape S c).take (challengeBitsBefore S (capFrame S w i))

theorem capHistory_released {S : Constraints} (w : Fin 2) (i : Nat) (c : SessionCoins F128 S)
    (fit : c.Fit) {xs : List Message} (len : xs.length = capFrame S w i) :
    ((sessionRequest S c).repliesTo xs).flatMap Prod.snd = capHistory S w (i+1) c := by
  rw [challenges_before _ _ fit,len,capHistory]

private theorem capFrame_draws (S : Constraints) (w : Fin 2) (i : Nat) (hi : i < levelsAt S.m - 1) :
    drawsBeforeSend (sessionTurns S 128) (capFrame S w i) =
      drawsIn (sessionTurns S 128) (closeMove S 128 w i) := by
  let c := (zeroCoins (E := F128) S).first
  have fit : c.opening.Fit S := (zeroCoins_fit S).1
  have rep : sendCount (repetitionTurns S 128) = (plainRepFrames S).tests.length :=
    sendCount_of_read (repetitionPhase numberCodec 128 digestCodec 512 S) c
      ((repetitionPhase_fits ..).mpr fit) (plainRepetition_read S c fit) (repetition_endpoint S c fit)
  have fold (j : Nat) : sendCount (laneTurns S.m j 128 ++ foldTurns S.m j 128) =
      (foldFrames S.m j).tests.length := by
    rw [sendCount_append,sendCount_laneTurns,fold_count,
      show sendCount (foldTurns S.m j 128) = 4 from rfl]
    have := lanesAt_pos S.m j
    omega
  obtain ⟨p,q,hp,len,sends,_⟩ := session_rep 128 S w
  obtain ⟨r,hr⟩ := shape_closeSend 128 S.m i hi
  let pre := p ++ frontTurns S 128 ++ closeBefore 128 S.m i
  have turns : sessionTurns S 128 = pre ++ .send :: (r ++ q) := by
    rw [hp,repetitionTurns_eq,hr]
    simp only [pre,List.append_assoc,List.cons_append]
  have index : closeMove S 128 w i = pre.length := by
    unfold pre
    rw [closeMove_eq,← len,List.length_append,List.length_append]
  have frame : capFrame S w i = sendCount pre := by
    apply capFrame_eq S w i _ hi
    · have count : sendCount (sessionTurns S 128) = (plainFraming S).tests.length :=
        sendCount_of_read (sessionPhase numberCodec 128 digestCodec 512 S) (zeroCoins S)
          ((sessionPhase_fits ..).mpr (zeroCoins_fit S)) (session_read S _ (zeroCoins_fit S))
          (sessionRequest_eq S _ (zeroCoins_fit S))
      rw [← count,turns,sendCount_append pre,sendCount_send]
      omega
    unfold repetitionCount pre
    rw [sendCount_append,sendCount_append,sends,rep,front_sendCount,closeBefore,sendCount_append,
      sendCount_laneTurns,lanesBefore,sendCount_append,sendCount_flatMap,List.length_flatMap]
    simp only [fold]
    rfl
  rw [turns,index,frame,drawsIn_prefix,← Nat.add_zero (sendCount pre),drawsBeforeSend_append_ge]
  rfl

/-- The prover can distinguish two supported challenge prefixes at the
cap exactly when their encodings differ. No later draws enter the key. -/
theorem capHistory_iff (S : Constraints) (w : Fin 2) (l : Nat)
    (pos : 0 < l) (hl : l < (schedule S.m).length) (c d : SessionCoins F128 S)
    (fc : c.Fit) (fd : d.Fit) :
    coinsBefore numberCodec 128 c (closeMove S 128 w (l-1)) =
      coinsBefore numberCodec 128 d (closeMove S 128 w (l-1)) ↔
      capHistory S w l c = capHistory S w l d := by
  cases l with
  | zero => omega
  | succ i =>
    rw [length_schedule] at hl
    have cut := capFrame_draws S w i (by omega)
    let xs : List Message := List.replicate (capFrame S w i) []
    have release (a : SessionCoins F128 S) (fa : a.Fit) :
        capHistory S w (i+1) a = (coinsBefore numberCodec 128 a (closeMove S 128 w i)).flatten := by
      rw [← capHistory_released w i a fa (xs := xs) (List.length_replicate ..),
        Phase.request_challenges (sessionTurns S 128) (sessionDraws numberCodec 128 a) xs (sessionRequest_eq _ _ fa),List.length_replicate,cut]
      rfl
    constructor
    · intro h
      rw [release c fc,release d fd]
      exact congrArg List.flatten h
    · intro h
      rw [capHistory,capHistory,challengeTape_eq _ _ fc,challengeTape_eq _ _ fd,
        challengeBitsBefore_eq,cut] at h
      exact ChallengePrefix.reply_prefix (sessionDraws numberCodec 128)
        (fun a => coinsBefore numberCodec 128 a (closeMove S 128 w i)) _
        (sessionDraws_widths numberCodec 128 number_length number_back S c fc)
        (sessionDraws_widths numberCodec 128 number_length number_back S d fd) h id

/-- The same four error terms for all representations of a projected exchange. -/
def projectedBound {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A) :=
  let S := shape
  withinBound sizedNode sizedLeaf 1536 low S
    (capHistory S)
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange shape limit p)

theorem projectedBound.onSupport {A : Type} (limit reruns : Nat) (p : Endpoint Party Bool A)
    (x : Unit) (bad bad' : SessionCoins F128 shape × List (SessionCoins F128 shape) → Prop) :
    let S := shape
    let runs := sessions (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    (∀ r : SessionCoins F128 S × List (SessionCoins F128 S), r.1 ∈ runs → (∀ c ∈ r.2, c ∈ runs) → (bad r ↔ bad' r)) →
    projectedBound C s least limit reruns p x bad → projectedBound C s least limit reruns p x bad' := by
  intro S runs events
  exact withinBound_onSupport sizedNode sizedLeaf 1536 low S (capHistory S)
    (capHistory S)
    (draws (draws coinList (24 + S.blocksLog)) 2) (runCoins D commit setup s coinList)
    reruns (projectedExchange shape limit p) _ x bad bad' (fun _ _ _ _ _ _ _ _ => Iff.rfl) (fun _ _ => rfl) events

/-- Keep failed reruns as missing replies, in their original positions. -/
noncomputable def recoverFrames :=
  recoverOpening C sizedNode sizedLeaf 1536 s least ∘
    List.map (fun t : SessionCoins F128 shape × Option (List Message) =>
      (t.1,t.2.bind (Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse)))

/-- One extractor for all bit peers. Each rerun returns precisely the
challenges and the raw frames delivered to the projected check. The four
error terms are evaluated on these same runs. -/
theorem projected_knowledge_sound {A : Type} (limit : Nat)
    (large : 22 ≤ least) (small : least ≤ 35) (narrow : blockLog C s ≤ 35)
    (ports : s.ports.length ≤ 2 ^ 10) (reruns : Nat) (positive : 0 < reruns) :
    KnowledgeSound (Statement := Unit)
      (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a) id
      (fun p c _ => (c,projectedReplies shape limit p c))
      (fun _ t => checkBits shape t = true)
      (UsesDecoder fun _ => recoverFrames C s least) (projectedBound (A := A) C s least limit reruns) := by
  let parse := fun t : SessionCoins F128 shape × Option (List Message) =>
    (t.1,t.2.bind (Replies.all (Format.session numberCodec 128 digestCodec 512 shape).parse))
  have sound := replay_knowledge_sound C numberCodec 128 digestCodec 512 sizedNode sizedLeaf 1536 s least
    large small narrow ports reruns positive (bitStrategy (A := A) shape limit)
    (projectedExchange shape limit) (capHistory shape) (capHistory_iff shape)
    (fun p c _ => bitStrategy_response C s least limit p c)
  refine KnowledgeSound.execution id parse (fun _ _ _ => rfl) ?_ (fun _ uses => uses.comap parse) sound
  intro p c _
  rw [checkBits_eq]
  rfl

end Constructions.FlockTyped.Deployed
