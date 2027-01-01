module

public import Proofs.Constructions.SplitLengths
public import Proofs.Constructions.FlockTyped.OpeningEndpoint
public import Proofs.Constructions.FlockTyped.DrawsBack
public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.DeployedFrontPlan

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Frame
open Verity Rounds

/-- Increasing buffer capacity never changes a frame decision on a
prefix already representable in the smaller buffer. -/
theorem replyChecks_agree (bits db : Nat) (S : Constraints) {f : Check}
    (mem : f ∈ replyChecks bits db S) (k n : Nat) (m : Message)
    (hk : m.length ≤ k) (hn : m.length ≤ n) :
    runCheck (f k) (delivered k m) = runCheck (f n) (delivered n m) := by
  rw [runCheck_eq,runCheck_eq]
  have fixed (w : Nat) :
      (checkWidth w k).run @Circuit.BoolGate.eval id (delivered k m) 0 =
        (checkWidth w n).run @Circuit.BoolGate.eval id (delivered n m) 0 :=
    (checkWidth_eq w k m hk).trans (checkWidth_eq w n m hn).symm
  have pair (a w b : Nat) :
      (checkTail bits a w b k).run @Circuit.BoolGate.eval id (delivered k m) 0 =
        (checkTail bits a w b n).run @Circuit.BoolGate.eval id (delivered n m) 0 :=
    (((advances_block k (4*bits)).seq (advances_block k w)).complete m hk).trans
      (((advances_block n (4*bits)).seq (advances_block n w)).complete m hn).symm
  have root := ((advances_block k db).complete m hk).trans ((advances_block n db).complete m hn).symm
  have answers := ((advances_queries db k).complete m hk).trans ((advances_queries db n).complete m hn).symm
  revert f
  simp only [replyChecks,sessionFrames,openingFrames,foldFrames,List.forall_mem_cons,
    List.forall_mem_append,List.forall_mem_map,List.forall_mem_flatMap,List.forall_mem_replicate,
    List.not_mem_nil,false_implies,and_true,implies_true,
    or_true,root,answers,fixed,pair]

end Constructions.FlockTyped.Frame

namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds

section
variable {E : Type} (coin : Codec E) (bits : Nat)
local notation "Peer" => Endpoint Party Message Bool

private theorem level_fixed (rs : List (Wide E)) {next : Peer}
    (h : next.Nonadaptive) : (Lanes.levelRequest coin bits rs next).Nonadaptive := by
  unfold Lanes.levelRequest
  exact List.foldrRecOn (motive := Nonadaptive) rs _ h fun _ tail _ _ =>
    ⟨fun _ _ => rfl,fun _ => tail⟩

private theorem close_fixed (f : FoldCoins E) {next : Peer}
    (h : next.Nonadaptive) : (Lanes.closeRequest coin bits f next).Nonadaptive := by
  unfold Lanes.closeRequest
  refine List.foldrRecOn (motive := Nonadaptive) _ _ ?_ ?_
  · exact ⟨fun _ _ => rfl,fun _ => h⟩
  · exact fun _ rest _ _ => ⟨fun _ _ => rfl,fun _ => rest⟩

private theorem levels_fixed (c : OpeningCoins E) (fs : List (FoldCoins E)) :
    (Lanes.levelsRequest coin bits c fs).Nonadaptive := by
  unfold Lanes.levelsRequest
  refine List.foldrRecOn (motive := Nonadaptive) _ _ (level_fixed coin bits _ ?_) ?_
  · exact True.intro
  exact fun _ tail f _ => level_fixed coin bits _ (close_fixed coin bits f tail)

private theorem twice_fixed (S : Constraints) (pts : LinkPoints E S) {a b : Peer}
    (ha : a.Nonadaptive) (hb : b.Nonadaptive) : (twice coin bits S pts a b).Nonadaptive := by
  refine ⟨fun _ _ => rfl,fun _ => ?_⟩
  exact ha.bind fun _ => hb.bind fun _ =>
    ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => True.intro⟩⟩

variable [Zero E] (S : Constraints)

private theorem front_fixed (ch : RepetitionCoins E S) : (frontRequest coin S ch).Nonadaptive := by
  unfold frontRequest
  exact nonadaptive_receiveRuns _ _ _ (by trivial) _ _

/-- The request fixes every transfer before the replies are known.
The receiver can still reject a malformed frame and stop early. -/
theorem request_nonadaptive (c : SessionCoins E S) :
    (request coin bits S c).Nonadaptive := by
  have rep (ch : RepetitionCoins E S) : (repetitionRequest coin bits S ch).Nonadaptive := by
    apply (front_fixed coin S ch).bind
    exact fun _ => ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => levels_fixed coin bits _ _⟩⟩
  exact twice_fixed coin bits S _ (rep c.first) (rep c.second)

/-- The masked request is also independent of all replies, even
when a challenge list has the wrong length. -/
theorem maskedRequest_nonadaptive (c : MaskedSessionCoins E S) :
    (maskedRequest coin bits S c).Nonadaptive := by
  have rep (ch : MaskedCoins E S) : (maskedRepetitionRequest coin bits S ch).Nonadaptive := by
    refine ⟨fun _ _ => rfl,fun _ => ?_⟩
    apply (front_fixed coin S ch.plain).bind
    intro _
    apply Nonadaptive.bind
    · unfold Lanes.hiddenRequest
      refine ⟨fun _ _ => rfl,fun _ => ⟨fun _ _ => rfl,fun _ => level_fixed coin bits _ ?_⟩⟩
      exact ⟨fun _ _ => rfl,fun _ => close_fixed coin bits _ (levels_fixed coin bits _ _)⟩
    intro _
    unfold innerRequest
    exact List.foldrRecOn (motive := Nonadaptive) _ _ (by trivial) fun _ tail _ _ =>
      ⟨fun _ _ => rfl,fun _ => tail⟩
  exact twice_fixed coin bits S _ (rep c.first) (rep c.second)
end

/-- The initial cap starts with a mandatory count delimiter. -/
theorem receiveSession_stopped {A E : Type} [Zero E] (codec : Codec E) (bits : Nat) (S : Constraints)
    (db limit : Nat) (c : SessionCoins E S) (a : A) :
    (runAgainst verifier prover (receiveSession codec bits S db limit c) (.done a)).bind Prod.fst = none := by
  simp only [receiveSession,request,Network.twice,Frame.replyChecks,Frame.sessionFrames,List.map_cons]
  unfold Frame.receiveChecked
  apply readFrames_stopped
  rw [Frame.runCheck_eq,(Frame.advances_block limit db).complete [] (by simp)]
  simp [Frame.skipBlock,Frame.read_nil]

/-- Buffer capacity can filter out oversized frames only. The request
may depend on previous replies and the peer may choose arbitrary bits. -/
theorem reply_budget {A : Type} (bits db : Nat) (S : Constraints)
    (req : Endpoint Party Message Bool) (k n : Nat) (le : k ≤ n)
    (p : Endpoint Party Bool A) (ms : List Message) :
    let receive := fun limit => req.readFrames (fun _ f => f)
      ((Frame.replyChecks bits db S).map (Frame.receiveChecked prover limit))
    (runAgainst verifier prover (receive k) p).bind Prod.fst = some ms ↔
      (runAgainst verifier prover (receive n) p).bind Prod.fst = some ms ∧
        ∀ m ∈ ms, m.length ≤ k := by
  let fs := Frame.replyChecks bits db S
  let read := fun limit (f : {f // f ∈ fs}) => Frame.receiveChecked prover limit f.val
  have one : ∀ f m (u v : Endpoint Party Bool A),
      runAgainst verifier prover (read k f) u = some (some m,v) ↔
      runAgainst verifier prover (read n f) u = some (some m,v) ∧ m.length ≤ k := by
    intro f m u v
    let test := fun x => Frame.runCheck (f.val n) (Frame.delivered n x)
    have eq : read k f = receiveUntil prover test k [] := by
      apply receiveUntil_eq
      intro x h
      have fit : x.length ≤ k := by simpa using h
      exact Frame.replyChecks_agree bits db S f.property k n x fit (Nat.le_trans fit le)
    rw [eq]
    simpa only [List.length_nil,Nat.zero_add] using!
      receiveUntil_budget prover verifier test n k le [] m u v
  simpa only [read,fs,List.attach_map_val] using!
    readFrames_filter verifier prover (read k) (read n) (fun m => m.length ≤ k) one req fs.attach p ms

/-- Specializing a field log to the verifier discards every response,
even if its values disagree with the honest execution. -/
theorem frontRequest_log {E : Type} [Zero E] (c : Codec E) (S : Constraints)
    (ch : RepetitionCoins E S) (a : ZerocheckResponse E S) (b : LincheckResponse E S)
    (r : RingSwitchResponse E S) :
    frontRequest c S ch = receiveRuns Linear.prover prover c.encode (.done true)
      (frontLog S a b r ch.zerocheck ch.lincheck ch.ringSwitch) false := by
  rw [← receiveRuns_erase _ _ _ _ (0 : E)]
  unfold frontRequest frontLog zeroLog Linear.transcript Linear.conversation switchLog
  simp only [List.map_append,List.map_flatMap,List.map_map,List.map_ofFn,Function.comp_def,
    Linear.exchange,List.map_cons,List.map_nil,ite_true,Linear.prover,Linear.verifier]
  rfl

/-- The public request agrees with projection as a whole endpoint, for
any field codec, private table and verifier intermediates. -/
theorem frontRequest_projected {F : Type} [Field F] (c : Codec F) (S : Constraints) (z : Table S)
    (nodes : Fin 64 → F) (scale : F) (skip : SkipDomain F) (pinned : Fin 7 → F)
    (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S)
    (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S) :
    frontRequest c S ch = receiveRuns Linear.prover prover c.encode (.done true)
      (frontPlan S z nodes scale skip pinned links ch ve vc fold) false := by
  rw [frontPlan_eq S z nodes scale skip pinned packing links ch ve vc fold]
  exact frontRequest_log _ _ _ _ _ _

end Constructions.FlockTyped.Network

namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds Network

open _root_.Flock (F128 phi8 den6Inv)

/-- Incoming values come from the live peer. The projected table can be
arbitrary. Public widths recover even the original message boundaries. -/
def frontReceiver (S : Constraints) (z : Table S) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) (ve : Evaluations F128 F128 S)
    (vc : Fin S.claims → Claim F128 F128 S) :=
  let log := frontPlan S z (fun j => phi8 j.val) den6Inv circuitSkip pinned (Link.claims S points)
    ch ve vc (Linear.verifierRow S circuitLagrange)
  receivePlan (log.flatMap (Delivery.expand numberCodec.encode))
    (fun ys => .done (some (((frontLengths S).map (· * 128)).splitLengths ys)))

variable (S : Constraints) (z : Table S) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) (ve : Evaluations F128 F128 S)
    (vc : Fin S.claims → Claim F128 F128 S) (limit : Nat) (fit : 128 * 128 ≤ limit)

local notation "front" => frontPhase numberCodec 128 S

include fit in
theorem front_endpoint :
    Phase.requestBits (front).turns ((front).frames limit) ((front).draws (ch.zerocheck,ch.lincheck,ch.ringSwitch)) =
      frontReceiver S z points ch ve vc := by
  unfold frontReceiver
  rw [← bind_pure (Phase.requestBits _ _ _)]
  refine FieldTrace.endpoint numberCodec 128 (by decide) deployed_codecs.long deployed_codecs.back
    (projected_front_trace S z points ch ve vc) limit ?_ ?_ _ _ ?_
  · rw [front_frames,front_tests]
  · intro n hn
    simp [frontLengths,List.mem_replicate] at hn
    omega
  · intro xs h
    rw [← h,List.splitLengths_flatten]
    rfl

private theorem rounds_separated (n w : Nat) (pos : 0 < w) (ts : List Move) :
    Separated (rounds n w ++ ts) false ↔ Separated ts false := by
  induction n with
  | zero => rfl
  | succ n ih => simp [rounds_succ,Separated,show (w == 0) = false by simp [Nat.ne_of_gt pos],ih]

theorem front_separated (S : Constraints) :
    Separated (frontTurns S 128) false := by
  simp only [frontTurns,phase]
  simp [Separated,rounds_separated _ 128 (by decide),rounds_separated _ (7*128) (by decide)]

local notation "pointsFormat" =>
  (Format.vector (Format.vector (Format.number numberCodec 128) (24 + S.blocksLog)) 2)
local notation "cap" => Phase.send (Format.fixedList digestCodec 512)
local notation "links" => Phase.draw (2 * (24 + S.blocksLog) * 128) pointsFormat
local notation "rep" => repetitionPhase numberCodec 128 digestCodec 512 S

private theorem front_fields {r} {log}
    (trace : FieldTrace numberCodec 128 (frontPhase numberCodec 128 S) r
      (ch.zerocheck,ch.lincheck,ch.ringSwitch) (frontLengths S) log) :
    fragment (receiveRuns Linear.prover prover numberCodec.encode (.done true) log false) =
      fragment ((frontPhase numberCodec 128 S).template (ch.zerocheck,ch.lincheck,ch.ringSwitch)) := by
  have ne (x : F128) : numberCodec.encode x ≠ [] := by
    intro eq
    have size := deployed_codecs.long x
    rw [eq] at size
    contradiction
  rw [fragment_receiveRuns _ _ _ ne,fragment]
  refine FieldTrace.request numberCodec 128 (by decide) deployed_codecs.long deployed_codecs.back
    trace (front_separated S) ?_ ?_
  · intro n mem
    simp [frontLengths,List.mem_replicate] at mem
    omega
  · exact Phase.widths _ (front_backs numberCodec 128 deployed_codecs.long deployed_codecs.back False S)
      _ (front_fits ..)

theorem frontRequest_eq :
    fragment (frontRequest numberCodec S ch) = fragment ((frontPhase numberCodec 128 S).template
      (ch.zerocheck,ch.lincheck,ch.ringSwitch)) := by
  exact front_fields S ch (front_trace numberCodec 128 (by decide) deployed_codecs.long
    deployed_codecs.back S _ _ _ _ _ _)

theorem repetition_endpoint (hc : ch.opening.Fit S) :
    fragment (repetitionRequest numberCodec 128 S ch) = fragment ((rep).template ch) := by
  unfold repetitionRequest repetitionPhase
  rw [fragment_bind,frontRequest_eq, Lanes.openingRequest_eq _ _ _ _ hc,Phase.template_via,
    Phase.template_append _ _ _ _ (front_fits ..),fragment_bind]
  rfl

/-- One public request serves both parties. Only the verifier supplies
actual challenge values. The prover uses the same order and lengths. -/
def sessionRequest (c : SessionCoins F128 S) : Endpoint Party Message Bool :=
  Network.request numberCodec 128 S c

private theorem twice_eq {R C O : Type} (p : Phase R C) (owedFormat : Format O)
    (points : LinkPoints F128 S) (a b : C) (ha : p.Fits a) (hb : p.Fits b)
    (q r : Endpoint Party Message Bool)
    (first : fragment q = fragment (p.template a)) (second : fragment r = fragment (p.template b)) :
    fragment (Network.twice numberCodec 128 S points q r) =
      fragment ((twicePhase numberCodec 128 digestCodec 512 S p owedFormat).template
        ((),points,a,b,(),())) := by
  unfold twicePhase
  rw [Phase.template_append cap _ _ _ trivial,
    Phase.template_append links _ _ _ (by rw [Phase.Fits]; trivial),
    Phase.template_append _ _ _ _ ha,Phase.template_append _ _ _ _ hb,
    Phase.template_append (.send owedFormat) _ _ _ trivial]
  change _ = fragment (.recv prover fun _ => .send prover ((pointsFormat).write points) <|
    p.template a >>= fun _ => p.template b >>= fun _ =>
      .recv prover fun _ => .recv prover fun _ => .done true)
  simp only [Network.twice,fragment,fragment_bind,first,second]

theorem sessionRequest_eq (c : SessionCoins F128 S) (hc : c.Fit) :
    fragment (sessionRequest S c) =
      fragment ((sessionPhase numberCodec 128 digestCodec 512 S).template c) := by
  unfold sessionRequest Network.request sessionPhase
  rw [Phase.template_via]
  exact twice_eq S (rep) (Format.queries digestCodec 512) c.points c.first c.second
    ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.first).mpr hc.1)
    ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.second).mpr hc.2)
    _ _ (repetition_endpoint S c.first hc.1) (repetition_endpoint S c.second hc.2)

private theorem innerRequest_eq (c : InnerCoins F128) (batch : c.batch.length = 10)
    (columns : c.columns.length = innerQueries) :
    innerRequest numberCodec 128 c = (innerPhase numberCodec 128 digestCodec 512).template c := by
  obtain ⟨e,bs,b,cs⟩ := c
  obtain ⟨bs,rfl⟩ := exists_ofFn (show bs.length = 10 from batch)
  obtain ⟨cs,rfl⟩ := exists_ofFn (show cs.length = innerQueries from columns)
  simp only [innerRequest,Phase.template,innerPhase,Phase.draws,getD_ofFn,List.length_ofFn,writeVector_eq]
  rfl

private theorem maskedRepetition_endpoint (c : MaskedCoins F128 S) (hc : c.Fit) :
    fragment (maskedRepetitionRequest numberCodec 128 S c) =
      fragment ((maskedRepetitionPhase numberCodec 128 digestCodec 512 S).template c) := by
  unfold maskedRepetitionRequest maskedRepetitionPhase
  erw [Phase.template_via,Phase.template_append (.send (Format.fixed digestCodec 512)) _ _ _ trivial,
    Phase.template_append _ _ _ _ (front_fits ..),
    Phase.template_append _ _ _ _ ((hiddenOpeningPhase_fits numberCodec 128 digestCodec 512 S c.opening).mpr hc.1)]
  change _ = fragment (.recv prover fun _ =>
    (frontPhase numberCodec 128 S).template (c.plain.zerocheck,c.plain.lincheck,c.plain.ringSwitch) >>= fun _ =>
    (hiddenOpeningPhase numberCodec 128 digestCodec 512 S.m).template c.opening >>= fun _ =>
    (innerPhase numberCodec 128 digestCodec 512).template c.inner)
  simp only [fragment,fragment_bind,frontRequest_eq,
    Lanes.hiddenRequest_eq numberCodec 128 digestCodec 512 S c.opening hc.1,
    innerRequest_eq c.inner hc.2.1 hc.2.2]
  rfl

/-- Both modes use the same public request for the cap, link points,
repetitions and openings. Splitting sends into bits preserves refusals. -/
theorem maskedRequest_eq (c : MaskedSessionCoins F128 S) (hc : c.Fit) :
    fragment (maskedRequest numberCodec 128 S c) =
      fragment ((maskedSessionPhase numberCodec 128 digestCodec 512 S).template c) := by
  unfold maskedRequest maskedSessionPhase
  rw [Phase.template_via]
  exact twice_eq S (maskedRepetitionPhase numberCodec 128 digestCodec 512 S)
    (Format.maskedReply numberCodec 128 digestCodec 512) c.points c.first c.second
    ((maskedRepetitionPhase_fits numberCodec 128 digestCodec 512 S c.first).mpr hc.1)
    ((maskedRepetitionPhase_fits numberCodec 128 digestCodec 512 S c.second).mpr hc.2)
    _ _ (maskedRepetition_endpoint S c.first hc.1) (maskedRepetition_endpoint S c.second hc.2)

def projectedSession (limit : Nat) (c : SessionCoins F128 S) :=
  Network.receiveSession numberCodec 128 S 512 limit c

local notation "plain" => sessionPhase numberCodec 128 digestCodec 512 S
local notation "masked" => maskedSessionPhase numberCodec 128 digestCodec 512 S

theorem session_endpoint (c : SessionCoins F128 S) (hc : c.Fit) :
    Phase.requestBits (plain).turns ((plain).frames limit) ((plain).draws c) = projectedSession S limit c := by
  have eq := sessionRequest_eq S c hc
  unfold sessionRequest at eq
  rw [session_frames,session_tests,projectedSession,Network.receiveSession,← readFrames_fragment,eq,readFrames_fragment]
  rfl

/-- The verifier reads exactly the frames derived from the masked reply
format, using the same public request that drives the masked prover. -/
def projectedMaskedSession (limit : Nat) (c : MaskedSessionCoins F128 S) :=
  (maskedRequest numberCodec 128 S c).readFrames (fun _ reader => reader)
    ((maskedFraming S).tests.map (Frame.receiveChecked prover limit))

theorem masked_session_endpoint (c : MaskedSessionCoins F128 S) (hc : c.Fit) :
    Phase.requestBits (masked).turns ((masked).frames limit) ((masked).draws c) = projectedMaskedSession S limit c := by
  rw [masked_session_frames,projectedMaskedSession,← readFrames_fragment,maskedRequest_eq S c hc,readFrames_fragment]
  rfl

end Constructions.FlockTyped.Deployed
