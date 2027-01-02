module

public import Proofs.Constructions.SplitLengths
public import Proofs.Constructions.FlockTyped.OpeningEndpoint
public import Proofs.Constructions.FlockTyped.RequestLayout
public import Proofs.Constructions.FlockTyped.DrawsBack
public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.DeployedFrontPlan

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Network
open Verity Endpoint Rounds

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

private theorem request_count (ts : List Move) (ds : List Message)
    (count : ds.length = drawCount ts) : (Phase.request ts ds).inputCount [] = sendCount ts := by
  induction ts generalizing ds with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | send => rw [Phase.request,inputCount,sendCount_send,ih ds count]
    | draw w =>
      rw [drawCount_draw] at count
      cases ds with
      | nil => simp at count
      | cons d ds => rw [Phase.request,inputCount,sendCount_draw,ih ds (Nat.succ.inj count)]

theorem maskedRepetition_inputCount (c : MaskedCoins F128 S) (hc : c.Fit) :
    (maskedRepetitionRequest numberCodec 128 S c).inputCount [] = sendCount (maskedRepetitionTurns S 128) := by
  let p := maskedRepetitionPhase numberCodec 128 digestCodec 512 S
  have fit := (maskedRepetitionPhase_fits numberCodec 128 digestCodec 512 S c).mpr hc
  rw [← inputCount_fragment,maskedRepetition_endpoint S c hc,inputCount_fragment,Phase.template,
    request_count _ _ (p.length_draws c fit)]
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

/-- The initial cap starts with a mandatory count delimiter. -/
theorem projectedSession_stopped {A : Type} (limit : Nat) (c : SessionCoins F128 S) (a : A) :
    (runAgainst verifier prover (projectedSession S limit c) (.done a)).bind Prod.fst = none := by
  apply readFrames_stopped
  rw [Frame.runCheck_eq,capChecks.correct limit [] (by simp),Format.suffix_digestBlock.decode]
  simp [Frame.skipBlock,Frame.read_nil]

local notation "plain" => sessionPhase numberCodec 128 digestCodec 512 S
local notation "masked" => maskedSessionPhase numberCodec 128 digestCodec 512 S

theorem session_endpoint (c : SessionCoins F128 S) (hc : c.Fit) :
    Phase.requestBits (plain).turns ((plain).frames limit) ((plain).draws c) = projectedSession S limit c := by
  have eq := sessionRequest_eq S c hc
  rw [session_frames,projectedSession,← readFrames_fragment,eq,readFrames_fragment]
  rfl

/-- The verifier reads exactly the frames derived from the masked reply
format, using the same public request that drives the masked prover. -/
theorem masked_session_endpoint (c : MaskedSessionCoins F128 S) (hc : c.Fit) :
    Phase.requestBits (masked).turns ((masked).frames limit) ((masked).draws c) = projectedMaskedSession S limit c := by
  rw [masked_session_frames,projectedMaskedSession,← readFrames_fragment,maskedRequest_eq S c hc,readFrames_fragment]
  rfl

end Constructions.FlockTyped.Deployed
