module

public import Mathlib.Data.List.SplitLengths
public import Proofs.Constructions.FlockTyped.OpeningEndpoint
public import Proofs.Constructions.FlockTyped.DrawsBack
public import Proofs.Constructions.FlockTyped.FixedPlan
public import Proofs.Constructions.FlockTyped.DeployedFrontPlan

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Endpoint Rounds Network

theorem front_tests (S : Constraints) :
    (frontChecks S).tests = (frontLengths S).map fun n => Frame.checkWidth (n * 128) := by
  let row := Frame.checkWidth (128*128)
  let pair := Frame.checkWidth (2*128)
  change (row :: ((List.replicate (S.m-6) [pair]).flatten ++ [pair])) ++
    (((List.replicate (S.kLog-6) [pair]).flatten ++ [Frame.checkWidth (64*128)]) ++
    ((List.replicate S.claims [row]).flatten ++ [])) = _
  simp [frontLengths,pair,row]

open _root_.Flock (F128 phi8 den6Inv)

private theorem split_flatten (ms : List Message) :
    (ms.map List.length).splitLengths ms.flatten = ms := by
  induction ms with
  | nil => rfl
  | cons m ms ih => simp [ih]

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

include fit in
theorem front_endpoint :
    (frontChecks S).endpoint limit (ch.zerocheck,ch.lincheck,ch.ringSwitch) =
      frontReceiver S z points ch ve vc := by
  unfold frontReceiver
  rw [← bind_pure ((frontChecks S).endpoint _ _)]
  refine FieldTrace.endpoint numberCodec 128 (by decide) deployed_codecs.long deployed_codecs.back
    (projected_front_trace S z points ch ve vc) (frontChecks S) (front_tests S) limit ?_ _ _ ?_
  · intro n hn
    simp [frontLengths,List.mem_replicate] at hn
    omega
  · intro xs h
    rw [← h,split_flatten]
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
local notation "owed" => Phase.send (Format.queries digestCodec 512)
local notation "links" => Phase.draw (2 * (24 + S.blocksLog) * 128) pointsFormat
local notation "rep" => repetitionPhase numberCodec 128 digestCodec 512 S

/-- Specialize the projected field logs to the verifier. Incoming values
are discarded, so zero fields suffice. No witness tables or intermediate
prover evaluations are needed to construct the request. -/
def frontRequest (S : Constraints) (ch : RepetitionCoins F128 S) :=
  let log := frontLog S ⟨fun _ => 0,fun _ => 0,fun _ => (0,0),0,0⟩
    ⟨fun _ => (0,0),fun _ => 0⟩ ⟨fun _ _ => 0⟩ ch.zerocheck ch.lincheck ch.ringSwitch
  receiveRuns Linear.prover prover numberCodec.encode (.done true) log false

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
    fragment (frontRequest S ch) = fragment ((frontPhase numberCodec 128 S).template
      (ch.zerocheck,ch.lincheck,ch.ringSwitch)) := by
  exact front_fields S ch (front_trace numberCodec 128 (by decide) deployed_codecs.long
    deployed_codecs.back S _ _ _ _ _ _)

/-- Equality with projection holds before choosing frame readers, a peer
or a stopping rule. It retains each challenge bit and each receive. -/
theorem frontRequest_projected :
    let log := frontPlan S z (fun j => phi8 j.val) den6Inv circuitSkip pinned
      (Link.claims S points) ch ve vc (Linear.verifierRow S circuitLagrange)
    fragment (frontRequest S ch) =
      fragment (receiveRuns Linear.prover prover numberCodec.encode (.done true) log false) :=
  (frontRequest_eq S ch).trans (front_fields S ch (projected_front_trace S z points ch ve vc)).symm

def repetitionRequest (S : Constraints) (ch : RepetitionCoins F128 S) :=
  frontRequest S ch >>= fun _ => Lanes.openingRequest numberCodec 128 ch.opening

theorem repetition_endpoint (hc : ch.opening.Fit S) :
    fragment (repetitionRequest S ch) = fragment ((rep).template ch) := by
  unfold repetitionRequest repetitionPhase
  rw [fragment_bind,frontRequest_eq, Lanes.openingRequest_eq _ _ _ _ hc,Phase.template_via,
    Phase.template_append _ _ _ _ (front_fits ..),fragment_bind]
  rfl

/-- One public request serves both parties. Only the verifier supplies
actual challenge values. The prover uses the same order and lengths. -/
def sessionRequest (c : SessionCoins F128 S) : Endpoint Party Message Bool :=
  .recv prover fun _ => .send prover ((pointsFormat).write c.points) <|
    repetitionRequest S c.first >>= fun _ =>
    repetitionRequest S c.second >>= fun _ =>
    .recv prover fun _ => .recv prover fun _ => .done true

theorem sessionRequest_eq (c : SessionCoins F128 S) (hc : c.Fit) :
    fragment (sessionRequest S c) =
      fragment ((sessionPhase numberCodec 128 digestCodec 512 S).template c) := by
  unfold sessionPhase twicePhase
  rw [Phase.template_via,Phase.template_append cap _ _ _ trivial,
    Phase.template_append links _ _ _ (by rw [Phase.Fits]; trivial),
    Phase.template_append _ _ _ _ ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.first).mpr hc.1),
    Phase.template_append _ _ _ _ ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.second).mpr hc.2),
    Phase.template_append owed _ _ _ trivial]
  change _ = fragment (.recv prover fun _ => .send prover ((pointsFormat).write c.points) <|
    (rep).template c.first >>= fun _ => (rep).template c.second >>= fun _ =>
      .recv prover fun _ => .recv prover fun _ => .done true)
  simp only [sessionRequest,fragment,fragment_bind,repetition_endpoint S c.first hc.1,
    repetition_endpoint S c.second hc.2]

def projectedSession (limit : Nat) (c : SessionCoins F128 S) :=
  (sessionRequest S c).readFrames (fun _ reader => reader)
    ((sessionChecks S).tests.map (Phase.receiveChecked limit))

theorem session_endpoint (c : SessionCoins F128 S) (hc : c.Fit) :
    (sessionChecks S).endpoint limit c = projectedSession S limit c := by
  rw [projectedSession,← readFrames_fragment,sessionRequest_eq S c hc,readFrames_fragment]
  rfl

end Constructions.FlockTyped.Deployed
