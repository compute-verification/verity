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

/-- The compiler can use public zero inputs for projection. Neither a
witness nor the prover's anticipated responses are parameters. -/
def projectedRepetition (S : Constraints) (limit : Nat) (points : LinkPoints F128 S)
    (ch : RepetitionCoins F128 S) :=
  appendFrames (frontReceiver S (fun _ _ => false) points ch
    ⟨0,fun _ => 0,fun _ => 0,0,0,0⟩ (fun _ => ⟨0,fun _ => 0,fun _ => 0⟩))
    (projectedOpening S limit ch.opening)

include fit in
theorem repetition_endpoint (hc : ch.opening.Fit S) :
    (repetitionPhase numberCodec 128 digestCodec 512 S).receiver limit ch =
      projectedRepetition S limit points ch := by
  unfold repetitionPhase projectedRepetition
  rw [projectedOpening_eq _ _ _ hc,Phase.receiver_via,Phase.receiver_append _ _ _ _ _ (front_fits ..),
    ← front_endpoint _ _ _ _ _ _ limit fit,(frontChecks S).endpoint_eq,(openingChecks S.m).endpoint_eq]
  rfl

local notation "cap" => Phase.send (Format.fixedList digestCodec 512)
local notation "owed" => Phase.send (Format.queries digestCodec 512)
local notation "pointsFormat" =>
  (Format.vector (Format.vector (Format.number numberCodec 128) (24 + S.blocksLog)) 2)
local notation "links" => Phase.draw (2 * (24 + S.blocksLog) * 128) pointsFormat

/-- A single incoming message. The format supplies only its framing test. -/
def receiveOne {R : Type} {f : Format R} (limit : Nat) (test : Phase.Checks (.send f)) :
    Endpoint Party Bool (Option (List Message)) :=
  let ask : Endpoint Party Message Bool := .recv prover fun _ => .done true
  ask.readFrames (fun _ reader => reader) (test.tests.map (Phase.receiveChecked limit))

def projectedSession (limit : Nat) (c : SessionCoins F128 S) :=
  let openings := receiveOne limit queryChecks
  appendFrames (receiveOne limit capChecks) <|
    appendFrames (sendAll prover ((pointsFormat).write c.points) >>= fun _ => .done (some [])) <|
    appendFrames (projectedRepetition S limit c.points c.first) <|
    appendFrames (projectedRepetition S limit c.points c.second) <|
    appendFrames openings openings

include fit in
theorem session_endpoint (c : SessionCoins F128 S) (hc : c.Fit) :
    (sessionChecks S).endpoint limit c = projectedSession S limit c := by
  rw [Phase.Checks.endpoint_eq]
  change (sessionPhase numberCodec 128 digestCodec 512 S).receiver limit c = _
  unfold sessionPhase twicePhase
  rw [Phase.receiver_via]
  rw [Phase.receiver_append cap _ _ _ _ trivial,Phase.receiver_append links _ _ c.points _ (by rw [Phase.Fits]; trivial),
    Phase.receiver_append _ _ _ _ _ ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.first).mpr hc.1),
    Phase.receiver_append _ _ _ _ _ ((repetitionPhase_fits numberCodec 128 digestCodec 512 S c.second).mpr hc.2),
    Phase.receiver_append owed _ _ _ _ trivial,
    repetition_endpoint S c.points c.first limit fit hc.1,repetition_endpoint S c.points c.second limit fit hc.2]
  unfold projectedSession
  unfold Phase.receiver
  rw [← capChecks.endpoint_eq,← queryChecks.endpoint_eq]
  rfl

end Constructions.FlockTyped.Deployed
