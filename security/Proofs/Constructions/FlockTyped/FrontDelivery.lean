module

public import Proofs.Constructions.FlockTyped.ZerocheckPhase
public import Proofs.Constructions.FlockTyped.ZeroDelivery
public import Proofs.Constructions.FlockTyped.LincheckProgram
public import Proofs.Constructions.FlockTyped.SwitchDelivery
public import Proofs.Constructions.FlockTyped.FieldBits
public import Proofs.Constructions.FlockTyped.FrontOrder

/-! The sparse row inputs to the projected program are exactly the
indicator tables of the two matrix products and of the witness. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Zerocheck
open Arithmetic Linear
variable {F : Type} [Field F] (S : Constraints) (z : Table S)

theorem trace_eq :
    traceBits (E := F) S z = matrices (S.m-6)
      (ones (bit (S := S) fun o => apply S.A (z o)))
      (ones (bit (S := S) fun o => apply S.B (z o))) (ones (bit z)) := by
  have h (rows : Fin (2^S.kLog) → List (Fin (2^S.kLog))) :
      (fun o i => rowParity (rows i) (z o)) =
      fun o => apply (fun i j => rowBit (rows i) j) (z o) := by
    funext o i
    exact rowParity_eq rows (z o) i
  unfold traceBits
  dsimp only
  rw [h S.rowsA,h S.rowsB]
  rfl

theorem zerocheck_plan (pinned : Fin 7 → F) (ch : ZerocheckCoins F S)
    (nodes : Fin 64 → F) (scale : F) (skip : SkipDomain F) :
    let samples := prepare nodes scale skip S z
    (session (S.m-6)).deliveryPlan some eval (fun _ => false) (source _) (target _)
      (inputsFor nodes scale skip pinned S z ch (fun (i,j) => samples[i] j)) =
      Network.zeroLog S (zerocheck (weights nodes scale 1) skip pinned S z ch).2 ch := by
  rw [zerocheck_eq]
  exact zero_plan S pinned ch nodes scale skip z _ _ _ (trace_eq S z)

end Constructions.FlockTyped.Zerocheck

namespace Constructions.FlockTyped.Network
open Verity Arithmetic Linear
variable {F : Type} [Field F] (S : Constraints) (z : Table S)
  (nodes : Fin 64 → F) (scale : F) (skip : SkipDomain F) (pinned : Fin 7 → F)
  (packing : Packing F) (links : Fin (2 * S.regions.length) → Claim F F S)

/-- Feed the honest prover's intermediate values to the next phase.
The verifier's local evaluations, claims and row fold may differ. -/
def frontPlan (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S) :=
  let l := weights nodes scale 1
  let pe := (zerocheck l skip pinned S z ch.zerocheck).1
  let ab := (lincheck l S z pe ch.lincheck).1
  let pc := gather ab (pe.cClaim l) links
  let samples := Zerocheck.prepare nodes scale skip S z
  let zero := (Zerocheck.session (S.m-6)).deliveryPlan some eval (fun _ => false)
    (Zerocheck.source _) (Zerocheck.target _)
    (Zerocheck.inputsFor nodes scale skip pinned S z ch.zerocheck (fun (i,j) => samples[i] j))
  let linear := phasePlan _ (prepareTables S) (interpolate 64)
    (inputsFor nodes scale S ve z ch.lincheck (tabulate nodes scale S pe ve ch.lincheck fold))
  let switch := (Switch.exchange S.claims (2^(S.m-7))).deliveryPlan some eval (fun _ => false)
    (Switch.source _ _) (Switch.target _) (Switch.inputs S z pc vc ch.ringSwitch)
  zero ++ (linear ++ switch)

/-- The arithmetic programs determine the entire field log, before
choosing any bit encoding or framing convention. -/
theorem frontPlan_eq (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S) :
    let response := (honestFront (weights nodes scale 1) skip pinned packing S z links ch).2
    frontPlan S z nodes scale skip pinned links ch ve vc fold =
      frontLog S response.1 response.2.1 response.2.2 ch.zerocheck ch.lincheck ch.ringSwitch := by
  let l := weights nodes scale 1
  let pe := (zerocheck l skip pinned S z ch.zerocheck).1
  let ab := (lincheck l S z pe ch.lincheck).1
  let pc := gather ab (pe.cClaim l) links
  have hz := Zerocheck.zerocheck_plan S z pinned ch.zerocheck nodes scale skip
  have hl := checked_trace nodes scale S pe ve z ch.lincheck fold mul_zero mul_one
  have hs := Switch.switch_plan packing S z pc vc ch.ringSwitch mul_zero mul_one
  unfold frontPlan
  dsimp only at hz hl ⊢
  rw [hz,hl,hs]
  rfl

/-- Reading the three projected delivery plans recovers the typed front.
Only completed fields enter a reply. This assertion is about message
boundaries and contents. It makes no claim about the verifier's decision. -/
theorem frontPlan_trace (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S)
    (c : Codec F) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x) :
    let front := frontPhase c bits S
    let response := (honestFront (weights nodes scale 1) skip pinned packing S z links ch).2
    FieldTrace c bits front response (ch.zerocheck,ch.lincheck,ch.ringSwitch) (frontLengths S)
      (frontPlan S z nodes scale skip pinned links ch ve vc fold) := by
  rw [frontPlan_eq S z nodes scale skip pinned packing links ch ve vc fold]
  exact front_trace c bits pos width back S _ _ _ _ _ _

/-- The executable stream reader needs only the projected prover
fields. The intervening challenges need not delimit the messages. -/
theorem frontPlan_readStream (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S)
    (c : Codec F) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x)
    (rest : Rounds.Message) :
    let log := frontPlan S z nodes scale skip pinned links ch ve vc fold
    let stream := log.flatMap fun e => if e.src == Linear.prover then c.encode e.value else []
    let response := (honestFront (weights nodes scale 1) skip pinned packing S z links ch).2
    (frontPhase c bits S).readStream (stream ++ rest) = if rest = [] then some response else none := by
  have trace := frontPlan_trace S z nodes scale skip pinned packing links ch ve vc fold c bits pos width back
  dsimp only
  rw [FieldTrace.stream c bits pos width back trace]
  exact Phase.readStream_eq _ (front_backs c bits width back True S) _ (front_shaped c bits _) rest

theorem frontPlan_framed (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S)
    (c : Codec F) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x) :
    let front := frontPhase c bits S
    let response := (honestFront (weights nodes scale 1) skip pinned packing S z links ch).2
    Framed Linear.prover front.turns (front.messages response)
      (front.draws (ch.zerocheck,ch.lincheck,ch.ringSwitch))
      (List.flatMap (unpack c bits)) (readFields (pack c) (frontLengths S))
      (frontPlan S z nodes scale skip pinned links ch ve vc fold) := by
  exact FieldTrace.framed c bits pos width back
    (frontPlan_trace S z nodes scale skip pinned packing links ch ve vc fold c bits pos width back)

/-- The same reader boundaries at bit granularity, calculated solely from
the public constraints and the field width. -/
theorem frontPlan_bits (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S)
    (c : Codec F) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x) :
    let front := frontPhase c bits S
    let response := (honestFront (weights nodes scale 1) skip pinned packing S z links ch).2
    Framed Linear.prover front.turns (front.messages response)
      (front.draws (ch.zerocheck,ch.lincheck,ch.ringSwitch))
      (List.flatMap id) (readFields id ((frontLengths S).map (· * bits)))
      ((frontPlan S z nodes scale skip pinned links ch ve vc fold).flatMap (Endpoint.Delivery.expand c.encode)) := by
  exact FieldTrace.bits_framed c bits pos width back
    (frontPlan_trace S z nodes scale skip pinned packing links ch ve vc fold c bits pos width back)

include packing in
/-- For fixed public constraints and challenges, neither the witness nor
the local arithmetic affects which bits cross when. Prover payloads
themselves are deliberately excluded from this claim. -/
theorem frontPlan_public (ch : RepetitionCoins F S) (ve : Evaluations F F S)
    (vc : Fin S.claims → Claim F F S) (fold : RowFold F S)
    (c : Codec F) (bits : Nat) (pos : 0 < bits)
    (width : ∀ x, (c.encode x).length = bits) (back : ∀ x, c.decode (c.encode x) = some x) :
    let front := frontPhase c bits S
    ((frontPlan S z nodes scale skip pinned links ch ve vc fold).flatMap
      (Endpoint.Delivery.expand c.encode)).map eraseReply =
      packets Linear.prover Linear.verifier id id front.turns
        ((frontLengths S).map fun n => List.replicate (n * bits) false)
        (front.draws (ch.zerocheck,ch.lincheck,ch.ringSwitch)) := by
  exact FieldTrace.publicPlan c bits pos width back
    (frontPlan_trace S z nodes scale skip pinned packing links ch ve vc fold c bits pos width back)

end Constructions.FlockTyped.Network
