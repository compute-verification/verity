module

public import Proofs.Constructions.FlockTyped.Live
public import Proofs.Constructions.FlockTyped.FieldDelivery

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security Endpoint Rounds Rounds.Execution Common
open _root_.Flock (F128)
variable {D : CircuitDescription RowOp} {blindBits width : ℕ}
  {commit : Commitment (Bits blindBits) width} (C : CommitmentCircuit commit)
  (s : DecidedStatement D commit) (least : Nat)
  {L V : Type} [DecidableEq L] {A : L → Type} {p : L}
  {inputs : List Message → List V} {read : Nat → List (L × V) → Option Message}

local notation "shape" => constraints C s least
local notation "turns" => sessionTurns shape 128
local notation "setup" => (constraints C · least)

/-- The executable log check on an endpoint agrees with the mathematical
check on its parsed reply. A missing or unreadable reply cannot pass. -/
theorem delivery_iff (c : SessionCoins F128 shape) (fit : c.Fit)
    {peer : Endpoint L V (A p)} {result}
    (run : Network.Records (A := A) p turns inputs read (readSession numberCodec 128 digestCodec 512 shape)
      peer (sessionDraws numberCodec 128 c) result) :
    passes C s least (recorded C s least (Network.asProver turns peer inputs read) c).2 ↔
      result.any fun r =>
        flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s r c := by
  rw [recorded_iff C s least _ c fit, response, run.replay]

/-- At a completed bit exchange, the verifier checks exactly the parsed
messages. Their contents are arbitrary, including malformed encodings.
The lengths must match the reader fixed for the endpoint. -/
theorem delivery_bits_iff (c : SessionCoins F128 shape) (fit : c.Fit)
    {v : L} (ne : p ≠ v) {sizes : List Nat} {ms : List Message}
    {net rest : ∀ l, Endpoint L Bool (A l)} {senders : List L} {allow : Delivery L Bool → Bool}
    (lengths : ms.map List.length = sizes) (count : ms.length = sendCount turns)
    (ran : executePrefix net senders allow =
      (Network.packets p v id id turns ms (sessionDraws numberCodec 128 c), rest)) :
    passes C s least (recorded C s least (Network.asProver turns (net p) (List.flatMap id)
      (Network.readFields id sizes)) c).2 ↔
      ((readSession numberCodec 128 digestCodec 512 shape).all ms).any fun r =>
        flock D commit setup lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low s r c := by
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape c fit
  exact delivery_iff C s least c fit (Network.Records.bits p v ne sizes lengths ran count
    (by rw [← List.length_map (f := List.length), widths, length_drawWidths]) (widths_at widths) _)

/-- The prover cannot finish this reply with the challenges already received. -/
theorem delivery_missing (c : SessionCoins F128 shape) (fit : c.Fit)
    {net rest : ∀ l, Endpoint L V (A l)} {senders : List L} {allow : Delivery L V → Bool}
    {log : List (Delivery L V)} {pre post : List Move} {ms : List Message}
    (turn : turns = pre ++ .send :: post)
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Network.Framed p pre ms (sessionDraws numberCodec 128 c) inputs read log)
    (hm : ms.length = sendCount pre)
    (seen : receivedBy p log = inputs ((sessionDraws numberCodec 128 c).take (drawCount pre)))
    (missing : read (sendCount pre) (sentBy p log ++ repliesTo (rest p) []) = none) :
    ¬ passes C s least (recorded C s least (Network.asProver turns (net p) inputs read) c).2 := by
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape c fit
  have hd : drawCount pre ≤ (sessionDraws numberCodec 128 c).length := by
    rw [← List.length_map (f := List.length), widths, length_drawWidths, turn, drawCount_append]
    omega
  have run : Network.Records (A := A) p turns inputs read (readSession numberCodec 128 digestCodec 512 shape)
      (net p) (sessionDraws numberCodec 128 c) none := by
    refine ⟨net, rest, senders, allow, log, ms, pre, rfl, ran, frame, hm, ?_,
      .inr ⟨post, turn, hd, seen, missing, rfl⟩⟩
    intro a b w h
    apply widths_at widths a (b ++ .send :: post) w
    simp [turn, h]
  rw [delivery_iff C s least c fit run]
  simp

/-- A missing reply is conclusive when the prover has no outstanding
send. This test uses only the local transcript and the initial endpoint. -/
theorem delivery_refused [DecidableEq V] (c : SessionCoins F128 shape) (fit : c.Fit)
    {net rest : ∀ l, Endpoint L V (A l)} {senders : List L} {allow : Delivery L V → Bool}
    {log : List (Delivery L V)} {pre post : List Move} {ms : List Message}
    (turn : turns = pre ++ .send :: post)
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Network.Framed p pre ms (sessionDraws numberCodec 128 c) inputs read log)
    (hm : ms.length = sendCount pre)
    (seen : receivedBy p log = inputs ((sessionDraws numberCodec 128 c).take (drawCount pre)))
    (idle : ∀ b v, next? p (net p) (traffic p log) ≠ some (.send b v))
    (missing : read (sendCount pre) (sentBy p log) = none) :
    ¬ passes C s least (recorded C s least (Network.asProver turns (net p) inputs read) c).2 := by
  apply delivery_missing C s least c fit turn ran frame hm seen
  have done := (repliesTo_eq_sentBy_iff ran p).mpr idle
  have suffix := repliesTo_prefix ran p []
  rw [List.append_nil, done] at suffix
  rwa [← suffix]

/-- A cut may occur anywhere inside a reply. Count the bits already
delivered and those still available without another challenge. -/
theorem delivery_short (c : SessionCoins F128 shape) (fit : c.Fit)
    {net rest : ∀ l, Endpoint L Bool (A l)} {senders : List L} {allow : Delivery L Bool → Bool}
    {log : List (Delivery L Bool)} {pre post : List Move} {ms : List Message}
    {sizes tail : List Nat} {n : Nat}
    (count : sizes.length = sendCount pre)
    (turn : turns = pre ++ .send :: post)
    (ran : executePrefix net senders allow = (log,rest))
    (frame : Network.Framed p pre ms (sessionDraws numberCodec 128 c) (List.flatMap id)
      (Network.readFields id (sizes ++ n :: tail)) log)
    (hm : ms.length = sendCount pre)
    (seen : receivedBy p log = List.flatMap id ((sessionDraws numberCodec 128 c).take (drawCount pre)))
    (short : (sentBy p log).length + (repliesTo (rest p) []).length - sizes.sum < n) :
    ¬ passes C s least (recorded C s least (Network.asProver turns (net p) (List.flatMap id)
      (Network.readFields id (sizes ++ n :: tail))) c).2 := by
  apply delivery_missing C s least c fit turn ran frame hm seen
  rwa [← count, Network.readFields_missing, List.length_append]

end Constructions.FlockTyped.Deployed
