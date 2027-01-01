module

public import Proofs.Constructions.FlockTyped.Live
public import Proofs.Constructions.FlockTyped.Network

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
  have done := (repliesTo_eq_sentBy_iff ran p).mpr idle
  have suffix := repliesTo_prefix ran p []
  rw [List.append_nil, done] at suffix
  have widths := sessionDraws_widths numberCodec 128 deployed_codecs.long deployed_codecs.back shape c fit
  have hd : drawCount pre ≤ (sessionDraws numberCodec 128 c).length := by
    rw [← List.length_map (f := List.length), widths, length_drawWidths, turn, drawCount_append]
    omega
  have run : Network.Records (A := A) p turns inputs read (readSession numberCodec 128 digestCodec 512 shape)
      (net p) (sessionDraws numberCodec 128 c) none := by
    refine ⟨net, rest, senders, allow, log, ms, pre, rfl, ran, frame, hm, ?_,
      .inr ⟨post, turn, hd, seen, by rwa [← suffix], rfl⟩⟩
    intro a b w h
    apply widths_at widths a (b ++ .send :: post) w
    simp [turn, h]
  rw [delivery_iff C s least c fit run]
  simp

end Constructions.FlockTyped.Deployed
