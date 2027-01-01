module

public import Proofs.Constructions.FlockTyped.WireMaskedReplay
public import Proofs.Constructions.FlockTyped.ZkSimulation
public import Proofs.Constructions.FlockTyped.DeployedCodecs
public import Proofs.Constructions.FlockTyped.MaskedStatementClosed

/-! Completeness and the verifier’s view for the masked message experiment. -/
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

/-- Sixteen blocks give the 1024 mask words used in the rank bound. -/
theorem masked_complete (large : 25 ≤ least) (small : least ≤ 35) (blocks : blockLog C s + 4 ≤ least)
    (tapes : List (MaskedTape F128 shape)) (held : ∀ t ∈ tapes, t.Holds 1536) :
    let draws := maskedUniformDraws everyNumber tapes
    Complete (Statement := Unit) (fun _ a => Relation D RowOp.eval commit s.toCircuitStatement a)
      (fun _ a t => maskedHonestProver numberCodec 128 digestCodec 512 D commit setup (encode C · least)
        (maskSlot C) lagrange skip pinned packing omega Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
        1536 innerPoint low s a t) id
      (fun σ c _ => verdictRun (maskedSessionTurns shape 128) (verifyMaskedMessages setup s) σ
        (maskedSessionDraws numberCodec 128 c))
      (fun _ v => v = some [true]) (fun _ _ E => hits draws E ≤ draws.length / 2 ^ 122 +
        4 * (shape).m * draws.length / 2 ^ 128) := by
  dsimp only
  simp only [masked_messages_decision]
  have fits := (mask_le C s).trans (Nat.pow_le_pow_right (by decide : 0 < 2)
    (show blockLog C s ≤ 35 by omega))
  have many : 1024 ≤ ((maskSlot C s).words shape).length := by
    have words : 2 ^ (maskSlot C s).log / 128 = 2 ^ ((maskSlot C s).log - 7) := by
      change 2 ^ (13 : ℕ) / 128 = (2 ^ (13 - 7 : ℕ) : ℕ)
      decide
    rw [words_length, words]
    exact (mask_capacity_iff C s least 4 (by decide)).mpr blocks
  have h :=
    masked_conversation_statement_complete_closed numberCodec 128 digestCodec 512 C s omega sizedNode sizedLeaf
    1536 low deployed_codecs least large small fits many Flock.Zk.PAD_C sizedTau innerPoint tapes held
  dsimp only [MaskedConversationCompleteness, maskedVerdictAt] at h
  exact h

open Game
open scoped ENNReal

/-- The verifier knows its challenges, sees each delivery and may run the
decision procedure on the completed exchange. Silence leaves no verdict. -/
def maskedView (t : FitCoins (E := F128) shape × List (Party × Message)) :=
  let ts := maskedSessionTurns shape 128
  let sides := split ts (t.2.map Prod.snd)
  (t, if t.2.length = ts.length then some (verifyMaskedMessages setup s sides.2.flatten sides.1) else none)

/-- The same simulator serves every related opening. Including the result
of the executable verifier adds no statistical error. Challenges are drawn
up front. No efficiency bound on the simulator is asserted here. -/
theorem masked_view_simulation {δ : ℝ≥0∞} (hide : LeafHides sizedLeaf 1536 δ)
    (cov : Covered D commit setup (maskSlot C) s)
    (draws : PMF (FitCoins (E := F128) shape)) (refs : List (FitCoins (E := F128) shape))
    (a : Opening D (Blind := Bits blindBits)) (rel : Relation D RowOp.eval commit s.toCircuitStatement a) :
    let sl := maskSlot C s
    let tapes := PMF.uniformOfFintype (Window F128 shape sl 1536)
    let log := maskedLog numberCodec 128 digestCodec 512 D commit setup (encode C · least)
      (maskSlot C) lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low s a
    let sim := simulated lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C sizedNode sizedLeaf sizedTau
      1536 innerPoint low D commit setup (maskSlot C) s
    let repair := trySuffixes numberCodec 128 deployed_codecs.long deployed_codecs.back pinned packing sl refs
    StatClose (2 * (2 ^ 40 + 2 * 2 ^ 13 : ℕ) * δ + draws.toOuterMeasure {c | (repair c).1.stops packing pinned sl})
      ((draws.bind fun c => (tapes.map (log c)).map (Prod.mk c)).map (maskedView C s least))
      ((draws.bind fun c => ((sim ((),repair c)).map
        (renderTranscript numberCodec 128 digestCodec 512 pinned packing sl c.1)).map (Prod.mk c)).map
          (maskedView C s least)) := by
  exact (masked_transcript_simulation sizedNode sizedLeaf sizedTau 1536 low C least hide s cov
    numberCodec 128 digestCodec 512 deployed_codecs draws refs a rel).map _
end Constructions.FlockTyped.Deployed
