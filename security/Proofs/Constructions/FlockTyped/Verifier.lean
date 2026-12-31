module

public import constructions.FlockTyped.Frame
public import constructions.FlockTyped.PlainSession
public import constructions.FlockTyped.RingSwitchTables
public import Proofs.Constructions.FlockTyped.MessageCodecs
public import Proofs.Constructions.FlockTyped.MaskedParameters
public import Proofs.Constructions.FlockTyped.Parameters

/-! Whole-message verifiers at the deployed field and digest widths.
The same entry points serve live replay and the agreement theorems. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped.Deployed
open Verity Verity.Security
open _root_.Flock (F128)

local instance : Zero F128 := ⟨F128.zero⟩

variable {Op : Nat → Type} {Blind : Type} {width : Nat} {D : CircuitDescription Op}
  {commit : Commitment Blind width} (constraints : DecidedStatement D commit → Constraints)
  (s : DecidedStatement D commit)

def verifyPlain (check : CheckPath (ByteDigest 64) := nativePath) :=
  let S := constraints s
  decideBy (readSessionCoins numberCodec 128 S)
    (sessionPhase numberCodec 128 digestCodec 512 S (Frame.whole digestCodec 512)).reply fun m c =>
      (Plain.replay lagrange skip pinned packing omega sizedNode sizedLeaf 1536 low
        S m c (schedule S.m) check).getD false

def verifyMasked (check : CheckPath (ByteDigest 64) := nativePath)
    (tau : Word → List Bool → ByteDigest 64 := sizedTau) :=
  let S := constraints s
  decideBy (readMaskedSessionCoins numberCodec 128 S)
    (maskedSessionPhase numberCodec 128 digestCodec 512 S (Frame.whole digestCodec 512)).reply fun m c =>
      maskedFlock D commit constraints lagrange skip pinned packing omega _root_.Flock.Zk.PAD_C
        sizedNode sizedLeaf tau 1536 innerPoint low s m c check
        (tableParts packing S (foldedRow lagrange S))

end Constructions.FlockTyped.Deployed
