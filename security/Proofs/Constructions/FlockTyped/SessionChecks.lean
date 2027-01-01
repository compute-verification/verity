module

public import Proofs.Constructions.FlockTyped.PhaseChecks

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Circuit Rounds
open scoped Program

namespace Deployed
open Format.Framing
open Format (suffix_number suffix_digest suffix_digestBlock)
local notation "num" => Format.number numberCodec 128
local notation "numbers" => Format.fields num 128 (Format.width_number numberCodec 128)
local notation "cap" => Format.fixedList digestCodec 512

theorem wideWidth : Format.Suffix (num).wide.read (Frame.skipFixed (128+128)) :=
  (suffix_number.fixedPair suffix_number).map _ _

theorem saidWidth : Format.Suffix (num).said.read (Frame.skipFixed (256+256)) :=
  wideWidth.fixedPair wideWidth

theorem numberBlock : Format.Suffix ((num).fields 128 (Format.width_number numberCodec 128)).read
    (Frame.skipBlock 128) := by
  rw [Format.fields_eq]
  exact suffix_number.block

@[implicit_reducible] def tailChecks {T : Type} {f : Format T} {w : Nat} (h : Format.Suffix f.read (Frame.skipBlock w)) :
    Format.Framing ((num).said.list.pair f) :=
  parsed (fun n => Frame.block n 512 ≫ Frame.next (Frame.block n w))
    (fun n => (Frame.advances_block n 512).seq (Frame.advances_block n w)) (saidWidth.block.pair h)

local instance hiddenTailChecks : Format.Framing ((num).said.list.pair ((num).wide.pair
    ((num).wide.list.pair ((num).said.pair cap)))) :=
  parsed (fun n => Frame.block n 512 ≫ Frame.next (Frame.fixed n 256 ≫ Frame.next
    (Frame.block n 256 ≫ Frame.next (Frame.fixed n 512 ≫ Frame.next (Frame.block n 512)))))
    (fun n => (Frame.advances_block n 512).seq ((Frame.advances_fixed n 256).seq
      ((Frame.advances_block n 256).seq ((Frame.advances_fixed n 512).seq (Frame.advances_block n 512)))))
    (saidWidth.block.pair (wideWidth.pair (wideWidth.block.pair (saidWidth.pair suffix_digestBlock))))

-- Only codecs used by this deployment are in scope here.
local instance : Format.Framing num := fixed suffix_number
local instance : Format.Framing (num).said := fixed saidWidth
local instance : Format.Framing ((num).wide.pair (num).wide) := fixed saidWidth
local instance : Format.Framing ((num).pair num) := fixed (suffix_number.fixedPair suffix_number)
local instance : Format.Framing ((num).pair (num).said) := fixed (suffix_number.fixedPair saidWidth)
local instance (n : Nat) : Format.Framing (.vector num n) := fixed (suffix_number.vector n)
local instance (n : Nat) : Format.Framing ((Format.vector num n).pair (.vector num n)) :=
  fixed ((suffix_number.vector n).fixedPair (suffix_number.vector n))
local instance : Format.Framing (.fixed digestCodec 512) := fixed suffix_digest
local instance capChecks : Format.Framing cap := block suffix_digestBlock
local instance : Format.Framing numbers := block numberBlock
local instance : Format.Framing ((num).said.list.pair cap) := tailChecks suffix_digestBlock
local instance : Format.Framing ((num).said.list.pair numbers) := tailChecks numberBlock
local instance queryChecks : Format.Framing (.queries digestCodec 512) :=
  Format.Framing.mk (fun n => Frame.complete (Frame.queries 512 n)) fun _ m fit => Format.plain_opening_parse m fit
local instance : Format.Framing (.maskedReply numberCodec 128 digestCodec 512) :=
  Format.Framing.mk (fun n => Frame.complete (Frame.maskedReply 128 512 n)) fun _ m fit => Format.masked_opening_parse m fit

open Phase.Checks

-- Unfold the named phases at their call sites. The structural instances
-- follow the resulting tree, including lists indexed by a level.
local instance (m l : Nat) : Phase.Checks (foldPhase numberCodec 128 digestCodec 512 m l) := by
  dsimp only [foldPhase,lanesPhase,closePhase,samplePhase,Phase.rounds]
  infer_instance

local instance frontChecks (S : Constraints) : Phase.Checks (frontPhase numberCodec 128 S) := by
  dsimp only [frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,Phase.rounds]
  infer_instance

local instance (m : Nat) : Phase.Checks (hiddenOpeningPhase numberCodec 128 digestCodec 512 m) := by
  dsimp only [hiddenOpeningPhase,lastPhase,lanesPhase,closePhase,samplePhase,Phase.rounds]
  infer_instance

local instance openingChecks (m : Nat) : Phase.Checks (openingPhase numberCodec 128 digestCodec 512 m) := by
  dsimp only [openingPhase,lastPhase,lanesPhase,Phase.rounds]
  infer_instance

local instance (S : Constraints) : Phase.Checks (repetitionPhase numberCodec 128 digestCodec 512 S) := by
  dsimp only [repetitionPhase]
  infer_instance

local instance (S : Constraints) : Phase.Checks (maskedRepetitionPhase numberCodec 128 digestCodec 512 S) := by
  dsimp only [maskedRepetitionPhase,innerPhase]
  exact via

@[implicit_reducible] def sessionChecks (S : Constraints) :
    Phase.Checks (sessionPhase numberCodec 128 digestCodec 512 S) := by
  dsimp only [sessionPhase,twicePhase]
  infer_instance

@[implicit_reducible] def maskedSessionChecks (S : Constraints) :
    Phase.Checks (maskedSessionPhase numberCodec 128 digestCodec 512 S) := by
  dsimp only [maskedSessionPhase,twicePhase]
  infer_instance

end Deployed
end Constructions.FlockTyped
