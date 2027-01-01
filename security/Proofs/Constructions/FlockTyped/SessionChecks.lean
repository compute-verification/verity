module

public import Proofs.Constructions.FlockTyped.Framing
public import constructions.FlockTyped.BitChannel
public import constructions.FlockTyped.FrameSizes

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

open Format.Framed
local instance foldFrames (m l : Nat) : Format.Framed (Format.fold num cap m l) := by
  dsimp only [Format.fold,Format.lanes]
  infer_instance

local instance frontFrames (S : Constraints) : Format.Framed (Format.front num S) := by
  dsimp only [Format.front,Format.zerocheck,Format.lincheck,Format.ringSwitch]
  infer_instance

local instance levelFrames (m : Nat) (is : List Nat) : Format.Framed (Format.levels numberCodec 128 digestCodec 512 m is) := by
  dsimp only [Format.levels,Format.lanes]
  infer_instance

local instance hiddenFrames (m : Nat) : Format.Framed (Format.hidden numberCodec 128 digestCodec 512 m) := by
  dsimp only [Format.hidden]
  infer_instance

local instance maskedRepFrames (S : Constraints) : Format.Framed (Format.maskedRepetition numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.maskedRepetition,Format.inner]
  infer_instance

@[implicit_reducible] def maskedFraming (S : Constraints) : Format.Framed (Format.maskedSession numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.maskedSession,Format.twice]
  infer_instance

@[implicit_reducible] def plainFraming (S : Constraints) : Format.Framed (Format.session numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.session,Format.twice,Format.repetition,Format.opening]
  infer_instance

/-- One proof per field format gives exactly the same receiver at every
budget, including on prefixes of messages that will never be completed. -/
private theorem field {R : Type} (f : Format R) [x : Format.Framing f] (limit : Nat) :
    Phase.receiveFrame (fun m => (f.read m).map Prod.snd) limit [] =
      Frame.receiveChecked prover limit x.test :=
  (x.receive_eq prover limit).symm

private theorem fold_frames (m l limit : Nat) :
    (foldPhase numberCodec 128 digestCodec 512 m l).frames limit =
      (foldFrames m l).tests.map (Frame.receiveChecked prover limit) := by
  dsimp +instances only [foldFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one]
  simp only [foldPhase,lanesPhase,closePhase,samplePhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.nil_append,List.append_nil,List.append_assoc,field]

theorem front_frames (S : Constraints) (limit : Nat) :
    (frontPhase numberCodec 128 S).frames limit =
      (frontFrames S).tests.map (Frame.receiveChecked prover limit) := by
  dsimp +instances only [frontFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one]
  simp only [frontPhase,zerocheckPhase,lincheckPhase,ringSwitchPhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.nil_append,List.append_nil,field]

theorem session_frames (S : Constraints) (limit : Nat) :
    (sessionPhase numberCodec 128 digestCodec 512 S).frames limit =
      (plainFraming S).tests.map (Frame.receiveChecked prover limit) := by
  have front := front_frames S limit
  have fold := fun l => fold_frames S.m l limit
  unfold Phase.frames at front fold
  dsimp +instances only [plainFraming,levelFrames,id,inferInstance,Format.Framed.map,Format.Framed.pair,
    Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp only [sessionPhase,twicePhase,repetitionPhase,openingPhase,lastPhase,lanesPhase,Phase.rounds,
    Phase.frames,Phase.readers,List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.map_flatMap,List.nil_append,List.append_nil,List.append_assoc,field,front,fold]

theorem masked_session_frames (S : Constraints) (limit : Nat) :
    (maskedSessionPhase numberCodec 128 digestCodec 512 S).frames limit =
      (maskedFraming S).tests.map (Frame.receiveChecked prover limit) := by
  have front := front_frames S limit
  have fold := fun l => fold_frames S.m l limit
  unfold Phase.frames at front fold
  dsimp +instances only [maskedFraming,maskedRepFrames,hiddenFrames,levelFrames,id,inferInstance,
    Format.Framed.map,Format.Framed.pair,Format.Framed.many,Format.Framed.one,Format.Framed.indexed]
  simp only [maskedSessionPhase,twicePhase,maskedRepetitionPhase,innerPhase,hiddenOpeningPhase,
    closePhase,samplePhase,lastPhase,lanesPhase,Phase.rounds,Phase.frames,Phase.readers,
    List.map_append,List.map_flatten,List.map_replicate,List.map_cons,List.map_nil,
    List.map_flatMap,List.nil_append,List.append_nil,List.append_assoc,field,front,fold]


/-- The public width calculation and the format derive the same checks. -/
private theorem fold_tests (m l : Nat) :
    (foldFrames m l).tests = Frame.foldFrames Frame.checkWidth (Frame.checkTail 128) 128 512 m l := by
  let lane := Frame.checkWidth 512
  let sample := Frame.checkWidth 640
  change ((List.replicate (lanesAt m l - 1) [lane]).flatten ++
    [Frame.checkTail 128 1 512 (2^(levelAt m (l+1)).cap)]) ++ [sample,sample,lane] = _
  simp [Frame.foldFrames,lane,sample]

theorem front_tests (S : Constraints) :
    (frontFrames S).tests = (Network.frontLengths S).map fun n => Frame.checkWidth (n * 128) := by
  let row := Frame.checkWidth (128*128)
  let pair := Frame.checkWidth (2*128)
  change (row :: ((List.replicate (S.m-6) [pair]).flatten ++ [pair])) ++
    (((List.replicate (S.kLog-6) [pair]).flatten ++ [Frame.checkWidth (64*128)]) ++
    (List.replicate S.claims [row]).flatten) = _
  simp [Network.frontLengths,pair,row]

theorem session_tests (S : Constraints) :
    (plainFraming S).tests = Frame.replyChecks 128 512 S := by
  let m := S.m
  let rest := lanesAt m (levelsAt m - 1) - 1
  let rep := (frontFrames S).tests ++ (Frame.checkWidth 128 :: Frame.checkWidth 512 ::
    ((List.range (levelsAt m - 1)).flatMap (fun l => (foldFrames m l).tests) ++
     ((List.replicate rest [Frame.checkWidth 512]).flatten ++
      [Frame.checkTail 128 (4-rest) 128 (2^(lastCols m + 1))])))
  change capChecks.test :: (rep ++ (rep ++ [queryChecks.test,queryChecks.test])) = _
  simp only [rep,front_tests,fold_tests,Frame.replyChecks,Frame.sessionFrames,Frame.openingFrames,
    List.flatten_replicate_singleton,List.append_assoc,List.cons_append,List.nil_append]
  rfl

end Deployed
end Constructions.FlockTyped
