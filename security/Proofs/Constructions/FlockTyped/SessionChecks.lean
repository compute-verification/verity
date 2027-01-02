module

public import Proofs.Constructions.FlockTyped.Framing
public import constructions.FlockTyped.Request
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

local instance plainRepFrames (S : Constraints) : Format.Framed (Format.repetition numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.repetition,Format.opening]
  infer_instance

local instance maskedRepFrames (S : Constraints) : Format.Framed (Format.maskedRepetition numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.maskedRepetition,Format.inner]
  infer_instance

@[implicit_reducible] def maskedFraming (S : Constraints) : Format.Framed (Format.maskedSession numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.maskedSession,Format.twice]
  infer_instance

@[implicit_reducible] def plainFraming (S : Constraints) : Format.Framed (Format.session numberCodec 128 digestCodec 512 S) := by
  dsimp only [Format.session,Format.twice]
  infer_instance

theorem front_tests (S : Constraints) :
    (frontFrames S).tests = (Network.frontLengths S).map fun n => Frame.checkWidth (n * 128) := by
  let row := Frame.checkWidth (128*128)
  let pair := Frame.checkWidth (2*128)
  change (row :: ((List.replicate (S.m-6) [pair]).flatten ++ [pair])) ++
    (((List.replicate (S.kLog-6) [pair]).flatten ++ [Frame.checkWidth (64*128)]) ++
    (List.replicate S.claims [row]).flatten) = _
  simp [Network.frontLengths,pair,row]

open _root_.Flock (F128)
open Verity.Endpoint

variable (S : Constraints)

/-- One public request serves both parties. Only the verifier supplies
actual challenge values. The prover uses the same order and lengths. -/
def sessionRequest (c : SessionCoins F128 S) : Endpoint Party Message Bool :=
  Network.request numberCodec 128 S c

/-- The verifier reads the projected request with one checked reader per
reply. The same request supplies the prover's order and challenge widths. -/
def projectedSession (limit : Nat) (c : SessionCoins F128 S) :=
  (sessionRequest S c).readFrames (fun _ reader => reader)
    ((plainFraming S).tests.map (Frame.receiveChecked prover limit))

def projectedMaskedSession (limit : Nat) (c : MaskedSessionCoins F128 S) :=
  (Network.maskedRequest numberCodec 128 S c).readFrames (fun _ reader => reader)
    ((maskedFraming S).tests.map (Frame.receiveChecked prover limit))

def projectedReplies {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : SessionCoins F128 S) :=
  (Endpoint.runAgainst verifier prover (projectedSession S limit c) p).bind Prod.fst

def projectedMaskedReplies {A : Type} (limit : Nat) (p : Endpoint Party Bool A)
    (c : MaskedSessionCoins F128 S) :=
  (Endpoint.runAgainst verifier prover (projectedMaskedSession S limit c) p).bind Prod.fst

/-- Read the verifier's sends directly from its request. Empty replies
suffice because the request ignores their contents (session_sends). -/
def challengeTape (c : SessionCoins F128 S) : Message :=
  (sessionRequest S c).sentStream (fun _ => [])

def challengeBits : Nat := (challengeTape S (zeroCoins S)).length

/-- The masked challenge tape is read from the same public endpoint
that requests the prover's replies. -/
def maskedChallengeTape (c : MaskedSessionCoins F128 S) : Message :=
  (Network.maskedRequest numberCodec 128 S c).sentStream (fun _ => [])

def maskedChallengeBits : Nat := (maskedChallengeTape S (zeroMaskedCoins S)).length

end Deployed
end Constructions.FlockTyped
