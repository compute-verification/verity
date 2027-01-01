module
public import constructions.FlockTyped.OpeningSchedule
public import constructions.FlockTyped.Values

/-! Public reply lengths used to size buffers for honest sessions.
The proof for every passing session is in Proofs.Constructions.FlockTyped.Budget. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
namespace Network

/-- Numbers of prover fields per reply, in order. -/
def frontLengths (S : Constraints) : List Nat :=
  (128 :: (List.replicate (S.m-6) 2 ++ [2])) ++
    ((List.replicate (S.kLog-6) 2 ++ [64]) ++ List.replicate S.claims 128)

end Network

namespace Frame

/-- Unary count, delimiter and the fixed-width payloads. -/
def blockBits (w n : Nat) := n + (n*w + 1)

def levelBits (digest salt : Nat) (lv : Level) :=
  blockBits (blockBits 128 (2^lv.lanes)) lv.queries +
    (blockBits (blockBits 1 salt) lv.queries + blockBits (blockBits digest (lv.d-lv.cap)) lv.queries)

def answersBits (db salt : Nat) (sch : List Level) :=
  sch.length + ((sch.map (levelBits db salt)).sum + 1)

def capBits (db : Nat) (lv : Level) := blockBits db (2^lv.cap)

def tailBits (bits lanes width count : Nat) :=
  blockBits (4*bits) lanes + blockBits width count

/-- The last lane shares a frame with the next cap. The samples and
batch each occupy their own fixed-width frame. -/
def foldBits (bits db m l : Nat) : List Nat :=
  let lane := 4*bits
  let sample := bits + lane
  List.replicate (lanesAt m l - 1) lane ++
    [tailBits bits 1 db (2^(levelAt m (l+1)).cap), sample, sample, lane]

def openingBits (bits db m : Nat) : List Nat :=
  let rest := lanesAt m (levelsAt m - 1) - 1
  [bits,4*bits] ++
    (List.range (levelsAt m - 1)).flatMap (foldBits bits db m) ++
    List.replicate rest (4*bits) ++ [tailBits bits (4-rest) bits (2^(lastCols m + 1))]

/-- One cap, two repetitions, then both batches of deferred answers.
Only the message formats determine when the receiver stops reading. -/
def replyBits (bits db salt : Nat) (S : Constraints) : List Nat :=
  let rep := (Network.frontLengths S).map (· * bits) ++ openingBits bits db S.m
  let answers := answersBits db salt (schedule S.m)
  capBits db (levelAt S.m 0) :: (rep ++ (rep ++ [answers,answers]))

/-- The smallest uniform per-reply limit admitting this size profile. -/
def budget (bits db salt : Nat) (S : Constraints) :=
  (replyBits bits db salt S).foldr max 0

end Frame
end Constructions.FlockTyped
