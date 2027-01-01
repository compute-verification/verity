module
public import constructions.FlockTyped.OpeningSchedule
public import constructions.FlockTyped.Framing

/-! One layout for public reply lengths and the circuits that recognize complete frames.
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

section
universe u
variable {X : Type u} (fixed : Nat → X) (tail : Nat → Nat → Nat → X)

/-- The last lane shares a frame with the next cap. The samples and
batch each occupy their own fixed-width frame. -/
def foldFrames (bits db m l : Nat) : List X :=
  let lane := fixed (4*bits)
  let sample := fixed (bits+4*bits)
  List.replicate (lanesAt m l - 1) lane ++
    [tail 1 db (2^(levelAt m (l+1)).cap), sample, sample, lane]

def openingFrames (bits db m : Nat) : List X :=
  let rest := lanesAt m (levelsAt m - 1) - 1
  [fixed bits,fixed (4*bits)] ++
    (List.range (levelsAt m - 1)).flatMap (foldFrames fixed tail bits db m) ++
    List.replicate rest (fixed (4*bits)) ++ [tail (4-rest) bits (2^(lastCols m + 1))]

/-- One cap, two repetitions, then both batches of deferred answers.
This lists only replies. The endpoint determines when challenges cross. -/
def sessionFrames (bits db : Nat) (S : Constraints) (root answers : X) : List X :=
  let rep := (Network.frontLengths S).map (fun w => fixed (w * bits)) ++ openingFrames fixed tail bits db S.m
  root :: (rep ++ (rep ++ [answers,answers]))

end

def tailBits (bits lanes width count : Nat) :=
  blockBits (4*bits) lanes + blockBits width count

def foldBits (bits db m l : Nat) := foldFrames id (tailBits bits) bits db m l

def openingBits (bits db m : Nat) := openingFrames id (tailBits bits) bits db m

def replyBits (bits db salt : Nat) (S : Constraints) : List Nat :=
  sessionFrames id (tailBits bits) bits db S (capBits db (levelAt S.m 0)) (answersBits db salt (schedule S.m))

/-- Accept the first *encoded* pair of lists. The verifier checks their
counts later. Substituting the expected counts here changes interruptions. -/
def checkTail (bits : Nat) (_lanes width _count : Nat) : Check := fun n =>
  complete (Verity.Circuit.Program.seq (block n (4*bits)) (next (block n width)))

def openingChecks (bits db m : Nat) :=
  openingFrames checkWidth (checkTail bits) bits db m

def replyChecks (bits db : Nat) (S : Constraints) :=
  sessionFrames checkWidth (checkTail bits) bits db S
    (fun n => complete (block n db)) (fun n => complete (queries db n))

/-- The smallest uniform per-reply limit admitting this size profile. -/
def budget (bits db salt : Nat) (S : Constraints) :=
  (replyBits bits db salt S).foldr max 0

end Frame
end Constructions.FlockTyped
