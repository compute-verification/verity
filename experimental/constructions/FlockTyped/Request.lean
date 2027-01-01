module
public import constructions.FlockTyped.Challenges
public import constructions.FlockTyped.FieldMessages
public import constructions.FlockTyped.FrameSizes

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Endpoint Rounds
variable {E : Type} (coin : Codec E) (bits : Nat)

namespace Lanes
local notation "Peer" => Endpoint Party Message Bool
local notation "num" => Format.number coin bits

def sampleRequest (x : List E × E) (next : Peer) : Peer :=
  .send prover (((num).count x.1.length).write x.1)
    (.recv prover fun _ => .send prover ((num).write x.2) next)

/-- Each challenge is followed by one frame carrying both coefficients.
Splitting the table changes their values but leaves the request unchanged. -/
def levelRequest (rs : List (Wide E)) (next : Peer) : Peer :=
  rs.foldr (fun r tail => .send prover ((num).wide.write r) (.recv prover fun _ => tail)) next

/-- Only a nonterminal query adds a consistency polynomial to the batch. -/
def queryRequest (q : QueryCoins E) (batch : Bool) (next : Peer) : Peer :=
  let finish : Peer := .send prover ((num).write q.batch) next
  .send prover (((num).count q.queries.length).write q.queries) <|
    .send prover (((num).count q.alpha.length).write q.alpha) <|
      if batch then .recv prover fun _ => finish else finish

def foldRequest (f : FoldCoins E) (next : Peer) : Peer :=
  levelRequest coin bits f.rounds <|
    f.samples.foldr (sampleRequest coin bits) (queryRequest coin bits f.query true next)

def openingRequest (c : OpeningCoins E) : Peer :=
  let finish := levelRequest coin bits c.rounds (queryRequest coin bits c.query false (.done true))
  sampleRequest coin bits (c.point,c.batch) <|
    .recv prover fun _ => c.folds.foldr (foldRequest coin bits) finish

end Lanes

namespace Network

variable [Zero E]

/-- Specialize the projected field logs to the verifier. Incoming values
are discarded, so zero fields suffice. No witness tables or intermediate
prover evaluations are needed to construct the request. -/
def frontRequest (S : Constraints) (ch : RepetitionCoins E S) :=
  let log := frontLog S ⟨fun _ => 0,fun _ => 0,fun _ => (0,0),0,0⟩
    ⟨fun _ => (0,0),fun _ => 0⟩ ⟨fun _ _ => 0⟩ ch.zerocheck ch.lincheck ch.ringSwitch
  receiveRuns Linear.prover prover coin.encode (.done true) log false

def repetitionRequest (S : Constraints) (ch : RepetitionCoins E S) :=
  frontRequest coin S ch >>= fun _ => Lanes.openingRequest coin bits ch.opening

variable (S : Constraints)

/-- One public request serves both parties. Only the verifier supplies
actual challenge values. The prover uses the same order and lengths. -/
def request (c : SessionCoins E S) : Endpoint Party Message Bool :=
  let points := Format.vector (Format.vector (Format.number coin bits) (24 + S.blocksLog)) 2
  .recv prover fun _ => .send prover (points.write c.points) <|
    repetitionRequest coin bits S c.first >>= fun _ =>
    repetitionRequest coin bits S c.second >>= fun _ =>
    .recv prover fun _ => .recv prover fun _ => .done true

def receiveSession (db limit : Nat) (c : SessionCoins E S) :=
  (request coin bits S c).readFrames (fun _ reader => reader)
    ((Frame.replyChecks bits db S).map (Frame.receiveChecked prover limit))

end Network
end Constructions.FlockTyped
