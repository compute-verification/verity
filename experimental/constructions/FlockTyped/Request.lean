module
public import constructions.FlockTyped.Challenges
public import constructions.FlockTyped.FieldMessages
public import constructions.FlockTyped.MaskedSession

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
  roundsM (M := Endpoint Party Message)
    (fun r _ => .send prover ((num).wide.write r) (.done ())) (fun _ => id)
    (fun _ => .recv prover fun _ => .done ()) () rs >>= fun _ => next

theorem levelRequest_cons (r : Wide E) (rs : List (Wide E)) (next : Peer) :
    levelRequest coin bits (r :: rs) next =
      .send prover ((num).wide.write r) (.recv prover fun _ => levelRequest coin bits rs next) := by
  simp only [levelRequest,roundsM,bind_assoc,pure_bind]
  rfl

/-- Only a nonterminal query adds a consistency polynomial to the batch. -/
def queryRequest (q : QueryCoins E) (batch : Bool) (next : Peer) : Peer :=
  let finish : Peer := .send prover ((num).write q.batch) next
  .send prover (((num).count q.queries.length).write q.queries) <|
    .send prover (((num).count q.alpha.length).write q.alpha) <|
      if batch then .recv prover fun _ => finish else finish

def closeRequest (f : FoldCoins E) (next : Peer) : Peer :=
  f.samples.foldr (sampleRequest coin bits) (queryRequest coin bits f.query true next)

def foldRequest (f : FoldCoins E) (next : Peer) : Peer :=
  levelRequest coin bits f.rounds (closeRequest coin bits f next)

def levelsRequest (c : OpeningCoins E) (fs : List (FoldCoins E)) : Peer :=
  let finish := levelRequest coin bits c.rounds (queryRequest coin bits c.query false (.done true))
  fs.foldr (foldRequest coin bits) finish

def openingRequest (c : OpeningCoins E) : Peer :=
  sampleRequest coin bits (c.point,c.batch) <|
    .recv prover fun _ => levelsRequest coin bits c c.folds

/-- The pair of blinding challenges follows the pair of sums.
The first fold then closes with the blinded claim and cap in one frame. -/
def hiddenRequest (c : HiddenCoins E) : Peer :=
  let o := c.opening
  let f := o.folds.headD ⟨[],[],⟨[],[],o.batch⟩⟩
  sampleRequest coin bits (o.point,o.batch) <|
    .recv prover fun _ => levelRequest coin bits f.rounds <|
      .send prover ((num).wide.write c.pair.1) <|
      .send prover ((num).wide.write c.pair.2) <|
      .recv prover fun _ => closeRequest coin bits f (levelsRequest coin bits o o.folds.tail)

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

/-- The same initial commitment and link points bind both repetitions.
Both openings follow the last challenge. -/
def twice (points : LinkPoints E S) (first second : Endpoint Party Message Bool) : Endpoint Party Message Bool :=
  let links := Format.vector (Format.vector (Format.number coin bits) (24 + S.blocksLog)) 2
  .recv prover fun _ => .send prover (links.write points) <|
    first >>= fun _ => second >>= fun _ =>
    .recv prover fun _ => .recv prover fun _ => .done true

def request (c : SessionCoins E S) : Endpoint Party Message Bool :=
  twice coin bits S c.points (repetitionRequest coin bits S c.first) (repetitionRequest coin bits S c.second)

def innerRequest (c : InnerCoins E) : Endpoint Party Message Bool :=
  let n := Format.number coin bits
  [n.write c.sacrifice,(n.count c.batch.length).write c.batch,n.write c.β,
    (n.count c.columns.length).write c.columns].foldr
      (fun challenge rest => .recv prover fun _ => .send prover challenge rest) (.done true)

def maskedRepetitionRequest (c : MaskedCoins E S) : Endpoint Party Message Bool :=
  .recv prover fun _ =>
    frontRequest coin S c.plain >>= fun _ =>
    Lanes.hiddenRequest coin bits c.opening >>= fun _ => innerRequest coin bits c.inner

def maskedRequest (c : MaskedSessionCoins E S) : Endpoint Party Message Bool :=
  twice coin bits S c.points
    (maskedRepetitionRequest coin bits S c.first) (maskedRepetitionRequest coin bits S c.second)

end Network
end Constructions.FlockTyped
