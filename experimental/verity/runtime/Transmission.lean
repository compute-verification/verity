module

public import verity.runtime.Endpoint

/-! Change the values carried between endpoints. The local computations,
peers and control flow come from the original endpoints. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Endpoint
variable {L V B α : Type}

def sendAll (peer : L) : List B → Endpoint L B Unit
  | [] => .done ()
  | b :: bs => .send peer b (sendAll peer bs)

/-- Buffer exactly n transfers before calling the decoder. -/
def receiveFixed (peer : L) (decode : List B → Option V) : Nat → Endpoint L B (Option V)
  | 0 => .done (decode [])
  | n+1 => .recv peer fun b => receiveFixed peer (fun bs => decode (b :: bs)) n

/-- Read a single self-delimiting message up to a public delivery budget.
Return immediately at its first complete prefix, even at the bound. -/
def receiveUntil (peer : L) (complete : List B → Bool) : Nat → List B → Endpoint L B (Option (List B))
  | 0, xs => .done (if complete xs then some xs else none)
  | n+1, xs =>
    if complete xs then .done (some xs)
    else .recv peer fun b => receiveUntil peer complete n (xs ++ [b])

/-- A rejected frame stops this endpoint without running the continuation. -/
def transmit (encode : V → List B) (read : L → Endpoint L B (Option V)) :
    Endpoint L V α → Endpoint L B (Option α)
  | .done a => .done (some a)
  | .send peer v p => sendAll peer (encode v) >>= fun _ => transmit encode read p
  | .recv peer k => read peer >>= fun
    | none => .done none
    | some v => transmit encode read (k v)

/-- Lower a message receiver to a stream. At each input, use the next
reader and pass the actual message to the endpoint's continuation.
Missing readers, rejected frames and incomplete requests all fail.
The endpoint alone decides which party sends next. -/
def readFrames {F : Type} (read : L → F → Endpoint L B (Option (List B))) :
    Endpoint L (List B) Bool → List F → Endpoint L B (Option (List (List B)))
  | .done ok, _ => .done (if ok then some [] else none)
  | .send l m q, fs => sendAll l m >>= fun _ => readFrames read q fs
  | .recv _ _, [] => .done none
  | .recv l k, f :: fs => read l f >>= fun
    | none => .done none
    | some m => readFrames read (k m) fs >>= fun ms => .done (ms.map (m :: ·))

/-- For a two-party plan where each maximal incoming run forms one
frame, request that frame once. The plan contributes no incoming values.
The flag records whether the current run has already been requested. -/
def receiveRuns {I : Type} [DecidableEq I] (sender : I) (peer : L)
    (encode : V → B) (next : Endpoint L B α) :
    List (Delivery I V) → Bool → Endpoint L B α
  | [], _ => next
  | e :: es, inside =>
    if e.src = sender then
      if inside then receiveRuns sender peer encode next es true
      else .recv peer fun _ => receiveRuns sender peer encode next es true
    else .send peer (encode e.value) (receiveRuns sender peer encode next es false)

/-- Expand a delivery in place, preserving sender, recipient and order. -/
def Delivery.expand (encode : V → List B) (e : Delivery L V) : List (Delivery L B) :=
  (encode e.value).map fun b => ⟨e.src, e.dst, b⟩

/-- Bind two independently compiled receivers. A failed first part
halts immediately. Its successful frames precede the second part's. -/
def appendFrames (p q : Endpoint L B (Option (List V))) : Endpoint L B (Option (List V)) :=
  p >>= fun
    | none => .done none
    | some ms => q >>= fun ns => .done (ns.map (ms ++ ·))

/-- Use a public two-party request as a template. Outgoing challenges
supply only their lengths. The reply function sees the actual bits
received so far, even when they differ from every template value. -/
def answerTo (peer : L) (reply : Nat → List B → Option (List B)) :
    Endpoint L (List B) α → Nat → List B → Endpoint L B (Option Unit)
  | .done _, _, _ => .done (some ())
  | .recv _ k, i, bs =>
    match reply i bs with
    | none => .done (some ())
    | some m => sendAll peer m >>= fun _ => answerTo peer reply (k m) (i+1) bs
  | .send _ d q, i, bs =>
    receiveFixed peer some d.length >>= fun
      | none => .done none
      | some m => answerTo peer reply q i (bs ++ m)

/-- The values delivered by one side of a two-party connection, in order. -/
def sentValues [DecidableEq L] (sender : L) (log : List (L × V)) : List V :=
  log.filterMap fun (l,v) => if l = sender then some v else none

section
variable {X Y : Type} [DecidableEq L] (a b : L)

/-- Input values in order, without the local sends or message boundaries. -/
def incoming (p : Endpoint L V X) (q : Endpoint L V Y) : List V :=
  sentValues b (connect a b p q).1

/-- Replay an endpoint on a stream of inputs from one peer. Assume each
local send succeeded. Missing and trailing inputs both fail. -/
def fromInputs : Endpoint L V X → List V → Option X
  | .done x, [] => some x
  | .done _, _ :: _ => none
  | .send l _ p, xs => if l = b then fromInputs p xs else none
  | .recv _ _, [] => none
  | .recv l p, x :: xs => if l = b then fromInputs (p x) xs else none

/-- Keep the local tape, including its unused suffix, and exactly the values
received before interruption. Only the local party knows this record. -/
def recordTape {S T A : Type} (localAt : S → T → Endpoint L V X)
    (peer : Endpoint L V A) (tape : T) (x : S) : T × List V :=
  (tape,incoming a b (localAt x tape) peer)

/-- Replay on the original private tape. Missing and trailing inputs reject.
Agreement with live execution also requires accounting for interrupted sends. -/
def verifyTape {T : Type} (localAt : T → Endpoint L V Bool) (record : T × List V) : Bool :=
  (fromInputs b (localAt record.1) record.2).getD false

end

/-- Forget boundaries between outgoing messages. Incoming message
boundaries are retained because they can determine the continuation. -/
def fragment : Endpoint L (List B) α → Endpoint L (List B) α
  | .done x => .done x
  | .recv l k => .recv l fun m => fragment (k m)
  | .send l bs q => bs.foldr (fun b => .send l [b]) (fragment q)

/-- Replace successive sends by the supplied values. A missing value
stops the endpoint before delivery. Keep every receive continuation. -/
def supply (stop : α) : Endpoint L V α → List V → Endpoint L V α
  | .done a, _ => .done a
  | .recv l k, xs => .recv l fun v => supply stop (k v) xs
  | .send _ _ _, [] => .done stop
  | .send l _ p, x :: xs => .send l x (supply stop p xs)

/-- Outgoing payloads in transmission order, given an answer to every
receive. The answer index advances only on receives. This describes a
completed exchange and makes no claim about delivery to a live peer. -/
def sentStream : Endpoint L (List B) α → (Nat → List B) → List B
  | .done _, _ => []
  | .send _ bs q, answer => bs ++ sentStream q answer
  | .recv _ k, answer => sentStream (k (answer 0)) (fun i => answer (i+1))

end Verity.Endpoint

namespace Verity.ChallengePrefix
variable {B A : Type}

/-- Complete the unread suffix from a public tape. Reject excess
input before calling the decoder. -/
def read (decode : List B → Option A) (pad xs : List B) : Option A :=
  if xs.length ≤ pad.length then decode (xs ++ pad.drop xs.length) else none

end Verity.ChallengePrefix
