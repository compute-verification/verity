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

/-- Expand a delivery in place, preserving sender, recipient and order. -/
def Delivery.expand (encode : V → List B) (e : Delivery L V) : List (Delivery L B) :=
  (encode e.value).map fun b => ⟨e.src, e.dst, b⟩

end Verity.Endpoint
