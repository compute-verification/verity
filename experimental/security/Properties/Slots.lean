import security.Properties.Schedule
import security.Definitions.Protocols.Leakage

/-! A certificate for the actual deliveries of a normalized argument.
    The public schedule reads only slot kinds and widths. Only the private
    side uses the source predicates, requests and reply functions. -/
set_option autoImplicit false
namespace Rounds.Recursion.Slots
open Normalized Schedule Verity.Security.Leakage
variable {I : Inputs} {p v : Party} {n : Nat}

abbrev Layout (I : Inputs) (p v : Party) := List (Slot I p v)

def depth (ss : Layout I p v) := ss.countP (fun s => s.coins.isNone)

def skips (ss : Layout I p v) := ss.countP (fun s => s.coins.isSome)

def widths (ss : Layout I p v) :=
  ss.filterMap fun s => match s with
    | .reply w .. => some w
    | .challenge .. => none

/-- Pending commitments accumulate until the next verifier turn. The
    statement contains even commitments made after the last challenge. -/
structure Channel where
  log : View
  statement : List Message
  pending : List Message

def initial (inputs : List Message) : Channel := ⟨[],inputs,inputs⟩

def Channel.send (h : Channel) (c : Message) : Channel :=
  ⟨h.log,h.statement ++ [c],h.pending ++ [c]⟩

def Channel.answer (h : Channel) (m : Message) : Channel :=
  ⟨.action h.pending (some m) :: h.log,h.statement ++ [m],[m]⟩

def Channel.refuse (h : Channel) (count : Nat) : PrefixView :=
  (List.replicate count .skip ++ .action h.pending none :: h.log,none)

def schedule (audit : Auditor) : Layout I p v → Nat → Channel → Schedule
  | [], _, h => .stop (h.log,some h.statement)
  | .reply w .. :: ss, k, h =>
    .send k w fun c => schedule audit ss (k+1) (h.send c)
  | .challenge .. :: ss, k, h =>
    match audit h.log h.pending with
    | none => .stop (h.refuse (skips ss))
    | some m => schedule audit ss k (h.answer m)

/-- The public shape before refusals. Each request carries a batch of
    reply widths and the challenge width. The last batch ends the exchange.
    C can include arbitrary strings. Early refusal is public postprocessing. -/
def shape {C : Type} : Layout I p v → List Nat →
    Dialogue (List Nat × Nat) C (List Nat)
  | [], ws => .stop ws
  | .reply w .. :: ss, ws => shape ss (ws ++ [w])
  | .challenge (_,w) _ :: ss, ws => .ask (ws,w) fun _ => shape ss []

abbrev Shape := Trace (List Nat × Nat) (List Nat)

def sendBatch : List Nat → Nat → Channel → (Nat → Channel → Schedule) → Schedule
  | [], k, h, finish => finish k h
  | w :: ws, k, h, finish =>
    .send k w fun c => sendBatch ws (k+1) (h.send c) finish

/-- The renderer uses only the batches of widths and public history.
    It can stop on refusal without sampling the unused commitments. -/
def batches (audit : Auditor) (last : List Nat) :
    List (List Nat × Nat) → Nat → Channel → Schedule
  | [], k, h => sendBatch last k h fun _ endState => .stop (endState.log,some endState.statement)
  | (ws,_) :: rest, k, h => sendBatch ws k h fun j atTurn =>
    match audit atTurn.log atTurn.pending with
    | none => .stop (atTurn.refuse rest.length)
    | some m => batches audit last rest j (atTurn.answer m)

/-- With a fixed layout the policy cannot affect the reserved shape.
    The actual auditor runs in the renderer, including on malformed inputs. -/
def publicInterface (commit : Commit) (inputs : List Message) :
    Interface Auditor Schedule.Tape (List Nat × Nat) (Option Message) (List Nat) PrefixView where
  policy _ _ _ := none
  render audit tape t :=
    Schedule.sample commit (batches audit t.2 t.1 0 (initial inputs)) tape

/-- A reached active request uses the private provider. Inactive slots
    never request private data. Three prover actions per completed reply
    correspond to the reply, its coins and the commitment. -/
def answer {α : Type} (supply : Supply I) (k width : Nat) (req : I p α)
    (active : List Message → Bool) (f : α → List Message → Option Message)
    (xs : List Message) : Option Message :=
  if active xs then (supply (3*k) req).bind fun a => (f a xs).bind (Move.sized width)
  else some (List.replicate width false)

def witness (a : Graph.Concealed I p v n) (st : Prefix a) :=
  (List.ofFn (st.1 ∘ Sum.inr)).mapM id

/-- Check wiring and totality on the reached histories. A leaf compares
    actual graph outputs. The indexed tape is fixed only up to the current
    reply. Malformed strings still advance, while refusal blocks the suffix. -/
def Routed (a : Graph.Concealed I p v n) (commit : Commit) (coins : List Message)
    (audit : Auditor) (supply : Supply I) :
    Layout I p v → Nat → Channel → List Message → List Message → (Schedule.Tape → Prefix a) → Prop
  | [], _, h, _, w, real =>
    prefixView a (real []) = (h.log,some h.statement) ∧ witness a (real []) = some w
  | .reply width req active f :: ss, k, h, xs, w, real =>
    ∃ m, answer supply k width req active f xs = some m ∧
      ∀ r ∈ coins, Routed a commit coins audit supply ss (k+1)
        (h.send (commit k m r)) (xs ++ [m]) (w ++ [m,r]) (fun rs => real (r :: rs))
  | .challenge .. :: ss, k, h, xs, w, real =>
    match audit h.log h.pending with
    | none => ∀ rs ∈ Schedule.tapes coins (depth ss), prefixView a (real rs) = h.refuse (skips ss)
    | some m => Routed a commit coins audit supply ss k (h.answer m) (xs ++ [m]) w real

/-- Test the challenge widths in the delivered public statement. -/
def sized : Layout I p v → List Message → Bool
  | [], [] => true
  | .reply .. :: ss, _ :: rest => sized ss rest
  | .challenge (_,w) _ :: ss, m :: rest => m.length == w && sized ss rest
  | _, _ => false

/-- Honest reply semantics on any full, well-formed challenge sequence.
    No commitments, auditor, graph execution or openings appear here. -/
def Generated (supply : Supply I) :
    Layout I p v → Nat → List Message → List Message → Prop
  | [], _, _, rest => rest = []
  | .reply width req active f :: ss, k, xs, m :: rest =>
    answer supply k width req active f xs = some m ∧ Generated supply ss (k+1) (xs ++ [m]) rest
  | .challenge (_,w) _ :: ss, k, xs, m :: rest =>
    m.length = w ∧ Generated supply ss k (xs ++ [m]) rest
  | _ :: _, _, _, [] => False

end Rounds.Recursion.Slots
