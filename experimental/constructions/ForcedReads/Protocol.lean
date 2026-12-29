import constructions.ForcedReads.Codec
import constructions.Common.Break
import constructions.Common.Chain
import verity.protocols.Composition

/-! Forced memory reads: the messages, the verifier's check, and the protocol as a graph of Core's.

    The prover chooses the interleaving. Core's graphs are static, so the sequence of events is a declared
    parameter here, and only the index a read names is the prover's message. Core can express a
    prover-chosen kind per slot up to a declared capacity (`Dataflow.cond` on a bit the prover sends); what
    it lacks is a loop whose length a party decides during the run. That graph is not built here. -/
set_option autoImplicit false
namespace Constructions.ForcedReads
open Verity Common
open Rounds

/-- The width in bits of each kind of word on the wire: a read's index, a commitment, a key, a seed, a
    digest, the sample coin, and a word of the openings (data, salt, encoding). -/
structure Widths where
  index : Nat
  commitment : Nat
  key : Nat
  seed : Nat
  digest : Nat
  coin : Nat
  opening : Nat

/-- Every word w bits. -/
def Widths.all (w : Nat) : Widths := ⟨w,w,w,w,w,w,w⟩

/-- What a deployment fixes: the codec, the function H of a read, the commitment, which reads a
    sample coin opens (out of the given number of reads), and the widths of the words on the wire.
    Words are natural numbers. -/
structure Scheme where
  codec : Codec Nat Nat Nat
  hash : Nat → Nat → Nat
  commit : Nat → Nat → Nat
  sample : Nat → Nat → List Nat
  widths : Widths

/-- A commitment's opening: the data and salt that commit to it. Its `Collision` is two different data
    words, each with a salt, under one commitment. -/
def Commits (commit : Nat → Nat → Nat) (c B salt : Nat) : Prop := commit B salt = c

instance (commit : Nat → Nat → Nat) (c B salt : Nat) : Decidable (Commits commit c B salt) :=
  inferInstanceAs (Decidable (commit B salt = c))

/-- **The finder of a commitment's break**, from two openings: a collision where the data differ and the
    two commitments are one. -/
def openings (commit : Nat → Nat → Nat) (B salt B' salt' : Nat) : Option (Collision (Commits commit)) :=
  Collision.between (Commits commit) (commit B' salt') B salt B' salt'

theorem openings_isSome {commit : Nat → Nat → Nat} {B salt B' salt' : Nat} (ne : B ≠ B')
    (eq : commit B salt = commit B' salt') : (openings commit B salt B' salt').isSome = true :=
  Collision.between_isSome ne eq rfl

/-- The break the finder returns is the two openings. -/
theorem openings_mem {commit : Nat → Nat → Nat} {B salt B' salt' : Nat} {c : Collision (Commits commit)}
    (h : openings commit B salt B' salt' = some c) :
    c.left = B ∧ c.leftOpening = salt ∧ c.right = B' ∧ c.rightOpening = salt' :=
  (Collision.between_mem h).2

/-- One event of the execution phase. A write commits block j's data and draws its key; a re-key draws
    a fresh key for block j; a read names its block itself. -/
inductive Event where
  | write (j : Nat)
  | rekey (j : Nat)
  | read
  deriving DecidableEq, Repr

/-- Who sends each message of an event: true for the prover, false for a coin of the verifier. -/
def Event.turns : Event → List Bool
  | .write _ => [true,false]
  | .rekey _ => [false]
  | .read => [true,false,true]

/-- The messages of a run in order: the events', then the sample coin and the openings. -/
def turns (events : List Event) : List Bool := events.flatMap Event.turns ++ [false,true]

/-- The width of the words of each message of an event. -/
def Event.widths (W : Widths) : Event → List Nat
  | .write _ => [W.commitment,W.key]
  | .rekey _ => [W.key]
  | .read => [W.index,W.seed,W.digest]

/-- The width of the words of each message of a run, in order. -/
def widths (W : Widths) (events : List Event) : List Nat := events.flatMap (Event.widths W) ++ [W.coin,W.opening]

/-- A read as the verifier sees it: the block named, that block's commitment and key in use when the
    index was sent, the read's seed, and the digest sent. -/
structure Read where
  index : Nat
  commitment : Nat
  key : Nat
  seed : Nat
  digest : Nat
  deriving DecidableEq, Repr

/-- What the verifier has seen: each block's latest commitment and key, newest first, and the reads. -/
structure View where
  data : List (Nat × Nat) := []
  keys : List (Nat × Nat) := []
  reads : List Read := []

/-- Read the events' messages into a view. What follows the events is returned with it. A read of a
    block never written is refused. -/
def view : List Event → List (List Nat) → View → Option (View × List (List Nat))
  | [], rest, v => some (v,rest)
  | .write j :: es, [c] :: [σ] :: ms, v => view es ms {v with data := (j,c) :: v.data, keys := (j,σ) :: v.keys}
  | .rekey j :: es, [σ] :: ms, v => view es ms {v with keys := (j,σ) :: v.keys}
  | .read :: es, [j] :: [s] :: [h] :: ms, v => do
    let c ← v.data.lookup j
    let σ ← v.keys.lookup j
    view es ms {v with reads := v.reads ++ [⟨j,c,σ,s,h⟩]}
  | _, _, _ => none

/-- **The relation of a read**: the opened data and salt are what the block's commitment holds, and the
    digest is H of the read's seed and the data's encoding under the key. -/
def Read.Holds (S : Scheme) (r : Read) (B salt : Nat) : Prop :=
  r.commitment = S.commit B salt ∧ r.digest = S.hash r.seed (S.codec.encode r.key B)

instance (S : Scheme) (r : Read) (B salt : Nat) : Decidable (r.Holds S B salt) := by
  unfold Read.Holds; infer_instance

/-- What the verifier computes on an opened read: the commitment, H of the opened encoding, and one
    decode. It never encodes. -/
def Read.checks (S : Scheme) (r : Read) (B salt E : Nat) : Bool :=
  r.commitment == S.commit B salt && r.digest == S.hash r.seed E && S.codec.decode r.key E == B

/-- **The check is the relation**: it passes exactly when the relation holds and the opened encoding is
    the data's under the key. -/
theorem Read.checks_iff (S : Scheme) (r : Read) (B salt E : Nat) :
    r.checks S B salt E = true ↔ r.Holds S B salt ∧ E = S.codec.encode r.key B := by
  simp only [Read.checks,Read.Holds,Bool.and_eq_true,beq_iff_eq]
  constructor
  · rintro ⟨⟨c,h⟩,d⟩
    have e : E = S.codec.encode r.key B := by rw [← d,S.codec.encode_decode]
    exact ⟨⟨c,e ▸ h⟩,e⟩
  · rintro ⟨⟨c,h⟩,e⟩
    exact ⟨⟨c,e ▸ h⟩,by rw [e,S.codec.decode_encode]⟩

/-- The openings of the sampled reads, in the sample's order: a data word, a salt and the encoding each. -/
def opened (S : Scheme) (reads : List Read) : List Nat → List Nat → Bool
  | [], [] => true
  | t :: ts, B :: salt :: E :: ws => (reads[t]?.any fun r => r.checks S B salt E) && opened S reads ts ws
  | _, _ => false

/-- The verifier's check, on the words of every message in order. -/
def accepts (S : Scheme) (events : List Event) (ms : List (List Nat)) : Bool :=
  match view events ms {} with
  | some (v,[[coin],ws]) => opened S v.reads (S.sample coin v.reads.length) ws
  | _ => false

/-- The width of message i, from the width of each message. -/
abbrev widthAt (wd : List Nat) (i : Nat) : Nat := wd.getD i 0

/-- The words of the message after `pre`, on the wire. -/
def encAt (wd : List Nat) (pre : List Message) (ws : List Nat) : Message := enc (wd.getD pre.length 0) ws

/-- The honest prover's private input: the data and salt of each write and the block of each read, by
    their order among the writes and among the reads. -/
structure Plan where
  data : Nat → Nat
  salt : Nat → Nat
  index : Nat → Nat

/-- What the honest prover holds: each block's data, salt and key, newest first, how many writes it has
    made, and the data, salt and encoding behind each read. -/
structure Held where
  blocks : List (Nat × Nat × Nat × Nat) := []
  writes : Nat := 0
  reads : List (Nat × Nat × Nat) := []

/-- **The honest prover**: its next message after the messages so far, none when it is not its turn. It
    holds E = Encode(σ, B) for every block; `encode` below is that string. -/
def honestReply (S : Scheme) (plan : Plan) : List Event → List (List Nat) → Held → Option (List Nat)
  | .write _ :: _, [], h => some [S.commit (plan.data h.writes) (plan.salt h.writes)]
  | .write j :: es, _ :: [σ] :: ms, h => honestReply S plan es ms
      {h with blocks := (j,plan.data h.writes,plan.salt h.writes,σ) :: h.blocks, writes := h.writes + 1}
  | .rekey j :: es, [σ] :: ms, h => do
    let (B,salt,_) ← h.blocks.lookup j
    honestReply S plan es ms {h with blocks := (j,B,salt,σ) :: h.blocks}
  | .read :: _, [], h => some [plan.index h.reads.length]
  | .read :: _, [[j],[s]], h => do
    let (B,_,σ) ← h.blocks.lookup j
    some [S.hash s (S.codec.encode σ B)]
  | .read :: es, [j] :: _ :: _ :: ms, h => do
    let (B,salt,σ) ← h.blocks.lookup j
    honestReply S plan es ms {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]}
  | [], [[coin]], h => ((S.sample coin h.reads.length).mapM fun t =>
      h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map List.flatten
  | _, _, _ => none

/-- The private inputs: the verifier's coins and the honest prover's plan. -/
inductive Ask : Inputs where
  | coin (v : Party) (width : Nat) : Ask v Message
  | plan (p : Party) : Ask p Plan

/-- A message of the prover: the honest one. An arbitrary prover replaces it. -/
def proverTurn (S : Scheme) (events : List Event) (p : Party) (n : Nat) : Action Ask n :=
  ⟨p,.ask (.plan p),fun plan xs => (honestReply S plan events (decs (widthAt (widths S.widths events)) xs.tail) {}).map
    (encAt (widths S.widths events) xs.tail)⟩

/-- A coin of the verifier: fresh bits, as many as the width of the message it is (the turn reads the
    n − 1 messages before it). -/
def coinTurn (wd : List Nat) (v : Party) (n : Nat) : Action Ask n :=
  ⟨v,.ask (.coin v (wd.getD (n-1) 0)),fun bits _ => if bits.length = wd.getD (n-1) 0 then some bits else none⟩

/-- **The protocol as a graph**: the events' messages, the sample coin, the openings, the verdict. -/
def graph (S : Scheme) (events : List Event) (p v : Party) : Graph Ask 1 :=
  chain 0 ((turns events).map (fun prover => if prover then proverTurn S events p
      else coinTurn (widths S.widths events) v) ++
    [fun _ => .test v fun xs => accepts S events (decs (widthAt (widths S.widths events)) xs.tail)])

/-! A run of passes. Each pass is a sequence of events closed by its own sample coin and openings; the
    blocks written and their keys carry over from pass to pass, the reads do not. One pass is `graph`. -/

/-- The messages of a run of passes in order: each pass's events', then its sample coin and openings. -/
def passTurns (passes : List (List Event)) : List Bool := passes.flatMap turns

/-- The width of the words of each message of a run of passes. -/
def passWidths (W : Widths) (passes : List (List Event)) : List Nat := passes.flatMap (widths W)

/-- The verifier's check of a run of passes, on the words of every message in order: each pass's reads
    are read under the commitments and keys the view holds then, and opened by the pass's own coin. -/
def acceptsPasses (S : Scheme) : List (List Event) → List (List Nat) → View → Bool
  | [], [], _ => true
  | es :: rest, ms, v =>
    match view es ms {v with reads := []} with
    | some (v',[coin] :: ws :: ms') => opened S v'.reads (S.sample coin v'.reads.length) ws && acceptsPasses S rest ms' v'
    | _ => false
  | _, _, _ => false

/-- **The honest prover over passes**: as `honestReply`, with a pass's close (`none`) between the passes'
    events; after a close it keeps its blocks and starts the reads anew. -/
def honestPassesReply (S : Scheme) (plan : Plan) : List (Option Event) → List (List Nat) → Held → Option (List Nat)
  | some (.write _) :: _, [], h => some [S.commit (plan.data h.writes) (plan.salt h.writes)]
  | some (.write j) :: es, _ :: [σ] :: ms, h => honestPassesReply S plan es ms
      {h with blocks := (j,plan.data h.writes,plan.salt h.writes,σ) :: h.blocks, writes := h.writes + 1}
  | some (.rekey j) :: es, [σ] :: ms, h => do
    let (B,salt,_) ← h.blocks.lookup j
    honestPassesReply S plan es ms {h with blocks := (j,B,salt,σ) :: h.blocks}
  | some .read :: _, [], h => some [plan.index h.reads.length]
  | some .read :: _, [[j],[s]], h => do
    let (B,_,σ) ← h.blocks.lookup j
    some [S.hash s (S.codec.encode σ B)]
  | some .read :: es, [j] :: _ :: _ :: ms, h => do
    let (B,salt,σ) ← h.blocks.lookup j
    honestPassesReply S plan es ms {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]}
  | none :: _, [[coin]], h => ((S.sample coin h.reads.length).mapM fun t =>
      h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map List.flatten
  | none :: es, _ :: _ :: ms, h => honestPassesReply S plan es ms {h with reads := []}
  | _, _, _ => none

/-- The passes' events in one sequence, a close after each pass. -/
def closed (passes : List (List Event)) : List (Option Event) := passes.flatMap fun es => es.map some ++ [none]

/-- **The protocol over passes as a graph**: every pass's messages in order, then the verdict. -/
def passGraph (S : Scheme) (passes : List (List Event)) (p v : Party) : Graph Ask 1 :=
  chain 0 ((passTurns passes).map (fun prover => if prover then
      (fun n => (⟨p,.ask (.plan p),fun plan xs => (honestPassesReply S plan (closed passes)
        (decs (widthAt (passWidths S.widths passes)) xs.tail) {}).map (encAt (passWidths S.widths passes) xs.tail)⟩ : Action Ask n))
      else coinTurn (passWidths S.widths passes) v) ++
    [fun _ => .test v fun xs => acceptsPasses S passes (decs (widthAt (passWidths S.widths passes)) xs.tail) {}])

end Constructions.ForcedReads
