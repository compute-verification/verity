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

/-- The width in bits of each kind of word on the wire: a read's index, a commitment, a key, a challenge, a
    digest, the sample coin, and a word of the openings (data, salt, encoding). -/
structure Widths where
  index : Nat
  commitment : Nat
  key : Nat
  challenge : Nat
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
def findOpeningBreak (commit : Nat → Nat → Nat) (B salt B' salt' : Nat) : Option (Collision (Commits commit)) :=
  Collision.between (Commits commit) (commit B' salt') B salt B' salt'

theorem findOpeningBreak_isSome {commit : Nat → Nat → Nat} {B salt B' salt' : Nat} (ne : B ≠ B')
    (eq : commit B salt = commit B' salt') : (findOpeningBreak commit B salt B' salt').isSome = true :=
  Collision.between_isSome ne eq rfl

/-- The break the finder returns is the two openings. -/
theorem findOpeningBreak_mem {commit : Nat → Nat → Nat} {B salt B' salt' : Nat} {c : Collision (Commits commit)}
    (h : findOpeningBreak commit B salt B' salt' = some c) :
    c.left = B ∧ c.leftOpening = salt ∧ c.right = B' ∧ c.rightOpening = salt' :=
  (Collision.between_mem h).2

/-- One event of the execution phase. A write commits block j's data and draws its key; a re-key draws
    a fresh key for block j; a read names its block itself. -/
inductive Event where
  | write (j : Nat)
  | rekey (j : Nat)
  | read
  deriving DecidableEq, Repr

/-- The opening may contain several words. The other replies carry one. -/
inductive Reply where
  | commitment | index | digest | opening

/-- Each entry gives the reply, or a verifier challenge, and the width of a word.
    The verifier and the honest device use the same order and encoding. -/
def Event.pattern : Event → List (Option Reply × (Widths → Nat))
  | .write _ => [(some .commitment, Widths.commitment), (none, Widths.key)]
  | .rekey _ => [(none, Widths.key)]
  | .read => [(some .index, Widths.index), (none, Widths.challenge), (some .digest, Widths.digest)]

def pattern (passes : List (List Event)) : List (Option Reply × (Widths → Nat)) :=
  passes.flatMap fun es => es.flatMap Event.pattern ++ [(none, Widths.coin), (some .opening, Widths.opening)]

def Event.turns (e : Event) := e.pattern.map fun t => t.1.isSome

def turns (events : List Event) : List Bool := events.flatMap Event.turns ++ [false,true]

def Event.widths (W : Widths) (e : Event) := e.pattern.map fun t => t.2 W

def widths (W : Widths) (events : List Event) : List Nat := events.flatMap (Event.widths W) ++ [W.coin,W.opening]

/-- A read as the verifier sees it: the block named, that block's commitment and key in use when the
    index was sent, the read's challenge, and the digest sent. -/
structure Read where
  index : Nat
  commitment : Nat
  key : Nat
  challenge : Nat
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
    digest is H of the read's challenge and the data's encoding under the key. -/
def Read.Holds (S : Scheme) (r : Read) (B salt : Nat) : Prop :=
  r.commitment = S.commit B salt ∧ r.digest = S.hash r.challenge (S.codec.encode r.key B)

/-- The opened block and the received digest are the two outputs of one read. -/
theorem Read.Holds.result {S : Scheme} {r : Read} {B salt : Nat} (h : r.Holds S B salt) :
    S.codec.read S.hash r.key (S.codec.encode r.key B) r.challenge = (B,r.digest) := by
  rw [S.codec.read_encode,h.2]

instance (S : Scheme) (r : Read) (B salt : Nat) : Decidable (r.Holds S B salt) := by
  unfold Read.Holds; infer_instance

/-- What the verifier computes on an opened read: the commitment, H of the opened encoding, and one
    decode. It never encodes. -/
def Read.checks (S : Scheme) (r : Read) (B salt E : Nat) : Bool :=
  let (y, d) := S.codec.read S.hash r.key E r.challenge
  r.commitment == S.commit B salt && r.digest == d && y == B

/-- **The check is the relation**: it passes exactly when the relation holds and the opened encoding is
    the data's under the key. -/
theorem Read.checks_iff (S : Scheme) (r : Read) (B salt E : Nat) :
    r.checks S B salt E = true ↔ r.Holds S B salt ∧ E = S.codec.encode r.key B := by
  simp only [Read.checks,Codec.read,Read.Holds,Bool.and_eq_true,beq_iff_eq]
  constructor
  · rintro ⟨⟨c,h⟩,d⟩
    have e : E = S.codec.encode r.key B := by rw [← d,S.codec.encode_decode]
    exact ⟨⟨c,e ▸ h⟩,e⟩
  · rintro ⟨⟨c,h⟩,e⟩
    exact ⟨⟨c,e ▸ h⟩,by rw [e,S.codec.decode_encode]⟩

/-- The openings of the sampled reads, in the sample's order: a data word, a salt and the encoding each. -/
def opened (S : Scheme) (reads : List Read) : List Nat → List Nat → Bool :=
  eachOpened fun t B salt E => reads[t]?.any fun r => r.checks S B salt E

/-- The width of message i, from the width of each message. -/
abbrev widthAt (wd : List Nat) (i : Nat) : Nat := wd.getD i 0

/-- The honest prover's private input: the data and salt of each write and the block of each read, by
    their order among the writes and among the reads. -/
structure Witness where
  data : Nat → Nat
  salt : Nat → Nat
  index : Nat → Nat

/-- Blocks carry (encoding, commitment blind, current key), newest first.
    Each read retains its opening under the key in use at that read. -/
structure Held where
  blocks : List (Nat × Nat × Nat × Nat) := []
  writes : Nat := 0
  reads : List (Nat × Nat × Nat) := []

def Held.write (h : Held) (S : Scheme) (plan : Witness) (j σ : Nat) : Held :=
  let E := S.codec.encode σ (plan.data h.writes)
  {h with blocks := (j,E,plan.salt h.writes,σ) :: h.blocks, writes := h.writes + 1}

def Held.rekey (h : Held) (S : Scheme) (j E salt σ τ : Nat) : Held :=
  {h with blocks := (j,S.codec.rekey σ E τ,salt,τ) :: h.blocks}

/-- Open in sample order, retaining repeated draws. -/
def Held.openings (h : Held) : List Nat → Option (List Nat)
  | [] => some []
  | t :: ts => do
    let (B,salt,E) ← h.reads[t]?
    return B :: salt :: E :: (← h.openings ts)

/-- Replay only delivered messages. At a close, discard this pass's reads and keep its blocks. -/
def honestPassesReply (S : Scheme) (plan : Witness) : List (Option Event) → List (List Nat) → Held → Option (List Nat)
  | some (.write _) :: _, [], h => some [S.commit (plan.data h.writes) (plan.salt h.writes)]
  | some (.write j) :: es, _ :: [σ] :: ms, h => honestPassesReply S plan es ms (h.write S plan j σ)
  | some (.rekey j) :: es, [τ] :: ms, h => do
    let (E,salt,σ) ← h.blocks.lookup j
    honestPassesReply S plan es ms (h.rekey S j E salt σ τ)
  | some .read :: _, [], h => some [plan.index h.reads.length]
  | some .read :: _, [[j],[s]], h => do
    let (E,_,σ) ← h.blocks.lookup j
    some [(S.codec.read S.hash σ E s).2]
  | some .read :: es, [j] :: _ :: _ :: ms, h => do
    let (E,salt,σ) ← h.blocks.lookup j
    honestPassesReply S plan es ms {h with reads := h.reads ++ [(S.codec.decode σ E,salt,E)]}
  | none :: _, [[coin]], h => h.openings (S.sample coin h.reads.length)
  | none :: es, _ :: _ :: ms, h => honestPassesReply S plan es ms {h with reads := []}
  | _, _, _ => none

/-- A close follows each pass. -/
def closed (passes : List (List Event)) : List (Option Event) := passes.flatMap fun es => es.map some ++ [none]

def honestReply (S : Scheme) (plan : Witness) (events : List Event) :=
  honestPassesReply S plan (closed [events])

/-- The private inputs: the verifier's coins and the honest prover's plan. -/
inductive Ask : Inputs where
  | coin (v : Party) (width : Nat) : Ask v Message
  | plan (p : Party) : Ask p Witness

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

def encodedReply (S : Scheme) (passes : List (List Event)) {n : Nat} (plan : Witness)
    (args : Fin n → Message) : Option Message :=
  inWords (widthAt (passWidths S.widths passes)) (honestPassesReply S plan (closed passes) · {})
    (List.ofFn args)

def message (S : Scheme) (passes : List (List Event)) (p v : Party)
    (t : Option Reply × (Widths → Nat)) (n : Nat) : Move Ask p v Reply n :=
  match t.1 with
  | some r => .reply r (.plan p) (encodedReply S passes)
  | none => .challenge (.coin v (t.2 S.widths), t.2 S.widths)

def messages (S : Scheme) (passes : List (List Event)) (p v : Party) :
    Interaction Ask p v (Fin 1) (Fin (1 + (pattern passes).length)) Reply :=
  history 0 ((pattern passes).map (message S passes p v)) (by simp)

def test (S : Scheme) (passes : List (List Event)) (xs : List Message) : Bool :=
  acceptsPasses S passes (decs (widthAt (passWidths S.widths passes)) xs.tail) {}

/-- Every pass in order followed by the verifier's test. -/
def passGraph (S : Scheme) (passes : List (List Event)) (p v : Party) : Graph Ask 1 :=
  Interaction.live (messages S passes p v) (test S passes)

/-- A single pass uses the same graph and the same check, starting with empty memory. -/
def graph (S : Scheme) (events : List Event) := passGraph S [events]

def accepts (S : Scheme) (events : List Event) (ms : List (List Nat)) : Bool :=
  acceptsPasses S [events] ms {}

end Constructions.ForcedReads
