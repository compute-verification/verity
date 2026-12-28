import constructions.ForcedReads.Codec
import verity.protocols.Composition

/-! Forced memory reads: the messages, the verifier's check, and the protocol as a graph of Core's.

    The prover chooses the interleaving. Core's graphs are static, so the sequence of events is a declared
    parameter here, and only the index a read names is the prover's message. Core can express a
    prover-chosen kind per slot up to a declared capacity (`Dataflow.cond` on a bit the prover sends); what
    it lacks is a loop whose length a party decides during the run. That graph is not built here. -/
set_option autoImplicit false
namespace Verity.ForcedReads
open Rounds

/-- What a deployment fixes: the codec, the function H of a read, the commitment, and which reads a
    sample coin opens (out of the given number of reads). Words are natural numbers. -/
structure Scheme where
  codec : Codec Nat Nat Nat
  hash : Nat → Nat → Nat
  commit : Nat → Nat → Nat
  sample : Nat → Nat → List Nat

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

/-- Words on the wire: 64 bits each, low bit first. -/
def word (n : Nat) : Message := (List.range 64).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
def enc (ws : List Nat) : Message := ws.flatMap word
def decN : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take 64) :: decN f (m.drop 64)
def dec (m : Message) : List Nat := decN m.length m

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
def honest (S : Scheme) (plan : Plan) : List Event → List (List Nat) → Held → Option (List Nat)
  | .write _ :: _, [], h => some [S.commit (plan.data h.writes) (plan.salt h.writes)]
  | .write j :: es, _ :: [σ] :: ms, h => honest S plan es ms
      {h with blocks := (j,plan.data h.writes,plan.salt h.writes,σ) :: h.blocks, writes := h.writes + 1}
  | .rekey j :: es, [σ] :: ms, h => do
    let (B,salt,_) ← h.blocks.lookup j
    honest S plan es ms {h with blocks := (j,B,salt,σ) :: h.blocks}
  | .read :: _, [], h => some [plan.index h.reads.length]
  | .read :: _, [[j],[s]], h => do
    let (B,_,σ) ← h.blocks.lookup j
    some [S.hash s (S.codec.encode σ B)]
  | .read :: es, [j] :: _ :: _ :: ms, h => do
    let (B,salt,σ) ← h.blocks.lookup j
    honest S plan es ms {h with reads := h.reads ++ [(B,salt,S.codec.encode σ B)]}
  | [], [[coin]], h => ((S.sample coin h.reads.length).mapM fun t =>
      h.reads[t]?.map fun (B,salt,E) => [B,salt,E]).map List.flatten
  | _, _, _ => none

/-- The private inputs: the verifier's coins and the honest prover's plan. -/
inductive Ask : Inputs where
  | coin (v : Party) : Ask v Message
  | plan (p : Party) : Ask p Plan

/-- A chain of turns in which each reads every earlier message. Wire 0 is the graph's input. -/
def chain {I : Inputs} : (k : Nat) → List (∀ n, Action I n) → Dataflow (Action I) WireFn (Fin (k+1)) Unit
  | k, [] => .ret fun _ => Fin.last k
  | k, a :: as => .step (a (k+1)) (Vector.ofFn id) (chain (k+1) as)

/-- A message of the prover: the honest one. An arbitrary prover replaces it. -/
def proverTurn (S : Scheme) (events : List Event) (p : Party) (n : Nat) : Action Ask n :=
  ⟨p,.ask (.plan p),fun plan xs => (honest S plan events (xs.tail.map dec) {}).map enc⟩

/-- A coin of the verifier: 64 fresh bits. -/
def coinTurn (v : Party) (n : Nat) : Action Ask n :=
  ⟨v,.ask (.coin v),fun bits _ => if bits.length = 64 then some bits else none⟩

/-- **The protocol as a graph**: the events' messages, the sample coin, the openings, the verdict. -/
def graph (S : Scheme) (events : List Event) (p v : Party) : Graph Ask 1 :=
  chain 0 ((turns events).map (fun prover => if prover then proverTurn S events p else coinTurn v) ++
    [fun _ => .test v fun xs => accepts S events (xs.tail.map dec)])

end Verity.ForcedReads
