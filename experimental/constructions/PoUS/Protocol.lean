import verity.protocols.accounting.memory.PoUS

/-! The messages, the checks as pure functions, and the protocol as one graph of Core's: a chain of
    turns in which each reads every earlier message. Core lacks time only: the attester's clock is its
    private input, read once the reply is there. -/
set_option autoImplicit false
namespace Constructions.PoUS
open Rounds Verity

/-- What a deployment fixes and the checks compute. `decode salt address word` is the payload word a
    memory word holds, `digest` commits to a memory word, `opens c W` says the commitment c opens to the
    payload W. No law is assumed: what a law would exclude, the theorems return. -/
structure Scheme (α : Type) where
  blocks : Nat
  probes : Nat
  /-- The most the attester's clock may advance between an address and its reply. -/
  limit : Nat
  decode : α → Nat → α → Option α
  digest : α → α
  opens : α → List α → Bool
  /-- The width in bits of a word on the wire. -/
  width : Nat

variable {α : Type} [DecidableEq α]

/-- The payload a memory holds under a salt: each word decoded at its address. -/
def payload (S : Scheme α) (salt : α) (M : List α) : Option (List α) :=
  (M.mapIdx fun i x => S.decode salt i x).mapM id

/-- The setup check: the memory has the declared number of words and decodes to a payload that the
    declared commitment opens to. -/
def setupOk (S : Scheme α) (c salt : α) (M : List α) : Bool :=
  M.length == S.blocks && (payload S salt M).any (S.opens c)

/-- The attester's test of one probe, on its two clock readings (at the address, at the reply): the
    reply has the digest of the memory's word at the address, and came within the limit. It holds the
    digests, not the memory. -/
def probeOk (S : Scheme α) (table : List α) (address : Nat) (reply : α) (clock : Nat × Nat) : Bool :=
  table[address]? == some (S.digest reply) && decide (clock.1 ≤ clock.2) && decide (clock.2 ≤ clock.1 + S.limit)

/-- One probe as the checks read it. -/
structure Probe (α : Type) where
  address : Nat
  reply : α
  clock : Nat × Nat

/-- **The check**, on the values of a whole run: setup, the declared number of probes, each probe's
    test against the digests of the memory setup accepted. -/
def accepts (S : Scheme α) (c salt : α) (M : List α) (ps : List (Probe α)) : Bool :=
  setupOk S c salt M && ps.length == S.probes &&
    ps.all fun p => probeOk S (M.map S.digest) p.address p.reply p.clock

/-! The messages. Each is words of one width, low bit first. After the declaration `[c]`: the setup
    `salt :: M`, the verifier's bit, then for each probe `[address]`, `[reply]` and the attester's bit. -/

def word (w n : Nat) : Message := (List.range w).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
def enc (w : Nat) (ws : List Nat) : Message := ws.flatMap (word w)
def decN (w : Nat) : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take w) :: decN w f (m.drop w)
def dec (w : Nat) (m : Message) : List Nat := decN w m.length m

/-- The verifier's setup turn: it goes on only with a memory that passes the setup check. -/
def admit (S : Scheme Nat) : List (List Nat) → Option Message
  | [[c], salt :: M] => if setupOk S c salt M then some [true] else none
  | _ => none

/-- The attester's bit: its test of the probe that the last two messages are, against the digests of
    the memory setup accepted. The test reads that memory through its digests alone. -/
def timely (S : Scheme Nat) (clock : Nat × Nat) (ms : List (List Nat)) : Bool :=
  match ms[1]?, ms[ms.length - 2]?, ms[ms.length - 1]? with
  | some (_ :: M), some [a], some [r] => probeOk S (M.map S.digest) a r clock
  | _, _, _ => false

/-- The verifier's verdict: every probe's bit is there and true. -/
def allTimely (S : Scheme Nat) (ms : List (List Nat)) : Bool :=
  ms.length == 3 + 3 * S.probes && (List.range S.probes).all fun j => ms[5 + 3 * j]? == some [1]

/-- **The honest prover**: its next message after the messages so far. It holds the salt and the
    memory, sends both at setup and reads the word at each address. -/
def honestReply (salt : Nat) (M : List Nat) : List (List Nat) → Option (List Nat)
  | [_] => some (salt :: M)
  | ms => match ms.getLast? with
    | some [a] => M[a]?.map fun x => [x]
    | _ => none

/-- The private inputs: the attester's address coins and clock readings, and what the honest prover
    holds. -/
inductive Ask : Inputs where
  | address (a : Party) : Ask a Message
  | clock (a : Party) : Ask a (Nat × Nat)
  | store (p : Party) : Ask p (Nat × List Nat)

/-- A chain of turns in which each reads every earlier message. Wire 0 is the graph's input. -/
def chain {I : Inputs} : (k : Nat) → List (∀ n, Action I n) → Dataflow (Action I) WireFn (Fin (k+1)) Unit
  | k, [] => .ret fun _ => Fin.last k
  | k, a :: as => .step (a (k+1)) (Vector.ofFn id) (chain (k+1) as)

/-- A message of the prover: the honest one. An arbitrary prover replaces it. -/
def proverTurn (S : Scheme Nat) (p : Party) (n : Nat) : Action Ask n :=
  ⟨p,.ask (.store p),fun st xs => (honestReply st.1 st.2 (xs.map (dec S.width))).map (enc S.width)⟩

def admitTurn (S : Scheme Nat) (v : Party) (n : Nat) : Action Ask n :=
  ⟨v,.none,fun _ xs => admit S (xs.map (dec S.width))⟩

/-- The attester's address: a fresh word. -/
def addressTurn (S : Scheme Nat) (a : Party) (n : Nat) : Action Ask n :=
  ⟨a,.ask (.address a),fun bits _ => if bits.length = S.width then some bits else none⟩

/-- The attester reads its clock once the reply is there, and sends its bit. -/
def testTurn (S : Scheme Nat) (a : Party) (n : Nat) : Action Ask n :=
  ⟨a,.ask (.clock a),fun clock xs => some [timely S clock (xs.map (dec S.width))]⟩

/-- The turns before the verdict: setup, its check, the probes. -/
def turns (S : Scheme Nat) (p a v : Party) : List (∀ n, Action Ask n) :=
  [proverTurn S p,admitTurn S v] ++
    (List.replicate S.probes [addressTurn S a,proverTurn S p,testTurn S a]).flatten

/-- **The protocol as a graph**: setup, the probes one after another, the verdict. -/
def graph (S : Scheme Nat) (p a v : Party) : Graph Ask 1 :=
  chain 0 (turns S p a v ++ [fun _ => .test v fun xs => allTimely S (xs.map (dec S.width))])

/-- Core's own graph of the probes (`Rounds.pous`) at this library's messages. It holds no setup: the
    memory's digests are its input, and each reply reads its address alone. -/
def coreProbes (S : Scheme Nat) (p a v : Party) : Graph Ask 1 :=
  Rounds.pous p a v S.probes (.store p) (fun _ => (.address a,S.width)) (fun _ => .clock a)
    (fun st m => match dec S.width m with
      | [i] => st.2[i]?.map fun x => enc S.width [x]
      | _ => none)
    (fun _ clock xs => match xs.map (dec S.width) with
      | [table,[i],[r]] => probeOk S table i r clock
      | _ => false)

end Constructions.PoUS
