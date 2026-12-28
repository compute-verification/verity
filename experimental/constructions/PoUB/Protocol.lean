import verity.protocols.Composition

/-! Proof of useful bandwidth by sketch receipts: the messages, the verifier's check, and the protocol
    as one graph of Core's.

    A session is a declared number of windows over one registered store. In window t the attester
    releases a challenge, the prover sends one root for each pass it claims (it picks how many), the
    attester releases the next window's challenge and then the window's closing coin, and the prover
    opens the receipts the coin samples. The attester closes the log; the verifier decides. Every
    window has the same four messages, so the last is followed by a challenge that nothing reads.

    Core's `Rounds.poub` is one window (seed, receipt, position, opening, test) and returns only its
    bit. What Core lacks is a window that takes the previous window's last root and the coins so far
    as inputs and returns its own last root, so that windows compose in sequence. The graph here is
    a chain of turns in which each reads every earlier message. -/
set_option autoImplicit false
namespace Constructions.PoUB
open Verity Rounds

/-- What a deployment fixes. Words are natural numbers. `seed challenge pass previousRoot` is a pass's
    seed; `sketch seed data` the sketch of a unit's data; `receipt seed unit sketch` the receipt;
    `inStore root unit data path` and `inPass seed root position receipt path` check an opening of
    the store's and of a pass's commitment, a pass's under its seed; `sample coin receipts samples` is the positions a closing coin
    draws; `close` is the attester's device on its log and `closes` the check of its tag. No law is
    assumed of any of them: the store's binding is returned as a break (`Sound.lean`) and the
    sampler's fairness is the headline's named hypothesis (`Headline.lean`). -/
structure Scheme where
  seed : Nat → Nat → Nat → Nat
  sketch : Nat → Nat → Nat
  receipt : Nat → Nat → Nat → Nat
  inStore : Nat → Nat → Nat → Nat → Bool
  inPass : Nat → Nat → Nat → Nat → Nat → Bool
  sample : Nat → Nat → Nat → List Nat
  close : List (List Nat) → Nat
  closes : List (List Nat) → Nat → Bool
  width : Nat
  coinWidth : Nat

/-- The declaration, fixed before any coin: the number of windows, the samples a window draws, the
    fewest passes and the most receipts a window may hold, the units pass i of window t reads in
    order, the store's root, and the root before the first pass. -/
structure Session where
  windows : Nat
  samples : Nat
  minPasses : Nat
  cap : Nat
  plan : Nat → Nat → List Nat
  storeRoot : Nat
  start : Nat

/-! The messages in order: the first challenge; for each window its roots, the next window's
    challenge, its closing coin, its openings; the attester's close. Window t's challenge is message
    0 or 4t − 2. -/

def rootsIx (t : Nat) : Nat := 4 * t + 1
def challengeIx (t : Nat) : Nat := 4 * t - 2
def closingIx (t : Nat) : Nat := 4 * t + 3
def openingsIx (t : Nat) : Nat := 4 * t + 4

/-- Who sends each message: the attester a coin, the prover, the attester its close. -/
inductive Kind where
  | coin
  | prover
  | close
  deriving DecidableEq, Repr

/-- The sender of message i of a session of n windows. -/
def kindAt (n i : Nat) : Kind :=
  if i = 4 * n + 1 then .close else if i % 4 = 1 ∨ (i % 4 = 0 ∧ i ≠ 0) then .prover else .coin

def kinds (n : Nat) : List Kind := (List.range (4 * n + 2)).map (kindAt n)

/-- Window t as the verifier reads it from the words of every message: its challenge, the root before
    its first pass, its roots, its closing coin and its openings. -/
structure Window where
  challenge : Nat
  previous : Nat
  roots : List Nat
  coin : Nat
  openings : List Nat

def window (D : Session) (ms : List (List Nat)) (t : Nat) : Window where
  challenge := (ms.getD (challengeIx t) []).headD 0
  previous := if t = 0 then D.start else (ms.getD (rootsIx (t-1)) []).getLastD D.start
  roots := ms.getD (rootsIx t) []
  coin := (ms.getD (closingIx t) []).headD 0
  openings := ms.getD (openingsIx t) []

/-- The number of receipts of each pass of window t when it has k passes. -/
def lengths (D : Session) (t k : Nat) : List Nat := (List.range k).map fun i => (D.plan t i).length

/-- The receipts of window t when it has k passes. -/
def size (D : Session) (t k : Nat) : Nat := (lengths D t k).sum

/-- The pass and the position in it of a window's u-th receipt. -/
def place : List Nat → Nat → Option (Nat × Nat)
  | [], _ => none
  | n :: ns, u => if u < n then some (0,u) else (place ns (u - n)).map fun (i,p) => (i+1,p)

/-- A receipt as the verifier sees it: its pass's seed and root, its position and the unit there. -/
structure Receipt where
  seed : Nat
  root : Nat
  position : Nat
  unit : Nat
  deriving DecidableEq, Repr

/-- The u-th receipt of window t. Pass i's seed is of the window's challenge, i, and the root sent
    before pass i's: the previous pass's, or the root before the window. -/
def receiptAt (S : Scheme) (D : Session) (t : Nat) (w : Window) (u : Nat) : Option Receipt := do
  let (i,p) ← place (lengths D t w.roots.length) u
  let g ← (D.plan t i)[p]?
  let root ← w.roots[i]?
  some ⟨S.seed w.challenge i ((w.previous :: w.roots).getD i 0),root,p,g⟩

/-- **The relation of a receipt**: the data is on the store's root at the receipt's unit, and the
    receipt of the unit's sketch under the pass's seed is on the pass's root at the position. -/
def Receipt.Holds (S : Scheme) (D : Session) (r : Receipt) (data : Nat) : Prop :=
  (∃ path, S.inStore D.storeRoot r.unit data path = true) ∧
  ∃ path, S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed data)) path = true

/-- What the verifier computes on an opened receipt. -/
def Receipt.checks (S : Scheme) (D : Session) (r : Receipt) (data storePath passPath : Nat) : Bool :=
  S.inStore D.storeRoot r.unit data storePath &&
    S.inPass r.seed r.root r.position (S.receipt r.seed r.unit (S.sketch r.seed data)) passPath

theorem Receipt.holds_of_checks {S : Scheme} {D : Session} {r : Receipt} {data sp pp : Nat}
    (ok : r.checks S D data sp pp = true) : r.Holds S D data := by
  simp only [Receipt.checks,Bool.and_eq_true] at ok
  exact ⟨⟨sp,ok.1⟩,pp,ok.2⟩

/-- The openings of the sampled receipts, in the sample's order: the unit's data, its path to the
    store's root and the receipt's path to its pass's root, a word each. -/
def opened (S : Scheme) (D : Session) (at_ : Nat → Option Receipt) : List Nat → List Nat → Bool
  | [], [] => true
  | u :: us, data :: sp :: pp :: ws => ((at_ u).any fun r => r.checks S D data sp pp) && opened S D at_ us ws
  | _, _ => false

/-- The verifier's check of window t: enough passes, no more receipts than the cap, and every receipt
    the closing coin samples opened. -/
def windowOk (S : Scheme) (D : Session) (t : Nat) (w : Window) : Bool :=
  decide (D.minPasses ≤ w.roots.length) && decide (size D t w.roots.length ≤ D.cap) &&
    opened S D (receiptAt S D t w) (S.sample w.coin (size D t w.roots.length) D.samples) w.openings

/-- **The verifier's check**, on the words of every message in order: the attester's close is of the
    messages before it, and every window passes. -/
def accepts (S : Scheme) (D : Session) (ms : List (List Nat)) : Bool :=
  decide (ms.length = 4 * D.windows + 2) && S.closes ms.dropLast ((ms.getLast?.getD []).headD 0) &&
    (List.range D.windows).all fun t => windowOk S D t (window D ms t)

/-! Words on the wire: w bits each, low bit first; a message is words of one width. -/

def word (w n : Nat) : Message := (List.range w).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
def enc (w : Nat) (ws : List Nat) : Message := ws.flatMap (word w)
def decN (w : Nat) : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take w) :: decN w f (m.drop w)
def dec (w : Nat) (m : Message) : List Nat := decN w m.length m

/-- The width of the words of message i: a closing coin is one word of the coin's width. -/
def widthAt (S : Scheme) (i : Nat) : Nat := if i % 4 = 3 then S.coinWidth else S.width

/-- The words of the messages so far, each read at its own width. -/
def decs (S : Scheme) (ms : List Message) : List (List Nat) :=
  ms.mapIdx fun i m => dec (widthAt S i) m

/-- The number of the coin that message i is, among the attester's coins. -/
def coinNo (i : Nat) : Nat := (i + 1) / 2

/-- The private inputs: the attester's coins by their number, and the prover's program, its next message's words from
    the words of the messages so far. An arbitrary prover replaces the program. -/
inductive Ask : Inputs where
  | coin (a : Party) (number width : Nat) : Ask a Message
  | program (p : Party) : Ask p (List (List Nat) → Option (List Nat))

/-- A chain of turns in which each reads every earlier message. Wire 0 is the graph's input. -/
def chain {I : Inputs} : (k : Nat) → List (∀ n, Action I n) → Dataflow (Action I) WireFn (Fin (k+1)) Unit
  | k, [] => .ret fun _ => Fin.last k
  | k, a :: as => .step (a (k+1)) (Vector.ofFn id) (chain (k+1) as)

/-- One turn: a coin is fresh bits of its message's width; the prover's message is its program's; the
    close is the attester's device on the words of every message so far. The turn reads the graph's
    input and the n − 1 messages before it. -/
def Kind.action (S : Scheme) (p a : Party) : Kind → (n : Nat) → Action Ask n
  | .coin, n => ⟨a,.ask (.coin a (coinNo (n-1)) (widthAt S (n-1))),fun bits _ =>
      if bits.length = widthAt S (n-1) then some bits else none⟩
  | .prover, _ => ⟨p,.ask (.program p),fun f xs =>
      (f (decs S xs.tail)).map (enc (widthAt S xs.tail.length))⟩
  | .close, _ => ⟨a,.none,fun _ xs => some (enc S.width [S.close (decs S xs.tail)])⟩

/-- The turns before the verdict. -/
def moves (S : Scheme) (p a : Party) (ks : List Kind) : List (∀ n, Action Ask n) :=
  ks.map (Kind.action S p a)

/-- **The protocol as a graph**: every message in order, then the verifier's verdict. -/
def graph (S : Scheme) (D : Session) (p a v : Party) : Graph Ask 1 :=
  chain 0 (moves S p a (kinds D.windows) ++ [fun _ => .test v fun xs => accepts S D (decs S xs.tail)])

end Constructions.PoUB
