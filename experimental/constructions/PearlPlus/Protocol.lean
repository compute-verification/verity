import verity.protocols.accounting.compute.PoUW

/-! Pearl+, which implements proof of useful work: the messages, the verifier's check, and the protocol
    as Core's graph `Rounds.pouw`.

    A prover commits salted matrix products in tiles; the verifier draws tiles by their tickets and
    recomputes them. Core's language lacks no primitive for this form. As `Rounds.pouw` stands, the
    declaration reaches the verifier's turns only. -/
set_option autoImplicit false
namespace Constructions.PearlPlus
open Rounds

/-- A tile of a call: the positions of its rows in the call's activation matrix A, the positions of its
    rows in the fixed operand B, and its tickets, the weight it is drawn with. -/
structure Tile where
  rows : List Nat
  cols : List Nat
  tickets : Nat

/-- What a deployment fixes. Words are natural numbers.

    * `width`: the bits of a word on the wire.
    * `salt coin roots`: the salt, from the first challenge and the declared roots of the fixed operands.
    * `commit`, `path`, `opens domain root position value path`: the Merkle commitment to a sequence of
      values; the check names each tree's domain (`domainA`, `domainB`, `domainT`).
    * `Words`: a tile's words, which are never sent. `digest`: their hash, the tile's leaf.
    * `layout shape`: the tiles of a call of that shape.
    * `product salt rootB shape tile a b`: the tile's words, the salted and noised product of the opened
      rows over the scheme's ring; none when the rows are inadmissible.
    * `rule`, `within`: the per-row rules on a tile's words, and the bound on its inert work.
    * `sample source ticket tickets`: the tickets drawn, each below `tickets`, from the second
      challenge and the ticket's words.

    No law is assumed of any of them. -/
structure Scheme where
  width : Nat
  Words : Type
  salt : Nat → List Nat → Nat
  commit : List (List Nat) → Nat
  path : List (List Nat) → Nat → List Nat
  opens : List Nat → Nat → Nat → List Nat → List Nat → Bool
  digest : Words → Nat
  layout : List Nat → List Tile
  product : Nat → Nat → List Nat → Tile → List (List Nat) → List (List Nat) → Option Words
  rule : List Nat → Tile → Words → Bool
  within : List Nat → Tile → Words → Bool
  sample : Nat → List Nat → Nat → List Nat

/-- One matrix product of the ticket: which fixed operand it reads, by its place in the declaration, the
    root of its activation rows, and its shape. -/
structure Call where
  operand : Nat
  rootA : Nat
  shape : List Nat

/-- The ticket: the root of the transcript, one leaf a tile, and the calls. -/
structure Ticket where
  root : Nat
  calls : List Call

/-- A tile's opening: each row of A and of B as its value and its path, and the leaf's blind and path. -/
structure Opening where
  a : List (List Nat × List Nat)
  b : List (List Nat × List Nat)
  blind : List Nat
  path : List Nat

/-! Words on the wire: `width` bits each, low bit first. A sequence of sequences of words is sent as
    each one's length and then its words. -/

def word (w n : Nat) : Message := (List.range w).map n.testBit
def unword (bs : Message) : Nat := bs.foldr (fun b n => 2 * n + b.toNat) 0
def enc (w : Nat) (ws : List Nat) : Message := ws.flatMap (word w)
def decN (w : Nat) : Nat → Message → List Nat
  | 0, _ => []
  | _+1, [] => []
  | f+1, m => unword (m.take w) :: decN w f (m.drop w)
def dec (w : Nat) (m : Message) : List Nat := decN w m.length m

def framesN : Nat → List Nat → Option (List (List Nat))
  | _, [] => some []
  | 0, _ :: _ => none
  | f+1, n :: ws => if n ≤ ws.length then (framesN f (ws.drop n)).map (ws.take n :: ·) else none
def frames (ws : List Nat) : Option (List (List Nat)) := framesN ws.length ws
def unframes (fs : List (List Nat)) : List Nat := fs.flatMap fun f => f.length :: f

/-- The ticket's words: the transcript root, then each call's operand, root and shape. -/
def Ticket.words (T : Ticket) : List Nat :=
  unframes ([T.root] :: T.calls.map fun c => c.operand :: c.rootA :: c.shape)

def readCall : List Nat → Option Call
  | operand :: rootA :: shape => some ⟨operand, rootA, shape⟩
  | _ => none

def readTicket (ws : List Nat) : Option Ticket :=
  match frames ws with
  | some ([root] :: calls) => (calls.mapM readCall).map (Ticket.mk root)
  | _ => none

def pairs : List (List Nat) → List (List Nat × List Nat)
  | v :: p :: rest => (v, p) :: pairs rest
  | _ => []

/-- An opening's words: the rows of A, the rows of B, each a value and a path, then the leaf's blind
    and path. -/
def Opening.words (o : Opening) : List Nat :=
  unframes ((o.a ++ o.b).flatMap (fun r => [r.1, r.2]) ++ [o.blind, o.path])

/-- Read the opening of a tile of `a` rows of A and `b` rows of B. -/
def readOpening (a b : Nat) (ws : List Nat) : Option Opening :=
  (frames ws).bind fun fs =>
    match fs.drop (2 * a + 2 * b) with
    | [blind, path] => some ⟨pairs (fs.take (2 * a)), pairs ((fs.drop (2 * a)).take (2 * b)), blind, path⟩
    | _ => none

/-- The tiles the ticket lays out, each with its call, in the order of the transcript's leaves. -/
def tiles (S : Scheme) (T : Ticket) : List (Call × Tile) :=
  T.calls.flatMap fun c => (S.layout c.shape).map (Prod.mk c)

/-- Each tile's tickets, and their total. -/
def weights (S : Scheme) (T : Ticket) : List Nat := (tiles S T).map (·.2.tickets)
def total (S : Scheme) (T : Ticket) : Nat := (weights S T).sum

/-- The tile that holds ticket n: tickets are numbered tile after tile. -/
def owner : List Nat → Nat → Nat
  | [], _ => 0
  | w :: ws, n => if n < w then 0 else owner ws (n - w) + 1

/-- The domains of the three trees: a call's activation rows, under the salt; a fixed operand's rows;
    the transcript, under the salt, with the number of its tiles and the declared roots. -/
def domainA (salt : Nat) (c : Call) : List Nat := 0 :: salt :: c.shape
def domainB (c : Call) : List Nat := 1 :: c.operand :: c.shape
def domainT (salt tiles : Nat) (roots : List Nat) : List Nat := 2 :: salt :: tiles :: roots

/-- Values open at the given positions under one root. -/
def opensAll (S : Scheme) (domain : List Nat) (root : Nat) : List Nat → List (List Nat × List Nat) → Bool
  | [], [] => true
  | i :: is, (v, π) :: os => S.opens domain root i v π && opensAll S domain root is os
  | _, _ => false

/-- **The equation of a tile.** Tile u of the ticket belongs to a call whose fixed operand the
    declaration registers under `rootB`; the opened rows of A open at the tile's positions under the
    call's root and those of B under `rootB`; the words are the product of the opened rows under the
    salt; their digest, with the blind, opens at u under the transcript's root; the words keep the
    per-row rules; and `inBound` says whether the tile's inert work is within its bound. -/
def Equation (S : Scheme) (roots : List Nat) (salt : Nat) (T : Ticket) (u : Nat) (o : Opening)
    (inBound : Bool) : Prop :=
  ∃ c g rootB words, (tiles S T)[u]? = some (c, g) ∧ roots[c.operand]? = some rootB ∧
    opensAll S (domainA salt c) c.rootA g.rows o.a = true ∧ opensAll S (domainB c) rootB g.cols o.b = true ∧
    S.product salt rootB c.shape g (o.a.map (·.1)) (o.b.map (·.1)) = some words ∧
    S.opens (domainT salt (tiles S T).length roots) T.root u (S.digest words :: o.blind) o.path = true ∧
    S.rule c.shape g words = true ∧ S.within c.shape g words = inBound

/-- The verifier's check of one drawn tile, on the words sent for it: none when it fails, else
    whether the tile is within its bound. -/
def tileCheck (S : Scheme) (roots : List Nat) (salt : Nat) (T : Ticket) (u : Nat) (ws : List Nat) :
    Option Bool := do
  let (c, g) ← (tiles S T)[u]?
  let rootB ← roots[c.operand]?
  let o ← readOpening g.rows.length g.cols.length ws
  let words ← S.product salt rootB c.shape g (o.a.map (·.1)) (o.b.map (·.1))
  if opensAll S (domainA salt c) c.rootA g.rows o.a && opensAll S (domainB c) rootB g.cols o.b &&
      S.opens (domainT salt (tiles S T).length roots) T.root u (S.digest words :: o.blind) o.path &&
      S.rule c.shape g words
  then some (S.within c.shape g words) else none

/-- The tiles the sample draws under a ticket, from the source of the second challenge. -/
def picks (S : Scheme) (T : Ticket) (source : Nat) : List Nat :=
  (S.sample source T.words (total S T)).map (owner (weights S T))

/-- The verifier's reading of a run, on the words of its messages: for each ticket drawn, in order,
    whether its tile is within its bound; none when the check fails. The salt is the scheme's, of the
    first challenge's coin and the declared roots. A ticket with no tickets fails. -/
def checks (S : Scheme) (roots : List Nat) (coin : Nat) (ticket : List Nat) (source : Nat)
    (openings : List Nat) : Option (List Bool) := do
  let T ← readTicket ticket
  let os ← frames openings
  if 0 < total S T ∧ os.length = (picks S T source).length then
    ((picks S T source).zip os).mapM fun (u, ws) => tileCheck S roots (S.salt coin roots) T u ws
  else none

/-- The verifier's reading of the five messages: their words, `width` bits each. -/
def verdicts (S : Scheme) (d c1 ticket c2 openings : Message) : Option (List Bool) :=
  checks S (dec S.width d) (unword c1) (dec S.width ticket) (unword c2) (dec S.width openings)

/-- **The verifier's check**: every drawn tile was opened and its equation holds. -/
def accepts (S : Scheme) (d c1 ticket c2 openings : Message) : Bool :=
  (verdicts S d c1 ticket c2 openings).isSome

/-- The draws an accepted run found on tiles over their bound: such a tile is credited nothing. -/
def over (S : Scheme) (d c1 ticket c2 openings : Message) : Nat :=
  ((verdicts S d c1 ticket c2 openings).getD []).count false

/-- The honest prover's private input: the rows of each fixed operand, the rows of each call's
    activation matrix with the call's operand and shape, and a blind for each tile's leaf. Every row
    carries its own blind among its words. -/
structure Work where
  operands : List (List (List Nat))
  calls : List (Nat × List Nat × List (List Nat))
  blind : Nat → List Nat

/-- The rows at the given positions. -/
def rowsAt (m : List (List Nat)) (is : List Nat) : List (List Nat) := is.map fun i => m[i]?.getD []

namespace Work

/-- The ticket's calls, and each tile with its call's rows of A and of B. -/
def laid (S : Scheme) (w : Work) : List (Call × Tile × List (List Nat) × List (List Nat)) :=
  w.calls.flatMap fun (operand, shape, a) =>
    (S.layout shape).map fun g => (⟨operand, S.commit a, shape⟩, g, a, w.operands[operand]?.getD [])

/-- Each tile's leaf: the digest of its words and the blind. -/
def leaves (S : Scheme) (w : Work) (salt : Nat) : List (List Nat) :=
  (laid S w).mapIdx fun u (c, g, a, b) =>
    (((S.product salt (S.commit b) c.shape g (rowsAt a g.rows) (rowsAt b g.cols)).map S.digest).getD 0) :: w.blind u

/-- **The honest ticket**: the commitment to every tile's leaf, and the calls. -/
def ticket (S : Scheme) (w : Work) (salt : Nat) : Ticket :=
  ⟨S.commit (leaves S w salt), w.calls.map fun (operand, shape, a) => ⟨operand, S.commit a, shape⟩⟩

/-- **The honest opening** of tile u. -/
def opening (S : Scheme) (w : Work) (salt : Nat) (u : Nat) : Option Opening :=
  (laid S w)[u]?.map fun (_, g, a, b) =>
    ⟨g.rows.map fun i => (a[i]?.getD [], S.path a i), g.cols.map fun j => (b[j]?.getD [], S.path b j),
      w.blind u, S.path (leaves S w salt) u⟩

/-- The declaration: the roots of the fixed operands. -/
def declaration (S : Scheme) (w : Work) : Message := enc S.width (w.operands.map S.commit)

/-- The honest prover's ticket after the first challenge. It holds the declaration it made. -/
def form (S : Scheme) (w : Work) (c1 : Message) : Option Message :=
  some (enc S.width (ticket S w (S.salt (unword c1) (w.operands.map S.commit))).words)

/-- The honest prover's openings after the sample. -/
def openings (S : Scheme) (w : Work) (c1 c2 : Message) : Option Message :=
  let salt := S.salt (unword c1) (w.operands.map S.commit)
  ((picks S (ticket S w salt) (unword c2)).mapM fun u => (opening S w salt u).map Opening.words).map fun os =>
    enc S.width (unframes os)

end Work

/-- The private inputs: the verifier's two challenges and the honest prover's work. -/
inductive Ask : Inputs where
  | salt (v : Party) : Ask v Message
  | sample (v : Party) : Ask v Message
  | work (p : Party) : Ask p Work

/-- The verifier's test on the five messages in order. -/
def test (S : Scheme) : List Message → Bool
  | [d, c1, ticket, c2, openings] => accepts S d c1 ticket c2 openings
  | _ => false

/-- **Pearl+ as Core's graph**: the declaration is the input; the salt's challenge, the ticket, the
    sample's challenge, the openings, the check. The challenges are `saltBits` and `sampleBits` wide.
    The prover's two messages are the honest ones here; an arbitrary prover replaces them. -/
def graph (S : Scheme) (p v : Party) (saltBits sampleBits : Nat) : Graph Ask 1 :=
  Rounds.pouw p v (.work p) (.salt v, saltBits) (.sample v, sampleBits) (Work.form S) (Work.openings S)
    (test S)

end Constructions.PearlPlus
