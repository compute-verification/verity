/-
What the memory attester's three runs as specs share (`PousVerifier.RunSpec`, `MemoryAttester.WipeSpec`,
`Poub.P2RunSpec`): its coins and its commitment to them before their first use, and the verifier's refusals of a
record the attester signed as ended late and of challenges that do not open under that commitment.
-/
module

public import MemoryAttester.Protocol
meta import MemoryAttester.Protocol

@[expose] public section

namespace MemoryAttester

open Lean (Json)
open Flock

/-- The verifier's refusal of a run whose record the memory attester signed as ended late: a timed answer reached the
attester past its limit on the attester's clock, and the attester challenged nothing after it. -/
def LATE_REFUSED : String := "the memory attester signed its record of a late answer"

/-- `LATE_REFUSED` for the timed round `round`, which the attester sent at `sendNs` and received the answer to at
`receiptNs`, on its clock. -/
def late (round : Nat) (sendNs receiptNs : Int) : String :=
  s!"{LATE_REFUSED}: round {round}, sent at {sendNs} ns and answered at {receiptNs} ns"

/-! The session id each run is under, derived as the served memory attester derives an audit's
(`challenger_session.session_id`), so that its session log, which refuses an id it has used, refuses a second session of
one audit on one commitment. -/

def SESSION_ID_TAG : ByteArray := "verity-pous/memory-challenger/session-id/v1".toUTF8.push 0

/-- The bytes of an audit's binding, and of the commitment a session id takes. -/
def AUDIT_BYTES : Nat := 64

/-- The bytes of the salt a session id takes. -/
def ID_SALT_BYTES : Nat := 24

/-- The first 32 bytes of `SHA-512(SESSION_ID_TAG ‖ audit ‖ commitment ‖ salt)`: the id of `audit`'s session on
`commitment` under `salt`. -/
def sessionId (audit commitment salt : ByteArray) : V ByteArray := do
  if audit.size != AUDIT_BYTES || commitment.size != AUDIT_BYTES || salt.size != ID_SALT_BYTES then
    throw s!"a session id takes an audit's binding and a commitment of {AUDIT_BYTES} bytes and a salt of {ID_SALT_BYTES}"
  pure ((Sha512.hash (SESSION_ID_TAG ++ audit ++ commitment ++ salt)).extract 0 32)

/-- What the attester's `SIGN` is handed: the session id, then the audit's binding, the commitment and the salt the id
is derived from, then the record's digest. -/
def signing (id audit commitment salt digest : ByteArray) : ByteArray := id ++ audit ++ commitment ++ salt ++ digest

/-! The memory attester's coins, PoUS's construction (`CoinTree`): a source its challenges derive from, and a coin tree
over them under a key and a salt per coin, all fresh bytes it flips itself. It commits to the tree's root before its
first challenge, and opens each challenge it used under it after its last. -/

/-- The bytes the attester's challenges derive from. -/
def SOURCE : Nat := 64

/-- The fresh bytes the attester flips for `k` coins: their source, the coin tree's key, and a salt for each coin. -/
def coinBytes (k : Nat) : Nat := SOURCE + HM96.keyBytes + k * HM96.saltBytes

structure Coins where
  source : ByteArray
  key : ByteArray
  salts : Array ByteArray

/-- The coins in the first `coinBytes k` of `bytes`. -/
def Coins.of (k : Nat) (bytes : ByteArray) : Coins :=
  let saltsAt := SOURCE + HM96.keyBytes
  let key := bytes.extract SOURCE saltsAt
  let top := HM96.keyBytes - 1
  { source := bytes.extract 0 SOURCE
    -- a coin tree's key has its top bit zero (`checkKey`)
    key := key.set! top (key.get! top &&& 0x7f)
    salts := (Array.range k).map fun j =>
      bytes.extract (saltsAt + j * HM96.saltBytes) (saltsAt + (j + 1) * HM96.saltBytes) }

/-- What the attester sends before its first challenge: the root of its coin tree over the session's `k` challenges,
each one of `blocks`, and the tree's key. -/
structure CoinCommitment where
  session : ByteArray
  root : ByteArray
  key : ByteArray
  blocks : Nat
  k : Nat
  deriving BEq, Inhabited

def CoinCommitment.toJson (c : CoinCommitment) : Json :=
  Json.mkObj [("blocks", Lean.toJson c.blocks), ("coin_key", .str (hexOf c.key)), ("coin_root", .str (hexOf c.root)),
    ("k", Lean.toJson c.k), ("session", .str (hexOf c.session))]

def CoinCommitment.ofJson : Json → V CoinCommitment :=
  exactly (fun j => do
    let ctx := "coins"
    pure ⟨← hexField j "session" ctx, ← hexField j "coin_root" ctx, ← hexField j "coin_key" ctx,
      ← J.nat j "blocks" ctx, ← J.nat j "k" ctx⟩)
    CoinCommitment.toJson

/-- The coin tree over the challenges `indices` of `session`, each one of `blocks`, and the commitment to it. -/
def Coins.commit (c : Coins) (session : ByteArray) (blocks : Nat) (indices : Array Nat) :
    V (CoinTree × CoinCommitment) := do
  let tree ← CoinTree.make session blocks indices c.key c.salts
  pure (tree, ⟨session, tree.root, c.key, blocks, indices.size⟩)

/-- The index a challenge's bytes name, big-endian. -/
def indexOf (challenge : ByteArray) : Nat := challenge.foldl (fun n b => 256 * n + b.toNat) 0

/-- The opening of challenge `j` under `tree`, at the index the attester sent, `used`. -/
def CoinTree.openingAt (tree : CoinTree) (j used : Nat) : CoinOpening := { tree.opening j with index := used }

/-- The verifier's refusal of challenges that do not open, in order, under the attester's commitment to its coins. -/
def UNOPENED : String := "the memory attester's challenges do not open under its commitment to its coins"

/-- `UNOPENED` unless the `openings` open challenges `0, 1, …` of `c`'s session, in order, under `c`. -/
def opened (c : CoinCommitment) (openings : Array CoinOpening) : V Unit :=
  if (openings.zipIdx.all fun (o, j) =>
      o.j == j && SessionCoins.verify c.session c.root c.key c.blocks c.k o.j o.index o.salt o.path) then pure ()
  else throw UNOPENED

def openingsJson (openings : Array CoinOpening) : Json := .arr (openings.map CoinOpening.toJson)

def openingsOf (j : Json) : V (Array CoinOpening) := do (← J.asArr j "openings").mapM CoinOpening.ofJson

/-! The coins open under their commitment at the index sent, and at no other. -/

private def filled (n : Nat) (b : UInt8) : ByteArray := ⟨Array.replicate n b⟩

private def committed : V (CoinTree × CoinCommitment) :=
  (Coins.of 2 (filled (coinBytes 2) 3)).commit (filled 32 5) 4 #[1, 3]

private def refusal : V Unit → Option String
  | .error why => some why
  | .ok _ => none

#guard match committed with
  | .ok (t, c) => (opened c #[t.openingAt 0 1, t.openingAt 1 3]).isOk && (opened c #[t.openingAt 0 1]).isOk
  | .error _ => false
#guard match committed with
  | .ok (t, c) => refusal (opened c #[t.openingAt 0 2]) == some UNOPENED &&
    refusal (opened c #[t.openingAt 1 3]) == some UNOPENED
  | .error _ => false
#guard indexOf (Flock.be64 300) == 300
#guard ((sessionId (filled 64 1) (filled 64 2) (filled 24 3)).map hexOf).toOption ==
  some "dc5b4361a4569e0e7ea82ddc5a9a90d0385830baf2a03d09ce923121db84fd1d"
#guard match committed with
  | .ok (_, c) => (CoinCommitment.ofJson c.toJson).toOption == some c
  | .error _ => false

end MemoryAttester
