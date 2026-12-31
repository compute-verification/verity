module

public import verity.protocols.accounting.compute.Ticket
public import security.Proofs.Protocols.Execution
public import evidence.Proofs.Reference.Helpers
public import Proofs.Constructions.Bytes
public import PouwPearlPlus.Protocol
public import Proofs.Constructions.PearlPlus.Coins

/-!
# Pearl+ on the ticket and opening graph

Pearl+ is `Rounds.liveTicketAndOpening` with the deployed check as its test. The order of the five steps is Core's:

    salt     = verifier.challenge()                      -- after the declaration: the epoch's coins
    ticket   = prover.commit(salt)                       -- the retained passes' manifests
    sample   = verifier.challenge(after = ticket)
    openings = prover.open(salt, sample)
    verifier.check(declaration, salt, ticket, sample, openings)

`Declaration` is what the check reads in the declaration, `Params` the check's own parameters, `Boundary` how each
message is read, and `accepts` the deployed `check`. `Transcript` records the five messages. `AcceptedRun`
adds the decoded declaration and openings. See `Refines.deployedVerdict_eq` for the verdict against any prover.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus

open Rounds Rounds.Execution
open PouwVerifier.PearlPlus
open Lean (Json)

/-- What the check reads in the declaration: the window record's declared part, its header and the entries that
register the fixed operands (none: the run's operands are declared nowhere, and its accept ties them to nothing), the rounds the passes are, the dropped rounds and
the window's class. -/
structure Declaration where
  window : Option Json := none
  rounds : Option (List Nat) := none
  dropped : List Nat := []
  load : Option LoadClass := none

/-- The check's own parameters, fixed with the graph and declared by no message: the number of samples, and whether the
passes are read as a test instance's, which credits nothing. -/
structure Params where
  draws : Nat
  testInstance : Bool := false

/-- The prover's openings of the tiles asked for, (pass, tile). They may read the ticket's manifests and the plan, as the
deployed opener does. -/
abbrev Opener := List Json → Plan → Nat → Nat → Except String TileOpening

/-- Each message of the graph as the deployed check's value. -/
structure Boundary where
  coins : Message → Option EpochCoins
  manifests : Message → Option (List Json)
  source : Message → Option ByteArray
  opener : Message → Option Opener

/-- A registered value's entry, as a window record holds it. -/
def registered (value : String) (e : TieEntry) : Json :=
  Json.mkObj (("value", .str value) ::
    e.map fun (k, x) => (k, match x with | .str s => .str s | .nat n => .num ⟨n, 0⟩))

/-- A record's entry of value `v`, where that is a string with a tie's prefix. -/
def tieKeyOf (v : Option Json) (e : Json) : Option (String × Json) :=
  match v with
  | some (.str v) => if TIE_PREFIXES.any (fun t => v.startsWith t) then some (v, e) else none
  | _ => none

/-- A record's entry as `tieOf` reads it: its value, where that is a string with a tie's prefix. -/
def tieKey (e : Json) : Option (String × Json) :=
  tieKeyOf (match e with | .obj _ => get? e "value" | _ => none) e

/-- The calls' entries the boundary computes: the deployed `tieEntries` on the ticket's manifests as loaded under the
coins, less any that `tieOf` would read as a fixed operand's. -/
def windowCalls (coins : EpochCoins) (manifests : List Json) (rounds : Option (List Nat)) : List Json :=
  (((do
    let passes ← manifests.mapM fun m => (load coins m).toOption.map (m, ·)
    (tieEntries passes rounds false).toOption).getD []).map fun (v, e) => registered v e).filter fun e =>
      !((tieKey e).any fun (kv : String × Json) => kv.1.startsWith "pearl-b/")

/-- The entries a declaration's record registers. -/
def declaredEntries (declared : Json) : Array Json :=
  match get? declared "registered" with | some (.arr es) => es | _ => #[]

/-- **The window record the check reads, assembled by the boundary.** The declaration carries the record's header and
its fixed operands' entries (`pearl-b/`), all free of the salt. The calls' entries (`pearl-a/`, `pearl-y/`) are computed
here by the deployed `tieEntries` from the ticket's manifests, loaded under the coins (`windowCalls`); nothing the
ticket sends is read as an entry, and no computed entry as a fixed operand's.

**A change to the protocol's boundary, by name: the record is assembled.** A call's entry hashes the salt and holds the
ticket's roots (`Tie.lean:140`, `Tie.lean:141`), so no record with calls precedes the first challenge; and `tieOf`
(`Tie.lean:158`) cannot tell who supplied an entry, so a record joined from entries the ticket sends would accept a fixed
operand first stated after the salt. The deployed record's header also holds the salt; this one omits it, and its digest
is not the deployed record's. -/
def windowOf (declared : Json) (coins : EpochCoins) (manifests : List Json) (rounds : Option (List Nat)) : Json :=
  Json.mkObj [("format", (get? declared "format").getD .null), ("window", (get? declared "window").getD .null),
    ("registered", .arr ((windowCalls coins manifests rounds).toArray ++ declaredEntries declared))]

/-- The deployed check's input: its parameters, the declaration's fields, the salt's coins, the ticket's manifests and
the sample's source, the window record assembled from the declaration's part (`windowOf`). -/
def inputOf (P : Params) (s : Declaration) (coins : EpochCoins) (manifests : List Json) (source : ByteArray) : Input :=
  { coins, manifests, draws := P.draws, source := some source,
    tie := s.window.map (windowOf · coins manifests s.rounds), load := s.load, rounds := s.rounds, dropped := s.dropped,
    testInstance := P.testInstance }

/-- An accepted run's messages as the deployed check read them. -/
structure Decoded (B : Boundary) (P : Params) (s : Declaration) (salt ticket sample openings : Message) where
  coins : EpochCoins
  manifests : List Json
  source : ByteArray
  opener : Opener
  plan : Plan
  salt_eq : B.coins salt = some coins
  ticket_eq : B.manifests ticket = some manifests
  sample_eq : B.source sample = some source
  openings_eq : B.opener openings = some opener
  planned : PouwVerifier.PearlPlus.plan (inputOf P s coins manifests source) = .ok plan
  accept : (check (inputOf P s coins manifests source) (opener manifests plan)).accept = true

/-- The verifier's test: the deployed `check` accepts the decoded messages. -/
def Boundary.accepts (B : Boundary) (P : Params) (s : Declaration) : List Message → Bool
  | [salt, ticket, sample, openings] =>
    (B.coins salt).any fun c => (B.manifests ticket).any fun m => (B.source sample).any fun src =>
      (B.opener openings).any fun o =>
        match plan (inputOf P s c m src) with
        | .ok pl => (check (inputOf P s c m src) (o m pl)).accept
        | .error _ => false
  | _ => false

theorem Boundary.decoded {B : Boundary} {P : Params} {s : Declaration} {salt ticket sample openings : Message}
    (h : B.accepts P s [salt, ticket, sample, openings] = true) :
    Nonempty (Decoded B P s salt ticket sample openings) := by
  obtain ⟨c, hc, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨m, hm, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨src, hs, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨o, ho, h⟩ := (Option.any_eq_true _ _).1 h
  split at h
  · rename_i pl hpl
    exact ⟨⟨c, m, src, o, pl, hc, hm, hs, ho, hpl, h⟩⟩
  · cases h

/-! ## The messages as the real prover's bytes -/

/-- The openings' bytes: the deployed evidence (`Protocol.evidenceOf`) followed by the blobs it names
(`Protocol.opener`). -/
def openerOf (openings : ByteArray) : Option Opener := do
  match ← frames? openings with
  | [] => none
  | e :: blobs =>
    let e ← (Protocol.evidenceOf e).toOption
    some fun manifests pl => Protocol.opener
      { manifests, record := .empty, window := .null, windowDigest := .empty, rounds := none, dropped := [],
        bytes := .empty } e (Core.Blobs.ofArray blobs.toArray) pl

/-- **The deployed boundary.** The first challenge is the verifier's 224 uniform bytes for epoch 0's salt coin and its
hiding bytes (`Coins.ofChallenge?`), from which the boundary derives the coin commitment the deployed check reads; the
prover, holding the challenge, forms the salt coin's opening its manifests carry (`Coins.opening`). The ticket is the
canonical JSON list of the retained passes' manifests, the sample the source of the sample's key, and the openings
`openerOf`'s.

**A change to the protocol's boundary, by name: the challenge reveals the salt coin.** The deployed challenger
publishes the commitment and opens the salt coin after the fixed operands' root; here the prover reads the salt coin at
the first challenge. The check and the bytes a prover sends do not change. The sampling coin's leaf is of zero bytes: no
Pearl+ run opens it, since with no coin record held and no verdict of record the sample's key is `drawKey` of the source
the second challenge gives (`afterTie`, `Check.lean`: `i.source` where `i.held` is `none`), and `PouwCommit.drawCoin` is
not called. -/
def Boundary.bytes : Boundary where
  coins m := do some (.inproc ((← Coins.ofChallenge? (← bytes? m)).commitment 0))
  manifests m := do
    match ← (Core.canonicalJson (← bytes? m)).toOption with
    | .arr ms => if ms.isEmpty then none else some ms.toList
    | _ => none
  source := bytes?
  opener m := do openerOf (← bytes? m)

variable {I : Inputs} {X : Type}

/-- **Pearl+**: Core's five steps, the test the deployed check on what `select` reads in the declaration. -/
def pearl (B : Boundary) (P : Params) (select : Message → Option Declaration) (p v : Party) (witness : I p X)
    (salt sample : I v Message × Nat) (commit : X → Message → Option Message)
    (open_ : X → Message → Message → Option Message) : Protocol (Local I) (Fin 1) Unit :=
  Rounds.liveTicketAndOpening p v witness salt sample commit open_ (onStatement select (B.accepts P))

/-- The five messages of a run, in the order sent. -/
structure Transcript where
  declaration : Message
  salt : Message
  ticket : Message
  sample : Message
  openings : Message

/-- An accepted run of Pearl+: its messages, what `select` reads in its declaration, and the check's reading of them. -/
structure AcceptedRun (B : Boundary) (P : Params) (select : Message → Option Declaration) where
  transcript : Transcript
  declared : Declaration
  selected : select transcript.declaration = some declared
  decoded : Decoded B P declared transcript.salt transcript.ticket transcript.sample transcript.openings

namespace AcceptedRun

variable {B : Boundary} {P : Params} {select : Message → Option Declaration} (r : AcceptedRun B P select)

/-- The deployed check's input and openings in the run. -/
def input : Input := inputOf P r.declared r.decoded.coins r.decoded.manifests r.decoded.source
def opener : Nat → Nat → Except String TileOpening := r.decoded.opener r.decoded.manifests r.decoded.plan

/-- The retained passes the ticket commits, as the check loads them under the salt's coins. -/
def passes : List Pass := r.decoded.plan.passes

end AcceptedRun

end Verity.Constructions.PearlPlus
