/-
PoUB-P2's run as a spec: the memory attester runs the bandwidth session over PoUS's store window by window and signs
its log, the prover relays the case, and the verifier's last round is the session's check (`P2Protocol`) at the run's
id.
-/
module

public import Poub.P2Protocol
public import MemoryAttester.Session
meta import Poub.P2Protocol
meta import MemoryAttester.Session

@[expose] public section

namespace Poub.P2RunSpec

open Lean (Json ToJson toJson)
open Flock
open MemoryAttester (Coins CoinCommitment coinBytes indexOf opened openingsJson openingsOf sessionId signing UNOPENED)
open Core (Party Held Message Order Spec Hosted)

/-- The memory attester. -/
def ATTESTER : Party := .attester "memory"

/-! The device's functions the spec names. The prover's: `RUN` is handed the hold line and a run line and gives the
root line of that pass; `OPEN` is handed an open line and gives the openings line of the samples it names. The
attester's: `SIGN` is handed the run's id, what it is derived from and the close record (`MemoryAttester.signing`),
and gives its signature of the id and the close record, as `{"public_key", "scheme", "signature"}`, once its session
log takes the id. -/

def RUN : String := "run"

def OPEN : String := "open"

def SIGN : String := "sign"

structure Params where
  notBeforeNs : Nat
  /-- The root of `C*` PoUS's setup published. -/
  storeRoot : ByteArray
  /-- The memory attesters' keys the check accepts a close under. -/
  trusted : Array ByteArray
  /-- The registration file, canonical JSON, of PoUS's setup (`registrationOf`): the session's commitment. -/
  registration : ByteArray
  /-- The session's parameters, which the attester holds the request to. -/
  auditor : P2Session.Auditor
  /-- The audit's binding, the auditor's: the run's id is derived from it and the registration (`idOf`). -/
  audit : ByteArray

def hexAt (j : Json) (k : String) : V ByteArray := do unhex (← J.str j k "params")

/-- The sketch-sha512 rows a registration of PoUS's setup takes (`p2_parties.registration_of_setup`). -/
def SETUP_ROWS : Nat := 16

/-- The registration file of PoUS's setup on `node`, as `p2_parties.registration_of_setup` registers it: the store at
the point and segments of PoUS's `point` (its `params`), the `setup`'s commitment and salt, its root as the store's,
sketch-sha512's `SETUP_ROWS` rows, and its digest; refused where `P2.Registration.make?` refuses those. -/
def registrationOf (node : ByteArray) (point setup : Json) : V ByteArray := do
  let q ← J.get point "params" "params.point"
  let field (k : String) : V ByteArray := do unhex (← J.str setup k "params.setup")
  let nat (k : String) : V Nat := J.nat q k "params.point.params"
  let reg ← P2.Registration.make? node (← nat "w") (← nat "c0") P2.EXPANDER (← nat "blocks_per_segment")
    (← nat "segments")
    (← field "commitment") (← field "salt") (← field "root") SETUP_ROWS
  pure (← canon (Json.mkObj [("blocks_per_segment", toJson reg.blocksPerSegment), ("c0", toJson P2.C0),
    ("commitment", .str (hexOf reg.commitment)), ("digest", .str (hexOf reg.digest)), ("expander", .str P2.EXPANDER),
    ("node", .str (hexOf reg.node)), ("root", .str (hexOf reg.root)), ("rows", toJson reg.rows),
    ("salt", .str (hexOf reg.salt)), ("segments", toJson reg.segments), ("w", toJson P2.W)])).toUTF8

/-- The verifier's parameters: the auditor's, which hold PoUS's setup and point beside the node, from which the
registration (`registrationOf`) and the store's root are derived, so PoUB's session is on the store PoUS set up. -/
def decodeParams (j : Json) : V Params := do
  let setup ← J.get j "setup" "params"
  pure { notBeforeNs := ← J.nat j "not_before_ns" "params"
         storeRoot := ← unhex (← J.str setup "root" "params.setup")
         trusted := ← (← J.arr j "trusted" "params").mapM fun k => do unhex (← J.asStr k "params.trusted")
         registration := ← registrationOf (← hexAt j "node") (← J.get j "point" "params") setup
         auditor := ← P2Session.Auditor.ofJson (← J.get j "auditor" "params"), audit := ← hexAt j "audit" }

/-- The run's id: the audit's on the registration's digest under PoUS's salt the registration names
(`MemoryAttester.sessionId`). -/
def idOf (pp : Params) : V ByteArray := do
  let h ← P2Session.heldOf pp.registration
  sessionId pp.audit h.reg.digest h.reg.salt

/-- What a place of the order holds. Window `t`'s first run starts it and its boundary follows its last root; window
`t`'s samples are opened after window `t + 1`'s first root, the last window's after its deadline. -/
inductive Kind where
  | id
  | coins
  | hold
  | commit
  | run (t i : Nat)
  | root (t i : Nat)
  | boundary (t : Nat)
  | opening (t : Nat)
  | openings (t : Nat)
  | record
  | signature
  | evidence
  | opened
  deriving BEq, Inhabited, Repr

def layout (a : P2Session.Auditor) : Array Kind := Id.run do
  let mut out : Array Kind := #[.id, .coins, .hold, .commit]
  for t in [0:a.windows] do
    for i in [0:a.passes] do
      out := (out.push (.run t i)).push (.root t i)
      if i == 0 && t > 0 then out := (out.push (.opening (t - 1))).push (.openings (t - 1))
    out := out.push (.boundary t)
  out := (out.push (.opening (a.windows - 1))).push (.openings (a.windows - 1))
  out ++ #[.record, .signature, .evidence, .opened]

def placeOf (a : P2Session.Auditor) (k : Kind) : Nat := ((layout a).findIdx? (· == k)).getD 0

def ID_AT : Nat := 0

def COINS_AT : Nat := 1

def HOLD_AT : Nat := 2

def COMMIT_AT : Nat := 3

def RUN_ID : Nat := 32

/-- The attester's secret, from which each challenge and each sample's coins are derived, is its coins' source
(`MemoryAttester.Coins`): it commits to the secret's words before the first challenge and opens them after its
signature. -/
def WORDS : Nat := MemoryAttester.SOURCE / 8

/-- A word of the secret is any 64-bit value. -/
def WORD_VALUES : Nat := 2 ^ 64

/-- The most bytes a root's line may be. -/
def ROOT_LINE : Nat := 256

/-! The attester's coins, as `p2_parties.Challenger` takes them from its secret (`coins.local` on `period._Stream`):
the stream is SHA-512 in counter mode over its base, and the challenger takes each coin's 64 bytes and its 192-byte
salt from it in turn, the W challenges first and then each window's sample of `Session.sampleCoins` coins. -/

def STREAM_DOMAIN : ByteArray := "verity/remote-bandwidth-period/challenger/v1".toUTF8.push 0

def WINDOW_DOMAIN : ByteArray := "verity/remote-bandwidth/window/v1".toUTF8.push 0

/-- The stream's blocks each coin takes: its 64 bytes and its salt's 192. -/
def COIN_BLOCKS : Nat := 4

def streamBase (node secret : ByteArray) : ByteArray := sha512 (STREAM_DOMAIN ++ node ++ secret)

/-- The attester's secret, its coins' source. -/
def secretOf (held : Held) : ByteArray := (Coins.of WORDS (held.bytes COINS_AT)).source

/-- The secret's words, big-endian, each a coin the attester commits to. -/
def words (secret : ByteArray) : Array Nat :=
  (Array.range WORDS).map fun w => indexOf (secret.extract (8 * w) (8 * w + 8))

/-- The attester's coin tree over its secret's words, under the run's id, and its commitment to it. -/
def coined (held : Held) : V (MemoryAttester.CoinTree × CoinCommitment) :=
  (Coins.of WORDS (held.bytes COINS_AT)).commit (held.bytes ID_AT) WORD_VALUES (words (secretOf held))

/-- The challenger's coin at position `p` of its layout, whole. -/
def coinAt (base : ByteArray) (p : Nat) : ByteArray := sha512 (base ++ Flock.be64 (COIN_BLOCKS * p).toUInt64)

def challenge (base : ByteArray) (t : Nat) : ByteArray := coinAt base t

/-- Window `t`'s sample's coins, whole, in order. -/
def sample (a : P2Session.Auditor) (base : ByteArray) (t : Nat) : ByteArray :=
  let m := Session.sampleCoins a.samples 1
  (List.range m).foldl (fun out j => out ++ coinAt base (a.windows + t * m + j)) .empty

/-- R, the root chal_0 is released after (`coins.window_root` at the session's index 0). -/
def windowRoot (digest : ByteArray) : ByteArray := sha512 (WINDOW_DOMAIN ++ digest ++ Flock.be64 0)

def text (j : Json) : V ByteArray := do pure (← canon j).toUTF8

def line (key : String) (v : Json) : ByteArray := ((Json.mkObj [(key, v)]).compress ++ "\n").toUTF8

/-- The prover's request: the registration's node and the auditor's session. -/
def requestJ (a : P2Session.Auditor) (h : P2Session.Held) : Json :=
  Json.mkObj (("node", .str (hexOf h.reg.node)) :: P2Session.SESSION_KEYS.map fun (k, f) => (k, toJson (f a)))

def eventJ (kind : String) (now : Nat) (t : Option Nat) (coin : Option ByteArray) : Json :=
  Json.mkObj [("coin", (coin.map fun c => Json.str (hexOf c)).getD .null), ("op", "p2_event"),
    ("event", Json.mkObj ([("kind", Json.str kind), ("now", toJson now)] ++ (t.map fun t => [("t", toJson t)]).getD []))]

/-- The log the attester keeps and signs, from what it holds: each entry `P2Protocol` replays, its clock's readings
its own timestamps (a window's start or boundary when it sent the message, a root when it received it), and its coins
those its secret gives. -/
def entries (a : P2Session.Auditor) (h : P2Session.Held) (held : Held) : Array Json := Id.run do
  let base := streamBase h.reg.node (secretOf held)
  let kinds := layout a
  let mut out := #[]
  for k in [0:held.size] do
    if let some e := held[k]?.join then
      match kinds[k]? with
      | some (.run 0 0) => out := out.push (eventJ "start" e.time none (some (challenge base 0)))
      | some (.root t i) =>
        out := out.push (Json.mkObj [("i", toJson i), ("line", .str (hexOf e.bytes)), ("now", toJson e.time),
          ("op", "p2_root"), ("t", toJson t)])
      | some (.boundary t) =>
        out := out.push (eventJ "boundary" e.time none
          (if t + 1 < a.windows then some (challenge base (t + 1)) else none))
      | some (.opening t) => out := out.push (eventJ "close" e.time (some t) (some (sample a base t)))
      | some (.openings t) =>
        out := out.push (Json.mkObj [("line", .str (hexOf e.bytes)), ("op", "p2_openings"), ("t", toJson t)])
      | _ => pure ()
  out

def REJECTED : String := "poub-p2: the attester's session rejected the run"

def REFUSED : String := "poub-p2: the attester's session refused an event"

def rejected (f : Session.Failed) : String :=
  s!"{REJECTED}: {f.failure.name} at window {f.window}{(f.at?.map fun (i, q) => s!", sample [{i}, {q}]").getD ""}"

/-- One entry of the log through the session, as the verifier's process answers it (`P2Protocol.step`): refused by
name where the process refuses it, the session after it otherwise. -/
def advance (h : P2Session.Held) (s : Session.State) : P2Protocol.Op → V Session.State
  | .event e coin => do
    let read := match e with
      | .close .. => id
      | _ => (·.extract 0 Codec.COIN_BYTES)
    match ← Verifier.eventOn 2 1 s e (coin.map read) with
    | (.refused why, _) => throw s!"{REFUSED}: {why}"
    | (_, s) => pure s
  | .root t i now l =>
    match P2Session.receive h s t i l now with
    | (.refused why, _) => throw s!"{REFUSED}: {why}"
    | (_, s) => pure s
  | .openings t l =>
    match P2Session.verify P2Protocol.CHUNK h s t l with
    | (.refused why, _) => throw s!"{REFUSED}: {why}"
    | (_, s) => pure s
  | .fail => pure (P2Session.fail s).2

/-- The session as the attester holds it: its store (`P2Session.heldOf`), the request held to the auditor's session,
and its log replayed (`advance`) through the entry it rejected, if one: the log it signs is that far, as
`p2_parties.Verifier` ends a rejected session and signs its close. -/
structure Running where
  held : P2Session.Held
  state : Session.State
  log : Array Json
  base : ByteArray

def session (pp : Params) (held : Held) : V Running := do
  let h ← P2Session.heldOf pp.registration
  let params ← P2Session.requestOf h pp.auditor (requestJ pp.auditor h)
  let all := entries pp.auditor h held
  let mut s := P2Session.init h params (Array.replicate (2 * params.windows) .empty) pp.notBeforeNs
  let mut n := 0
  for e in all do
    if s.failed.isSome then break
    s ← advance h s (← P2Protocol.lineOf e).op
    n := n + 1
  pure ⟨h, s, all.extract 0 n, streamBase h.reg.node (secretOf held)⟩

/-- Whether the session `r` was rejected: the attester then challenges and samples nothing more. -/
def Running.ended (r : Running) : Bool := r.state.failed.isSome

/-- Event `e` at the attester's clock, with its coin as the process reads it, through the session `r`. -/
def stepped (r : Running) (e : Session.Event) (coin : Option ByteArray) : V Session.Result := do
  let (res, s) ← Verifier.eventOn 2 1 r.state e coin
  if let .refused why := res then throw s!"{REFUSED}: {why}"
  if let some f := s.failed then throw (rejected f)
  pure res

def lastRoot (s : Session.State) : ByteArray := (s.windows.toList.reverse.findSome? (·.roots.back?)).getD .empty

/-- The hold: the registration with its plan, sent once the request is held to the auditor's session. -/
def hold (pp : Params) (held : Held) : V ByteArray := do
  let _ ← session pp held
  pure (line "hold" (Json.mkObj [("registration", ← Core.canonicalJson pp.registration)]))

/-- Pass `i` of window `t`: its challenge as the prover is sent it (`coins.Released`: chal_t, after the last root
before it left, R for chal_0) and the root the pass reads after, or nothing once the session was rejected. Window 0's
first run is the session's start, refused before the clock floor. -/
def run (pp : Params) (t i : Nat) (held : Held) (now : Nat) : V ByteArray := do
  let r ← session pp held
  if r.ended then return .empty
  if t == 0 && i == 0 then
    let _ ← stepped r (.start now) (some ((challenge r.base 0).extract 0 Codec.COIN_BYTES))
  let previous := if t == 0 && i == 0 then r.held.reg.digest else lastRoot r.state
  let after := if t == 0 then windowRoot r.held.reg.digest
    else (r.state.windows[t - 1]?.bind (·.roots.back?)).getD .empty
  let released := Json.mkObj [("after", .str (hexOf after)), ("coin", .str (hexOf (challenge r.base t))),
    ("epoch", toJson (0 : Nat)), ("index", toJson t), ("label", "poub/challenge")]
  pure (line "run" (Json.mkObj [("challenge", released), ("i", toJson i), ("previous", .str (hexOf previous)),
    ("t", toJson t)]))

/-- Window `t`'s boundary, refused before the window's stated length after its challenge left; nothing once the
session was rejected. -/
def boundary (pp : Params) (t : Nat) (held : Held) (now : Nat) : V ByteArray := do
  let r ← session pp held
  if r.ended then return .empty
  let next := if t + 1 < pp.auditor.windows then some ((challenge r.base (t + 1)).extract 0 Codec.COIN_BYTES) else none
  let _ ← stepped r (.boundary now) next
  pure .empty

/-- Window `t`'s samples, once its roots are final, sampled on its sample's coins, as an open line; nothing once the
session was rejected. -/
def opening (pp : Params) (t : Nat) (held : Held) (now : Nat) : V ByteArray := do
  let r ← session pp held
  if r.ended then return .empty
  match ← stepped r (.close t now) (some (sample pp.auditor r.base t)) with
  | .sampled picked =>
    pure (line "open" (Json.mkObj [("draws", .arr (picked.map fun (i, p) => .arr #[toJson i, toJson p])),
      ("t", toJson t)]))
  | _ => throw s!"{REFUSED}: window {t}'s close sampled nothing"

def COMPLETE : String := "poub-p2: the attester's session has a window not yet verified"

/-- Whether every window of the session is verified, refused by name where one is not. -/
def complete (s : Session.State) : V Unit := if s.outcome == some "accepted" then pure () else throw COMPLETE

/-- The attester's record: its log, once every window is verified or through the entry the session rejected. -/
def record (pp : Params) (held : Held) : V ByteArray := do
  let r ← session pp held
  if !r.ended then complete r.state
  text (.arr r.log)

/-- The case's head (`P2Protocol.headOf`) at the params' clock floor. -/
def headOf (pp : Params) : V ByteArray := do
  pure (P2Protocol.headOf ⟨pp.notBeforeNs, .null, .empty, pp.storeRoot, pp.trusted⟩
    (← P2Protocol.decodeCommitment pp.registration))

/-- The close's chain and its count of lines over a log. -/
def chained (pp : Params) (log : Array Json) : V (ByteArray × Nat) := do
  let lines ← log.mapM P2Protocol.lineOf
  pure (P2Close.chainOf (#[← headOf pp] ++ lines.map (·.bytes)), lines.size)

/-- What the attester's device is handed to sign (`signing`): the run's id, what it is derived from, and the close
record of its log (`P2Close.closeRecord`). -/
def signed (pp : Params) (held : Held) : V ByteArray := do
  let r ← session pp held
  let (chain, n) ← chained pp r.log
  pure (signing (held.bytes ID_AT) pp.audit r.held.reg.digest r.held.reg.salt (P2Close.closeRecord n chain))

/-- The evidence as the prover relays it, from the attester's record and signature it holds: `{"close", "log"}`, as
the check reads it (`P2Protocol.decodeEvidence`). -/
def relayed (pp : Params) (recordAt : Nat) (held : Held) : V ByteArray := do
  let log ← J.asArr (← Core.canonicalJson (held.bytes recordAt)) "record"
  let s ← Core.canonicalJson (held.bytes (recordAt + 1))
  let (chain, n) ← chained pp log
  text (Json.mkObj [("close", Json.mkObj [("chain", .str (hexOf chain)), ("lines", toJson n),
      ("public_key", ← J.get s "public_key" "signature"), ("signature", ← J.get s "signature" "signature")]),
    ("log", .arr log)])

/-- The check's params (`P2Protocol.decodeParams`): the verifier's, with the request the auditor's session gives and
the run's id. -/
def checkParams (pp : Params) (id : ByteArray) : V ByteArray := do
  let h ← P2Session.heldOf pp.registration
  text (Json.mkObj [("not_before_ns", toJson pp.notBeforeNs), ("request", requestJ pp.auditor h),
    ("session", .str (hexOf id)), ("store_root", .str (hexOf pp.storeRoot)),
    ("trusted", .arr (pp.trusted.map fun k => .str (hexOf k)))])

/-- The run's case as the check reads it, from what the verifier holds: the check's params at the run's id, the
registration and the evidence the prover relayed. -/
def case (pp : Params) (held : Held) : V (ByteArray × ByteArray × ByteArray) := do
  pure (← checkParams pp (held.bytes ID_AT), pp.registration, held.bytes (placeOf pp.auditor .evidence))

def SPAN : String := "the span the check publishes is longer than the statement's"

/-- The span a check's outputs (`Core.Protocol.outputs`) or a statement states, in nanoseconds. -/
def spanOf (o : Json) : Option Nat := ((o.getObjValD "public").getObjValD "span_ns").getNat?.toOption

/-- What the check publishes, `o`, is the statement `x`, its span no longer than the statement's: the span is read on
the attester's clock during the run, so the statement, said before it, states a bound, and the reads it credits are
over at most that long. The statement's span is that bound and no measurement: a rate, or the time the reads cover, is
of the span the check publishes. -/
def within (id : String) (o x : Json) : V Unit := do
  let o ← match spanOf o, spanOf x with
    | some span, some most =>
      if span ≤ most then pure (o.setObjVal! "public" ((o.getObjValD "public").setObjVal! "span_ns" (toJson most)))
      else throw s!"{id}: {SPAN}: {span} ns against {most} ns"
    | _, _ => pure o
  if (← Flock.canon o) != (← Flock.canon x) then throw s!"{id}: {Core.Protocol.OUTPUTS}"

/-- The coins the log's events carry, in order, as the attester's secret `secret` gives them: each start and boundary's
challenge and each close's sample. -/
def logCoins (a : P2Session.Auditor) (node secret : ByteArray) (log : Array Json) : V (Array Json × Array Json) := do
  let base := streamBase node secret
  let mut logged := #[]
  let mut given := #[]
  let mut boundaries := 0
  for e in log do
    if e.getObjValD "op" != Json.str "p2_event" then continue
    let ev := e.getObjValD "event"
    let coin := match (← J.str ev "kind" "log.event") with
      | "start" => some (challenge base 0)
      | "boundary" => if boundaries + 1 < a.windows then some (challenge base (boundaries + 1)) else none
      | "close" => some (sample a base ((ev.getObjValD "t").getNat?.toOption.getD 0))
      | _ => none
    if (← J.str ev "kind" "log.event") == "boundary" then boundaries := boundaries + 1
    logged := logged.push (e.getObjValD "coin")
    given := given.push ((coin.map fun c => Json.str (hexOf c)).getD .null)
  pure (logged, given)

/-- The attester's openings, which it sent the verifier after the evidence, open every word of its secret under the
commitment it sent the verifier before the first challenge, under this run's id, and every coin the evidence's log
carries is the one that secret gives; `UNOPENED` otherwise. -/
def coinsOpened (pp : Params) (held : Held) : V Unit := do
  let c ← CoinCommitment.ofJson (← Core.canonicalJson (held.bytes (placeOf pp.auditor .commit)))
  let os ← openingsOf (← Core.canonicalJson (held.bytes (placeOf pp.auditor .opened)))
  if c.session != held.bytes ID_AT || c.blocks != WORD_VALUES || c.k != WORDS || os.size != WORDS then throw UNOPENED
  opened c os
  let secret := os.foldl (fun out o => out ++ be64 o.index.toUInt64) .empty
  let h ← P2Session.heldOf pp.registration
  let log ← J.arr (← Core.canonicalJson (held.bytes (placeOf pp.auditor .evidence))) "log" "evidence"
  let (logged, given) ← logCoins pp.auditor h.reg.node secret log
  if logged != given then throw UNOPENED

/-- **The last round.** The log's coins open under the attester's commitment (`coinsOpened`), `P`'s check accepts the
run's `case`, and what it publishes is the statement `x` at a span within the statement's (`within`). -/
def check (P : Core.Protocol) (pp : Params) (x : Json) (held : Held) : V Unit := do
  coinsOpened pp held
  let (params, registration, evidence) ← case pp held
  let a := P.answer params registration evidence
  if a.verdict != .accept then throw (Core.Protocol.refusal a)
  within a.protocol (Core.Protocol.outputs a) x

/-- A message of the attester's to the prover. -/
def fromAttester (compute : Held → Nat → V ByteArray) : Message Unit :=
  { sender := ATTESTER, receivers := [.prover], size := Core.Protocol.MOST, exact := false,
    compute := fun view => compute view.held view.now }

def message (pp : Params) : Kind → Message Unit
  | .id => { sender := .verifier, receivers := [ATTESTER, .prover], size := RUN_ID, compute := fun _ => idOf pp }
  | .coins => .random ATTESTER [] (coinBytes WORDS)
  | .hold => fromAttester fun held _ => hold pp held
  | .commit =>
    { sender := ATTESTER, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
      compute := fun view => do text (← coined view.held).2.toJson }
  | .run t i => fromAttester (run pp t i)
  | .root t i =>
    { sender := .prover, receivers := [ATTESTER], size := ROOT_LINE, exact := false, program := some RUN,
      compute := fun view => pure (view.held.bytes HOLD_AT ++ view.held.bytes (placeOf pp.auditor (.run t i))) }
  | .boundary t =>
    { sender := ATTESTER, receivers := [], size := 0, earliest := some pp.auditor.windowNs,
      since := some (placeOf pp.auditor (.run t 0)), compute := fun view => boundary pp t view.held view.now }
  | .opening t =>
    let last := t + 1 == pp.auditor.windows
    { fromAttester (opening pp t) with
      earliest := if last then some pp.auditor.deadlineNs else none
      since := if last then some (placeOf pp.auditor (.boundary t)) else none }
  | .openings t =>
    { sender := .prover, receivers := [ATTESTER], size := Core.Protocol.MOST, exact := false, program := some OPEN,
      compute := fun view => pure (view.held.bytes (placeOf pp.auditor (.opening t))) }
  | .record => fromAttester fun held _ => record pp held
  | .signature => { fromAttester fun held _ => signed pp held with program := some SIGN }
  | .evidence =>
    { sender := .prover, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
      compute := fun view => relayed pp (placeOf pp.auditor .record) view.held }
  | .opened =>
    { sender := ATTESTER, receivers := [.verifier], size := Core.Protocol.MOST, exact := false,
      compute := fun view => do
        let (tree, _) ← coined view.held
        text (openingsJson ((Array.range WORDS).map tree.opening)) }

/-- **PoUB-P2's order.** The verifier derives the run's id (`idOf`) and sends it to the attester and the prover. The
attester flips its secret, which it sends no one, sends the prover the registration and sends the verifier its
commitment to the secret (`coined`). In each window, for each pass, the attester sends the pass's challenge and the
prover's device answers with its root; the attester's boundary leaves no sooner than the window's length after the
window's first run, and after its last root, as `p2_parties.Verifier` asks a pass only after the root before it, so no
root is late: a slow prover lengthens the span the check publishes, which `within` bounds. After the next window's first
root, or the last window's deadline, the attester sends the window's samples and the prover's device opens them. Once
the session rejects an entry the attester challenges and samples nothing more. The attester sends its log and its
signature of the close, the prover relays the case's evidence to the verifier, the attester opens its secret to the
verifier, and the verifier's bit is `check`. -/
def order (P : Core.Protocol) (pp : Params) (x : Json) : Order Unit :=
  (layout pp.auditor).foldr (fun k rest => .round (message pp k) fun _ => rest) (.last fun view => check P pp x view.held)

/-- **PoUB-P2's run as a spec**, under `P`'s id: the statement is what `P`'s check publishes (`Core.Protocol.outputs`),
its span a bound on the published one (`within`),
and the prover is given nothing, since each of its messages is its device's function or the relayed case. -/
def spec (P : Core.Protocol) : Spec where
  id := P.id
  Params := Params
  Statement := Json
  Input := Unit
  parties := [.prover, ATTESTER, .verifier]
  order := order P

def hosted (P : Core.Protocol) : Hosted where
  spec := spec P
  params := decodeParams
  statement j := pure j
  input _ := pure ()

/-! The order at the auditor's `SESSION`: four rounds before the first run, each window's passes, boundary and
openings, and the case's four rounds. The coins are the Python challenger's on the same secret (`p2_parties.Challenger`
over `period._Stream`), at two windows and four samples a window, three coins a sample. -/

#guard (layout P2Session.SESSION).size == 4 + 6 * (2 * 4 + 1) + 5 * 2 + 2 + 4
#guard placeOf P2Session.SESSION (.boundary 0) == 4 + 2 * 4
#guard placeOf P2Session.SESSION (.opening 0) == placeOf P2Session.SESSION (.root 1 0) + 1
#guard placeOf P2Session.SESSION .opened == placeOf P2Session.SESSION .evidence + 1
#guard (layout P2Session.SESSION)[placeOf P2Session.SESSION .opened + 1]? == none

def TWO : P2Session.Auditor := { P2Session.SESSION with windows := 2, samples := 4 }
def BASE : ByteArray :=
  streamBase "p2-node-under-test".toUTF8 ⟨Array.replicate 64 7⟩

#guard Session.sampleCoins TWO.samples 1 == 3
#guard hexOf (challenge BASE 0) == "abd677e7e93af063a7b997fb2b9a524aaf7bd1cdd803d4fcbe76a5dca20447455ce8bdd827bb0471fe2fa5651f3d953c5c33f8ec0841b1d63a3048d752f5a51b"
#guard hexOf (challenge BASE 1) == "f7e3c7ea23da3b0afe6e0a540d6a911e929829f11a606051765fb1272824a1f3dd234f0ba9190c3a84c232aab5bda0b861547123766ab3454c61128ae52df89d"
#guard (sample TWO BASE 1).size == 192
#guard hexOf ((sample TWO BASE 1).extract 0 16) == "48d1037879fe562d0f9c2a5c248a3eed"
#guard hexOf ((sample TWO BASE 1).extract 176 192) == "826dc5195e735940b10e87d7e024eb77"
#guard hexOf (windowRoot (sha512 "reg".toUTF8)) == "611f4936f04388d71734ec48847fe86b3d529990a8cafcfd2a84207cb8e6e6d03a3b064aa2bcbff704c1e4fbad8293d848ad5ce95223446bd19042d246f4a140"

/-! A session refuses what comes out of its turn, and its record waits on every window: a window's openings before
any window is open to sample, on a store of one unit, and that session's record. -/

def ONE : P2Session.Held := ⟨⟨"node".toUTF8, 4, 1, .empty, .empty, .empty, 16⟩, Plan.whole 1⟩

def FRESH : Session.State := P2Session.init ONE P2Session.SESSION.params (Array.replicate 12 .empty) 0

def refusal : V Session.State → Option String
  | .error why => some why
  | .ok _ => none

#guard refusal (advance ONE FRESH (.openings 0 "{\"openings\":[]}\n".toUTF8)) ==
  some s!"{REFUSED}: the window has no draws awaiting openings"
#guard refusal (do complete FRESH; pure FRESH) == some COMPLETE

/-! The statement's span is a bound: a shorter published span is the statement, a longer one is refused by name, and
any other difference is the refusal of outputs that are not the statement. -/

def publishes (q span : Nat) : Json :=
  Json.mkObj [("profile", .null), ("public", Json.mkObj [("q_bytes", toJson q), ("span_ns", toJson span)])]

def why : V Unit → Option String
  | .error e => some e
  | .ok _ => none

#guard why (within "p" (publishes 8 100) (publishes 8 100)) == none
#guard why (within "p" (publishes 8 99) (publishes 8 100)) == none
#guard why (within "p" (publishes 8 101) (publishes 8 100)) == some s!"p: {SPAN}: 101 ns against 100 ns"
#guard why (within "p" (publishes 9 99) (publishes 8 100)) == some s!"p: {Core.Protocol.OUTPUTS}"
#guard rejected ⟨0, .receipt, some (3, 1)⟩ == s!"{REJECTED}: receipt at window 0, sample [3, 1]"

end Poub.P2RunSpec
