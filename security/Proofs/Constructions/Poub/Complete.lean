import Proofs.Constructions.Poub.Compose

/-!
# PoUB (P2): completeness

* `complete`: the check accepts exactly the logs that meet the relation, their coins whole.
* `Honest`: an honest prover's whole session over a store of eight blocks, accepted by `verify` itself in the `#guard`
  below. A `#guard` evaluates; it is no theorem.
* `HonestAccepted`: general completeness, **open, and not provable of the check as it is written**: see `AcceptedCase`
  (`Witness.lean`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub
open Lean (Json toJson)

/-- **The check accepts exactly the logs that meet the relation**, their coins whole. -/
theorem complete {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {out : P2Protocol.Public} :
    (∃ prof, verify p c e = .accept out prof) ↔ P2Protocol.coinRefusal e = none ∧ ∃ s, Relation p c e out s :=
  ⟨fun ⟨prof, h⟩ => ⟨((verify_iff p c e out prof).1 h).2.2.1, relation_of_accept h⟩,
    fun ⟨hc, _, h⟩ => accept_of_relation h hc⟩

/-! ## An honest run -/

namespace Honest

private def bytes (n k : Nat) : ByteArray := ⟨(Array.range n).map fun i => (i * i + 7 * k + i / 251).toUInt8⟩

/-- Eight blocks' leaves, two segments of four. -/
def leaves (blocks : Nat → ByteArray) : Array ByteArray :=
  (Array.range 8).map fun j => PousVerifier.Merkle.packageLeaf (zeros P2.POUS_SALT_BYTES) (j / 4) (j % 4) (blocks j)

/-- The registration of a store of eight blocks, two units, under its own Merkle root. -/
def registration (blocks : Nat → ByteArray) : P2.Registration :=
  ⟨"n".toUTF8, 4, 2, zeros 64, zeros P2.POUS_SALT_BYTES, PousVerifier.Merkle.mth (leaves blocks) 0 8, 16⟩

/-- The example's store: two units of 257 sectors. -/
def store : ResourceAccounting.RateSketch.Data 2 257 0 ResourceAccounting.RateSketch.Sector
  | .inl (t, u) => fun i => Fin.ofNat 256 (7 * t + u * u + 3 * i + u * i)
  | .inr r => r.elim0

private def coins (t : Nat) : ByteArray := bytes (Session.sampleBytes 1024 1) t

private def second : Nat := 10 ^ 9
private def hexes (xs : Array ByteArray) : Json := .arr (xs.map fun x => .str (Flock.hexOf x))
private def line (j : Json) (op : ByteArray → P2Protocol.Op) : P2Protocol.Line :=
  let b := (j.compress ++ "\n").toUTF8
  ⟨b, op b⟩
private def event (e : Session.Event) (c : Option ByteArray) (tag : String) : P2Protocol.Line := ⟨tag.toUTF8, .event e c⟩

/-- An honest prover's log against the store, every pass reading the runs `runs`: in each window four passes' roots,
the boundary, the close with the sample's coins, and every sampled receipt's opening. -/
private def log (blocks : Nat → ByteArray) (reg : P2.Registration) (plan : Plan) : Array P2Protocol.Line := Id.run do
  let S := P2Session.SESSION
  let paths := (Array.range 8).map (PousVerifier.Merkle.path (leaves blocks))
  let mut out := #[event (.start 0) (some (bytes 64 0)) "start"]
  let mut previous := reg.digest
  let rowSalt := bytes SALT_BYTES 3
  for t in [0:S.windows] do
    let mut trees := #[]
    for i in [0:S.passes] do
      let seed := _root_.Poub.seed ((bytes 64 t).extract 0 Codec.COIN_BYTES) i previous
      let signs := P2.unitSigns seed reg.rows
      let leaf := (Array.range plan.length).foldl (fun b q =>
        let g := plan.block q
        let unit := ((Array.range 4).map fun b => blocks (4 * g + b)).foldl (· ++ ·) ByteArray.empty
        b ++ P2.unitReceipt seed g (P2.int32s (P2.unitSketch signs unit))) ByteArray.empty
      let d := treeDomain seed plan
      let root := d.root #[d.leaf 0 0 SCHEMA (_root_.Poub.hidden leaf rowSalt)]
      out := out.push (line (Json.mkObj [("root", .str (Flock.hexOf root))]) (.root t i (t * S.windowNs + 1)))
      trees := trees.push leaf
      previous := root
    let ended := (t + 1) * S.windowNs
    out := out.push (event (.boundary ended) (if t + 1 < S.windows then some (bytes 64 (t + 1)) else none) s!"boundary {t}")
    let coin := coins t
    out := out.push (event (.close t (ended + 2 * second)) (some coin) s!"close {t}")
    let ds := (receiptSample S.samples coin (Array.replicate S.passes plan.length)).getD #[]
    let opening := fun ((i, q) : Nat × Nat) =>
      let js := (Array.range 4).map (4 * plan.block q + ·)
      Json.mkObj [("pass", toJson i), ("position", toJson q), ("blocks", hexes (js.map blocks)),
        ("paths", .arr (js.map fun j => hexes paths[j]!)), ("leaf", .str (Flock.hexOf trees[i]!)),
        ("leaf_salt", .str (Flock.hexOf rowSalt)), ("receipt_path", .arr #[])]
    out := out.push (line (Json.mkObj [("openings", .arr (ds.map opening))]) (.openings t))
  return out

/-- A close signed at the deployed LMS parameters, and its public key: the signature of the tree's first one-time key,
the tree's other nodes zeros and its root what the signature then climbs to, so `2^20` leaves needn't be made. -/
private def signed (session record : ByteArray) : Except String (ByteArray × ByteArray) := do
  let I := bytes 16 5
  let k : Lms.PrivateKey := ⟨Lms.deployed, I, bytes 64 7, Array.replicate (2 ^ 20 + 2) (zeros 64)⟩
  let m ← MemoryAttester.memoryAttesterMessage I session record
  let sig ← Lms.signAt k 0 m
  pure (I ++ (← Lms.rootOf Lms.deployed I m sig), sig.encode)

/-- The honest case whose passes read `runs`, over `store`. -/
private def case (runs : Array (Int × Int)) :
    Except String (P2Protocol.Params × P2Protocol.Commitment × P2Protocol.Evidence) := do
  let held := (Array.range 8).map (storeOf (fun _ => .empty) store)
  let blocks := fun j => held[j]!
  let reg := registration blocks
  let some plan := Plan.make? runs reg.units | throw "no plan"
  let c : P2Protocol.Commitment := ⟨⟨reg, plan⟩, .empty⟩
  let S := P2Session.SESSION
  let request := Json.mkObj [("node", .str (Flock.hexOf reg.node)), ("deadline_ns", toJson S.deadlineNs),
    ("passes", toJson S.passes), ("samples", toJson S.samples), ("window_ns", toJson S.windowNs),
    ("windows", toJson S.windows)]
  let session := bytes 64 9
  let p : P2Protocol.Params := ⟨0, request, session, reg.root, #[]⟩
  let log := log blocks reg plan
  let chain := P2Close.chainOf (#[P2Protocol.headOf p c] ++ log.map (·.bytes))
  let (key, sig) ← signed session (P2Close.closeRecord log.size chain)
  pure ({ p with trusted := #[key] }, c, ⟨log, ⟨key, log.size, chain, sig⟩⟩)

/-- Whether the log holds no `StoreBreak`: no opened block has an accepted path at an index where the store has another. -/
private def unbroken (c : P2Protocol.Commitment) (e : P2Protocol.Evidence) : Bool :=
  let held := (Array.range 8).map (storeOf (fun _ => .empty) store)
  e.log.all fun l => match l.op with
    | .openings _ line => ((P2Session.messageOf line "openings").map P2Session.openingsOf).all fun os => os.all fun o =>
      (Array.range 4).all fun b => (Array.range 8).all fun j =>
        o.blocks[b]! == held[j]! || !c.held.reg.checkPath j o.blocks[b]! o.paths[b]!
    | _ => true

/-- What `verify` publishes of the case, in bytes read, if it accepts. -/
private def credited (runs : Array (Int × Int)) : Except String Nat := do
  let (p, c, e) ← case runs
  if !unbroken c e then throw "a break of the store's root"
  match verify p c e with
  | .accept out _ => pure out.qBytes
  | .reject why => throw why
  | .undecided why => throw why

/-! The check itself accepts an honest run: 24 receipts (six windows of four one-unit passes), every one sampled, none
charged wrong. Its plan is one of the store's two units: a partial plan is accepted, so an accept is no claim of
coverage. -/
#guard (credited #[(0, 1)]).toOption == some (24 * P2.UNIT_BYTES)

end Honest

/-- **General completeness, open.** Against any store under the registered root, on a request that restates the auditor's
session, any canonical plan of the store's units with fewer than `2^64` receipts a window, and any coins of the right
sizes whose draws end, some log whose closing coins are those replays to an accepted session. Not provable as the check
stands: it reads each line by Lean's JSON parser, whose functions are `partial`, so opaque to every proof. -/
def HonestAccepted : Prop :=
  ∀ (held : P2Session.Held) (blocks : Nat → ByteArray) (request : Json) (x : Session.Params) (runs : Array (Int × Int))
    (coins : Fin 6 → ByteArray), Stored held.reg blocks → Plan.make? runs held.reg.units = some held.plan →
    4 * held.plan.length < Session.RECEIPT_LIMIT →
    P2Session.requestOf held P2Session.SESSION request = .ok x →
    (∀ t, (coins t).size = Session.sampleBytes 1024 1) →
    (∀ t, (receiptSample 1024 (coins t) (Array.replicate 4 held.plan.length)).isSome) →
    ∃ (p : P2Protocol.Params) (b : ByteArray) (e : P2Protocol.Evidence) (s : Session.State), p.request = request ∧
      (∀ (t : Fin 6) coin, Released e t coin → coin = coins t) ∧ P2Protocol.replay p ⟨held, b⟩ e = .ok s ∧
      s.outcome = some "accepted"

end Verity.Constructions.Poub
