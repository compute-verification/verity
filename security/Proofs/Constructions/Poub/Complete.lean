import Proofs.Constructions.Poub.Sound

/-!
# PoUB (P2): completeness

* `complete`: the check accepts exactly the logs that meet the relation, their coins whole.
* `Honest`: an honest prover's whole session over a store of eight blocks, run through the check by the `#guard` below.
  Its only departure from `verify` is the LMS parameters of the close (`toy`): a tree at the deployed ones has `2^20`
  leaves. A `#guard` evaluates; it is no theorem.
* `HonestAccepted`: general completeness, **open**.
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
private def blocks : Array ByteArray := (Array.range 8).map (bytes P2.BLOCK_BYTES)
private def salt : ByteArray := bytes P2.POUS_SALT_BYTES 1
private def leaves : Array ByteArray :=
  (Array.range 8).map fun j => PousVerifier.Merkle.packageLeaf salt (j / 4) (j % 4) blocks[j]!

/-- A store of eight blocks, two units, under its own Merkle root. -/
private def reg : Except String P2.Registration :=
  P2.Registration.make? "n".toUTF8 P2.W P2.C0 P2.EXPANDER 4 2 (bytes 64 2) salt
    ((PousVerifier.Merkle.root leaves).getD .empty) 16

private def second : Nat := 10 ^ 9
private def hexes (xs : Array ByteArray) : Json := .arr (xs.map fun x => .str (Flock.hexOf x))
private def line (j : Json) (op : ByteArray → P2Protocol.Op) : P2Protocol.Line :=
  let b := (j.compress ++ "\n").toUTF8
  ⟨b, op b⟩
private def event (e : Session.Event) (c : Option ByteArray) (tag : String) : P2Protocol.Line := ⟨tag.toUTF8, .event e c⟩

/-- An honest prover's log against the store, every pass reading the runs `runs`: in each window four passes' roots,
the boundary, the close with the sample's coins, and every sampled receipt's opening. -/
private def log (reg : P2.Registration) (plan : Plan) : Array P2Protocol.Line := Id.run do
  let S := P2Session.SESSION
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
        let unit := (blocks.extract (4 * g) (4 * g + 4)).foldl (· ++ ·) ByteArray.empty
        b ++ P2.unitReceipt seed g (P2.int32s (P2.unitSketch signs unit))) ByteArray.empty
      let d := treeDomain seed plan
      let root := d.root #[d.leaf 0 0 SCHEMA (_root_.Poub.hidden leaf rowSalt)]
      out := out.push (line (Json.mkObj [("root", .str (Flock.hexOf root))]) (.root t i (t * S.windowNs + 1)))
      trees := trees.push leaf
      previous := root
    let ended := (t + 1) * S.windowNs
    out := out.push (event (.boundary ended) (if t + 1 < S.windows then some (bytes 64 (t + 1)) else none) s!"boundary {t}")
    let coin := bytes (Session.sampleBytes S.samples 1) t
    out := out.push (event (.close t (ended + 2 * second)) (some coin) s!"close {t}")
    let ds := (receiptSample S.samples coin (Array.replicate S.passes plan.length)).getD #[]
    let opening := fun ((i, q) : Nat × Nat) =>
      let js := (Array.range 4).map (4 * plan.block q + ·)
      Json.mkObj [("pass", toJson i), ("position", toJson q), ("blocks", hexes (js.map (blocks[·]!))),
        ("paths", .arr (js.map fun j => hexes (PousVerifier.Merkle.path leaves j))), ("leaf", .str (Flock.hexOf trees[i]!)),
        ("leaf_salt", .str (Flock.hexOf rowSalt)), ("receipt_path", .arr #[])]
    out := out.push (line (Json.mkObj [("openings", .arr (ds.map opening))]) (.openings t))
  return out

/-- LMS at N = 8 and height 1, the deployed file's own guards' parameters: the deployed tree has `2^20` leaves. -/
private def toy : Lms.Params := ⟨8, 1, 1⟩

/-- What the check at `toy` publishes of the honest run whose passes read `runs`: the reads, in bytes. -/
private def credited (runs : Array (Int × Int)) : Except String Nat := do
  let reg ← reg
  let some plan := Plan.make? runs reg.units | throw "no plan"
  let c : P2Protocol.Commitment := ⟨⟨reg, plan⟩, .empty⟩
  let S := P2Session.SESSION
  let request := Json.mkObj [("node", .str (Flock.hexOf reg.node)), ("deadline_ns", toJson S.deadlineNs),
    ("passes", toJson S.passes), ("samples", toJson S.samples), ("window_ns", toJson S.windowNs),
    ("windows", toJson S.windows)]
  let k ← Lms.keygen toy (bytes 8 7)
  let session := bytes 64 9
  let p : P2Protocol.Params := ⟨0, request, session, reg.root, #[k.publicKey]⟩
  let log := log reg plan
  let chain := P2Close.chainOf (#[P2Protocol.headOf p c] ++ log.map (·.bytes))
  let m ← MemoryAttester.memoryAttesterMessage k.I session (P2Close.closeRecord log.size chain)
  let sig ← Lms.signAt k 0 m
  match P2Protocol.checkAt toy p c ⟨log, ⟨k.publicKey, log.size, chain, sig.encode⟩⟩ with
  | .accept out _ => pure out.qBytes
  | .reject why => throw why
  | .undecided why => throw why

/-! The check accepts an honest run: 24 receipts (six windows of four one-unit passes), every one sampled, none charged
wrong. Its plan is one of the store's two units: a partial plan is accepted, so an accept is no claim of coverage. -/
#guard (credited #[(0, 1)]).toOption == some (24 * P2.UNIT_BYTES)

end Honest

/-- **General completeness, open.** Against any store under the registered root, on a request that restates the auditor's
session, any canonical plan of the store's units with fewer than `2^64` receipts a window, and any coins of the right
sizes whose draws end, some log whose
closing coins are those replays to an accepted session. The honest prover's log above is the witness at one store; the
missing step is that its lines parse back to what they encode and that its trees' paths check, at every store. -/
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
