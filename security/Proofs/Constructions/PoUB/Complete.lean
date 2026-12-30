module

public import Proofs.Constructions.PoUB.Compose

/-!
# PoUB (P2): completeness

`complete`: the check accepts exactly the logs that meet the relation, their coins whole. `HonestAccepted`, open: an honest
log exists on every request; `Accept.accept_ok` is one case of it, on `Accept.Presentable`.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PoUB

open _root_.Poub
open Lean (Json toJson)

/-- **The check accepts exactly the logs that meet the relation**, their coins whole. -/
theorem complete {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence} {out : P2Protocol.Public} :
    (∃ prof, verify p c e = .accept out prof) ↔ P2Protocol.coinRefusal e = none ∧ ∃ s, Relation p c e out s :=
  ⟨fun ⟨prof, h⟩ => ⟨((verify_iff p c e out prof).1 h).2.2.1, relation_of_accept h⟩,
    fun ⟨hc, _, h⟩ => accept_of_relation h hc⟩

/-! ## An honest run -/

namespace Honest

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

end Honest

/-- **General completeness, open**: against any store under the registered root, on any request that restates the session, any
plan and any whole coins whose draws end, some log with those closing coins is accepted. Not provable: `Presentable`. -/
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

end Verity.Constructions.PoUB
