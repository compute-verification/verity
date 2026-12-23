import Poub.P2Protocol
import Proofs.Constructions.Poub.Tree

/-!
# PoUB (P2): what an accepted run establishes

The relation is about the session the signed log replays to (`Session.State`): per window, the receipts the released
coins sample open against the roots the log holds. `Collision` and `Stored` tie those openings to a store.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub

open _root_.Poub _root_.Poub.P2

/-- The bytes of an opening's unit: its four blocks, joined. -/
def unitOf (o : P2.Opening) : ByteArray := o.blocks.foldl (· ++ ·) ByteArray.empty

/-- The receipt of unit `g` holding `unit`, under a pass's `seed`: SHA-512 of the seed's prefix, `g` and the 64-byte
sketch of the unit's 8,224 bytes under the seed's 16 (or 64) sign rows. -/
def receiptOf (reg : P2.Registration) (seed : ByteArray) (g : Nat) (unit : ByteArray) : ByteArray :=
  unitReceipt seed g (int32s (unitSketch (unitSigns seed reg.rows) unit))

/-- **Receipt `(i, p)` opens as `o`**: with `g` the `p`-th unit of the pass's plan, each of `o`'s four blocks is on the
registered root of `C*` at its index `4g + b`; `o`'s leaf is on the pass's root; and the leaf's receipt at `p` is the
receipt of those four blocks. -/
structure Opens (reg : P2.Registration) (seed : ByteArray) (pass : PassRecord) (i p : Nat) (o : P2.Opening) :
    Prop where
  place : o.pass = i ∧ o.position = p
  blocks : o.blocks.size = UNIT_BLOCKS
  stored : ∀ b < UNIT_BLOCKS,
    reg.checkPath (UNIT_BLOCKS * pass.plan.block p + b) o.blocks[b]! o.paths[b]! = true
  salt : o.leafSalt.size = SALT_BYTES
  leaf : verifyLeaf seed pass.plan pass.root p o.leaf o.leafSalt o.receiptPath = true
  receipt : leafReceipt o.leaf p pass.plan.length = some (receiptOf reg seed (pass.plan.block p) (unitOf o))

/-- Openings `os` of the samples `ds` of window `w`, each as `Opens` says under its own pass's seed. -/
def AllOpen (reg : P2.Registration) (w : WindowRecord) (ds : Array (Nat × Nat)) (os : Array P2.Opening) : Prop :=
  os.size = ds.size ∧ ∀ k, ∀ h : k < ds.size, Opens reg (w.seedOf ds[k].1) w.passes[ds[k].1]! ds[k].1 ds[k].2 os[k]!

/-- The case's signed log holds the request `op`. -/
def Logged (e : P2Protocol.Evidence) (op : P2Protocol.Op) : Prop := ∃ l ∈ e.log, l.op = op

/-- `coin` is in the log as the coins the memory challenger released at window `t`'s close. -/
def Released (e : P2Protocol.Evidence) (t : Nat) (coin : ByteArray) : Prop :=
  ∃ now, Logged e (.event (.close t now) (some coin))

/-- `os` is what a line of the log presents as window `t`'s openings. -/
def Presented (e : P2Protocol.Evidence) (t : Nat) (os : Array P2.Opening) : Prop :=
  ∃ line v, Logged e (.openings t line) ∧ P2Session.messageOf line "openings" = some v ∧ os = P2Session.openingsOf v

/-- The lengths of window `t`'s passes. -/
def lengths (s : Session.State) (t : Nat) : Array Nat := s.windows[t]!.plans.map (·.length)

/-- **Window `t` of session `s` is audited** by the log `e`: it holds at least `minPasses` passes; its samples `ds`,
`min(samples, U)` of its `U` receipts and one or more, are the verifier's draw (`receiptSample`) over its passes' lengths
from the coins released at its close; and the openings the log presents for it open every one. -/
def Audited (reg : P2.Registration) (e : P2Protocol.Evidence) (s : Session.State) (t : Nat) : Prop :=
  s.params.minPasses ≤ s.windows[t]!.roots.size ∧
    ∃ coin ds os, Released e t coin ∧ receiptSample s.params.samples coin (lengths s t) = some ds ∧
      s.windows[t]!.drawn = some ds ∧ ds.size = min s.params.samples (lengths s t).toList.sum ∧ ds.size ≠ 0 ∧
      Presented e t os ∧ AllOpen reg (s.record t) ds os

/-- **The relation**: the registration's root is the one PoUS published; a trusted memory challenger signed the case;
the log replays, on the auditor's own session parameters, to a session `s` of all six windows, each `Audited`; and what
is published is `certify` of the session's summary. -/
def Relation (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence)
    (out : P2Protocol.Public) (s : Session.State) : Prop :=
  c.held.reg.root = p.storeRoot ∧
    P2Protocol.closeRefusal Lms.deployed p (P2Protocol.headOf p c) e = none ∧
    P2Protocol.replay p c e = .ok s ∧ s.params = P2Session.SESSION.params ∧
    s.windows.size = 6 ∧ (∀ t < 6, Audited c.held.reg e s t) ∧
    ∃ sm, s.summary = some sm ∧ out = (P2Protocol.certify c.held sm).1

/-- `blocks` is a store under `reg`'s root: every block has a path there, as PoUS's setup's tree gives them. -/
def Stored (reg : P2.Registration) (blocks : Nat → ByteArray) : Prop :=
  ∀ j < reg.blocks, ∃ path, reg.checkPath j (blocks j) path = true

/-- Unit `g` of a store: its four blocks, joined. -/
def storeUnit (blocks : Nat → ByteArray) (g : Nat) : ByteArray :=
  ((Array.range UNIT_BLOCKS).map fun b => blocks (UNIT_BLOCKS * g + b)).foldl (· ++ ·) ByteArray.empty

/-- **A break of the store's root in the log's own data**: an opening the log presents holds, with a path the check
accepts on the registered root at index `j`, another block than the store's block `j`, which has an accepted path there
too; and two of the strings the two checks hash, distinct, have one SHA-512 digest. The collision follows from the rest
(`StoreBreak.of_ne`), so this is the same event as two blocks at one index under one root. -/
def StoreBreak (reg : P2.Registration) (blocks : Nat → ByteArray) (e : P2Protocol.Evidence) : Prop :=
  ∃ t os, Presented e t os ∧ ∃ o ∈ os, ∃ j, ∃ b < UNIT_BLOCKS,
    reg.checkPath j o.blocks[b]! o.paths[b]! = true ∧ o.blocks[b]! ≠ blocks j ∧
      ∃ path, reg.checkPath j (blocks j) path = true ∧
        Collides (pathHashed reg j o.blocks[b]! o.paths[b]!) (pathHashed reg j (blocks j) path)

/-- Two blocks at one index under one root are a `StoreBreak`: their checks' strings collide (`store_bind`). -/
theorem StoreBreak.of_ne {reg : P2.Registration} {blocks : Nat → ByteArray} {e : P2Protocol.Evidence} {t : Nat}
    {os : Array P2.Opening} (hp : Presented e t os) {o : P2.Opening} (ho : o ∈ os) {j b : Nat} (hb : b < UNIT_BLOCKS)
    {path : Array ByteArray} (h : reg.checkPath j o.blocks[b]! o.paths[b]! = true) (hne : o.blocks[b]! ≠ blocks j)
    (h' : reg.checkPath j (blocks j) path = true) : StoreBreak reg blocks e :=
  ⟨t, os, hp, o, ho, j, b, hb, h, hne, path, h', (store_bind h h').resolve_left hne⟩

end Verity.Constructions.Poub
