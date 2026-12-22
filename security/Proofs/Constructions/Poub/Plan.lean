import Proofs.Constructions.Poub.Verifier
import Proofs.Poub.RemoteHeld.RawSample
import Proofs.Poub.RemoteHeld.SketchP2
import Proofs.Flock.Bridge.Spec.Row
import Properties.Verity.Sha512

/-!
# PoUB (P2): the statements still to prove (not imported by the umbrella; deleted when empty)
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Plan

open _root_.Poub ResourceAccounting.Remote.Sample ResourceAccounting.Remote.Sample.Assumptions
  ResourceAccounting.SecurityProofs.Remote.RawSample Flock.Bridge.Spec
  Properties.Certifier.Bytes

/-! ## (a) The openings against a store -/

/-- Unconditional: against a store under the registered root, an opened receipt is the receipt of the store's unit, or
the opening holds another block there with an accepted path (`StoreBreak`'s clause). -/
def StoreSound : Prop :=
  ∀ (reg : P2.Registration) (blocks : Nat → ByteArray) (e : P2Protocol.Evidence) (t : Nat) (os : Array P2.Opening)
    (seed : ByteArray) (pass : PassRecord) (i q : Nat), Stored reg blocks → Presented e t os → ∀ o ∈ os,
      Opens reg seed pass i q o → ¬ StoreBreak reg blocks e →
        leafReceipt o.leaf q pass.plan.length =
          some (receiptOf reg seed (pass.plan.block q) (storeUnit blocks (pass.plan.block q)))

/-! ## (b) The sampling bound for the run -/

/-- The pass and position of receipt `u` of a window whose passes have lengths `ls`, as `receiptSample` places it. -/
def place (ls : Array Nat) (u : Nat) : Nat × Nat :=
  let ends := (ls.foldl (fun (acc : Array Nat × Nat) n => (acc.1.push (acc.2 + n), acc.2 + n)) (#[], 0)).1
  let i := bisectRight ends u
  (i, u - (if i = 0 then 0 else ends[i - 1]!))

/-- The bits of a leaf's bytes, least significant first. -/
def rowOf (b : ByteArray) : Hash.Row := b.data.toList.flatMap fun x => (List.range 8).map x.toNat.testBit

/-- What the verifier holds of a pass's receipt tree, as `Hash.RowLeaf` states it. -/
def rowVerifier (seed : ByteArray) (plan : Plan) : Hash.RowLeaf.Verifier :=
  ⟨⟨dig (treeDomain seed plan).id, (treeDomain seed plan).count, id⟩, bs Flock.Hm96.Default512.key, .v2⟩

/-- A receipt leaf's opening, as `Hash.RowLeaf` states it. -/
def rowOpening (o : P2.Opening) : Hash.RowLeaf.Opening :=
  ⟨rowOf o.leaf, bs o.leafSalt, o.receiptPath.toList.map dig⟩

/-- The code's receipt-leaf check is `Hash.RowLeaf`'s, at SHA-512. -/
def LeafIsRow : Prop :=
  ∀ (seed : ByteArray) (plan : Plan) (root : ByteArray) (q : Nat) (o : P2.Opening), o.leaf.size < 2 ^ 61 →
    o.leafSalt.size = SALT_BYTES → verifyLeaf seed plan root q o.leaf o.leafSalt o.receiptPath = true →
      Hash.RowLeaf.accepts Verity.sha512 Verity.sha512 (rowVerifier seed plan) (dig root) (q / PER_LEAF) (rowOpening o)

/-- What a prover's strategy makes of the coins: the evidence (the signed log) the check reads. -/
abbrev Strategy (κ : Nat) (X : Type) := SampleCoins 6 κ X → P2Protocol.Evidence

/-- The check accepts the case, and the log holds no break of the store's root. -/
def Accepted (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (e : P2Protocol.Evidence) : Prop :=
  (∃ out prof, verify p c e = .accept out prof) ∧ ¬ StoreBreak c.held.reg blocks e

/-- The sampling bound, every premise named: `Live` (sizes and correct receipts fixed before a window's own coin),
`released` (the log's closing coins are the challenger's), `size` and `correct` (`D` is the run's). `R` is the receipts
as the run's roots hold them (`receipts p c A`, to be defined from `rowVerifier`, `rowOpening`). -/
def Sampled : Prop :=
  ∀ (κ m : Nat) (X : Type) [Fintype X] (p : P2Protocol.Params) (c : P2Protocol.Commitment) (blocks : Nat → ByteArray)
    (A : Strategy κ X) (D : Run 6 m (fun _ => 1024) κ X) (R : Receipts 6 κ X),
    Stored c.held.reg blocks → Live D →
    (∀ ω, Accepted p c blocks (A ω) → ∀ (t : Fin 6) coin, Released (A ω) t coin →
      coin = Properties.Spot.bytesOf (coinBytes (ω.2 t))) →
    (∀ ω, Accepted p c blocks (A ω) → ∀ s, P2Protocol.replay p c (A ω) = .ok s → ∀ t : Fin 6,
      (D.size t ω : Nat) = (lengths s t).toList.sum) →
    (∀ ω, Accepted p c blocks (A ω) → ∀ s, P2Protocol.replay p c (A ω) = .ok s → ∀ (t : Fin 6) u leaf,
      rowOf leaf = R.held (openings D) t ω u →
      (let (i, q) := place (lengths s t) u
       let pass := (s.record t).passes[i]!
       leafReceipt leaf q pass.plan.length = some (receiptOf c.held.reg ((s.record t).seedOf i) (pass.plan.block q)
         (storeUnit blocks (pass.plan.block q)))) → u ∈ D.correct t ω) →
    ∀ δ : ℝ, 0 ≤ δ →
      Pouw.pr (fun ω => Accepted p c blocks (A ω) ∧ D.pooled δ ω < D.incorrect ω) ≤
        δ + (R.binding (openings D)).toReal

/-- What `certify` credits is sound where the pooled bound holds: the published bytes are at most 8,224 for each correct
receipt (`Pooled.pooled` covers the model's bound, `PooledCovers`). -/
def Credited : Prop :=
  ∀ (κ m : Nat) (X : Type) (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence)
    (D : Run 6 m (fun _ => 1024) κ X) (ω : SampleCoins 6 κ X) out prof s, verify p c e = .accept out prof →
    P2Protocol.replay p c e = .ok s → (∀ t : Fin 6, (D.size t ω : Nat) = (lengths s t).toList.sum) →
    (D.incorrect ω : ℝ) ≤ D.pooled (1 / 2 ^ 40) ω → out.qBytes ≤ P2.UNIT_BYTES * ∑ t, D.good t ω

/-! ## (d) The error, and what `certify` publishes -/

/-- What `certify` publishes. -/
def PublishedError : Prop :=
  ∀ p c e out prof s, verify p c e = .accept out prof → P2Protocol.replay p c e = .ok s →
    ∃ S ≤ 6144, out.eps.num * 2 ^ 64 = (2 ^ 24 + S) * out.eps.den

/-- The sketch term alone, at the code's own budget `Q = 2^80`, exceeds it. -/
def SketchTermUnpublished : Prop :=
  ∀ (P N S : Nat) (ε : ℝ), 0 ≤ ε → S ≤ 6144 →
    (2 ^ 24 + S : ℝ) / 2 ^ 64 < ResourceAccounting.Guarantees.Remote.δSketch 96 257 (2 ^ 80) P N ε

/-! ## Completeness -/

/-- The converse of the accept lemma: a log that meets the relation, its coins whole, is accepted. -/
def RelationAccepted : Prop :=
  ∀ (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence) (out : P2Protocol.Public)
    (s : Session.State), Relation p c e out s → P2Protocol.coinRefusal e = none →
      ∃ prof, verify p c e = .accept out prof

end Verity.Constructions.Poub.Plan
