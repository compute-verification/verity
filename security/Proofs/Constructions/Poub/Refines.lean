import Proofs.Constructions.Poub.Verifier
import constructions.PoUB
import Mathlib.Logic.Equiv.List

/-!
# PoUB: the deployed check and the library's

The library (`experimental/constructions/PoUB`, namespace `Constructions.PoUB`) states the protocol over words, with
its primitives a `Scheme`. `scheme` is that structure at the deployed primitives: `Poub.seed`, the sketch and receipt
of `P2`, the store's path check on a unit's four blocks, a pass's leaf check, and the proof layer's draw. A word is the
code of a deployed value (`code`, `uncode`).

* `opens_holds`, `checks_opens`: a receipt opens in the deployed sense (`Opens`) exactly when the library's check of it
  passes at `scheme` (`Receipt.checks`), so the deployed relation of a receipt is the library's `Receipt.Holds`.
* `accept_holds`: where the deployed check accepts, every receipt every window's coins sample holds in the library's
  sense, under the seed, root and plan the replayed session has for its pass.
* `Refines`, a `Prop`, not proved: the same for the whole check on the decoded messages. Its docstring names the four
  lemmas it needs.
* `SamplerFair`, a `Prop`, not proved: the deployed draw is `Fair`, the hypothesis of the library's headline.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.Library

open _root_.Poub _root_.Poub.P2 _root_.Poub.Session
open _root_.Constructions

instance : Encodable ByteArray :=
  Encodable.ofLeftInjection (fun b => b.data.toList.map UInt8.toNat) (fun l => some ⟨(l.map UInt8.ofNat).toArray⟩)
    fun b => by cases b; simp [List.map_map, Function.comp_def]

/-- A deployed value as a word. -/
def code {α : Type} [Encodable α] (a : α) : ℕ := Encodable.encode a

/-- The value a word is the code of. -/
def uncode {α : Type} [Encodable α] [Inhabited α] (n : ℕ) : α := (Encodable.decode n).getD default

@[simp] theorem uncode_code {α : Type} [Encodable α] [Inhabited α] (a : α) : uncode (code a) = a := by
  simp [uncode, code]

/-- A unit's four blocks, from the word that codes them. -/
def blocksOf (data : ℕ) : Array ByteArray := (uncode data : List ByteArray).toArray

/-- The four blocks' paths, from the word that codes them. -/
def pathsOf (path : ℕ) : Array (Array ByteArray) := ((uncode path : List (List ByteArray)).map List.toArray).toArray

/-- A receipt's leaf, its salt and its path, from the word that codes them. -/
def leafOf (path : ℕ) : ByteArray × ByteArray × List ByteArray := uncode path

open Classical in
/-- **The library's primitives at the deployed ones**, for a store's registration and a pass's plan. The close is not
instantiated: the deployed close signs the log's canonical lines, clock readings included, which the library's messages
do not hold (`P2Protocol.closeRefusal`, in `Relation`). A draw that runs out samples a receipt that does not exist, so
its window fails as the deployed session does. -/
noncomputable def scheme (reg : P2.Registration) (plan : Plan) (width coinWidth : ℕ) : PoUB.Scheme where
  seed c i prev := code (Poub.seed (uncode c) i (uncode prev))
  sketch seed data :=
    code (int32s (unitSketch (unitSigns (uncode seed) reg.rows) ((blocksOf data).foldl (· ++ ·) ByteArray.empty)))
  receipt seed g σ := code (unitReceipt (uncode seed) g (uncode σ))
  inStore root g data path :=
    decide (root = code reg.root) && decide ((blocksOf data).size = UNIT_BLOCKS) &&
      (List.range UNIT_BLOCKS).all fun b => reg.checkPath (UNIT_BLOCKS * g + b) (blocksOf data)[b]! (pathsOf path)[b]!
  inPass seed root p y path :=
    decide ((leafOf path).2.1.size = SALT_BYTES) &&
      verifyLeaf (uncode seed) plan (uncode root) p (leafOf path).1 (leafOf path).2.1 (leafOf path).2.2.toArray &&
      decide (leafReceipt (leafOf path).1 p plan.length = some (uncode y))
  sample coin U s :=
    match Spot.Draw.sampleUnits (.subset (min s U)) U (uncode coin) with
    | .ok (us, _) => us.toList
    | .error _ => [U]
  close _ := 0
  closes _ _ := true
  width := width
  coinWidth := coinWidth

/-- An opening as the library's three words: the blocks, their paths, and the leaf with its salt and path. -/
def wordsOf (o : P2.Opening) : List ℕ :=
  [code o.blocks.toList, code (o.paths.toList.map Array.toList), code (o.leaf, o.leafSalt, o.receiptPath.toList)]

/-- The library's receipt for position `p` of a pass under `seed`. -/
def receiptOfPass (seed : ByteArray) (pass : PassRecord) (p : ℕ) : PoUB.Receipt :=
  ⟨code seed, code pass.root, p, pass.plan.block p⟩

/-- **A receipt that opens passes the library's check**, at the deployed primitives. -/
theorem opens_checks {reg : P2.Registration} {seed : ByteArray} {pass : PassRecord} {i p : ℕ} {o : P2.Opening}
    (h : Opens reg seed pass i p o) (D : PoUB.Session) (hD : D.storeRoot = code reg.root) (width coinWidth : ℕ) :
    (receiptOfPass seed pass p).checks (scheme reg pass.plan width coinWidth) D (code o.blocks.toList)
      (code (o.paths.toList.map Array.toList)) (code (o.leaf, o.leafSalt, o.receiptPath.toList)) = true := by
  have hb : blocksOf (code o.blocks.toList) = o.blocks := by simp [blocksOf]
  have hp : pathsOf (code (o.paths.toList.map Array.toList)) = o.paths := by
    simp [pathsOf, List.map_map, Function.comp_def]
  have hl : leafOf (code (o.leaf, o.leafSalt, o.receiptPath.toList)) = (o.leaf, o.leafSalt, o.receiptPath.toList) := by
    simp [leafOf]
  have hr : leafReceipt o.leaf p pass.plan.length =
      some (unitReceipt seed (pass.plan.block p)
        (int32s (unitSketch (unitSigns seed reg.rows) (o.blocks.foldl (· ++ ·) ByteArray.empty)))) := h.receipt
  simp only [PoUB.Receipt.checks, receiptOfPass, scheme, hD, hb, hp, hl, uncode_code, h.blocks, h.salt, h.leaf, hr,
    decide_true, Bool.true_and, Bool.and_true, List.all_eq_true, List.mem_range]
  exact fun b lt => h.stored b lt

/-- **A receipt that opens holds in the library's sense.** -/
theorem opens_holds {reg : P2.Registration} {seed : ByteArray} {pass : PassRecord} {i p : ℕ} {o : P2.Opening}
    (h : Opens reg seed pass i p o) (D : PoUB.Session) (hD : D.storeRoot = code reg.root) (width coinWidth : ℕ) :
    (receiptOfPass seed pass p).Holds (scheme reg pass.plan width coinWidth) D (code o.blocks.toList) :=
  PoUB.Receipt.holds_of_checks (opens_checks h D hD width coinWidth)

/-- **The converse: words that pass the library's check of a receipt are an opening of it.** For a receipt whose unit
is the plan's at its position, the opening the three words code opens it under the pass's root, as any pass `i`. -/
theorem checks_opens {reg : P2.Registration} {plan : Plan} (D : PoUB.Session) (hD : D.storeRoot = code reg.root)
    {width coinWidth : ℕ} {r : PoUB.Receipt} {data sp pp : ℕ} (i : ℕ) (head : Option ByteArray)
    (hu : r.unit = plan.block r.position)
    (ok : r.checks (scheme reg plan width coinWidth) D data sp pp = true) :
    Opens reg (uncode r.seed) ⟨uncode r.root, plan, head⟩ i r.position
      ⟨i, r.position, blocksOf data, pathsOf sp, (leafOf pp).1, (leafOf pp).2.1, (leafOf pp).2.2.toArray⟩ := by
  simp only [PoUB.Receipt.checks, scheme, hD, decide_true, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true, List.mem_range, uncode_code, hu] at ok
  obtain ⟨⟨hsize, hstored⟩, ⟨hsalt, hleaf⟩, hrec⟩ := ok
  exact ⟨⟨rfl, rfl⟩, hsize, hstored, hsalt, hleaf, hrec⟩

/-- **Where the deployed check accepts, every sampled receipt holds in the library's sense.** For each of the six
windows: the coins its close released draw its sample, the log presents an opening for each drawn receipt, and each
holds at the deployed primitives, under its pass's seed, root and plan as the replayed session has them. -/
theorem accept_holds {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence}
    {out : P2Protocol.Public} {prof : Lean.Json} (ok : verify p c e = .accept out prof) (D : PoUB.Session)
    (hD : D.storeRoot = code c.held.reg.root) (width coinWidth : ℕ) :
    ∃ s, P2Protocol.replay p c e = .ok s ∧ ∀ t < 6, ∃ coin ds os, Released e t coin ∧
      receiptSample s.params.samples coin (lengths s t) = some ds ∧ Presented e t os ∧ os.size = ds.size ∧
      ∀ k, ∀ _ : k < ds.size,
        (receiptOfPass ((s.record t).seedOf ds[k]!.1) (s.record t).passes[ds[k]!.1]! ds[k]!.2).Holds
          (scheme c.held.reg (s.record t).passes[ds[k]!.1]!.plan width coinWidth) D (code os[k]!.blocks.toList) := by
  obtain ⟨s, -, -, hs, -, -, haud, -⟩ := relation_of_accept ok
  refine ⟨s, hs, fun t lt => ?_⟩
  obtain ⟨-, coin, ds, os, hrel, hdraw, -, -, -, hpres, hsz, hopen⟩ := haud t lt
  refine ⟨coin, ds, os, hrel, hdraw, hpres, hsz, fun k hk => ?_⟩
  have := hopen k hk
  rw [← getElem!_pos ds k hk] at this
  exact opens_holds this D hD width coinWidth

/-! ## What is not proved -/

/-- The library's session for a deployed commitment: the pinned session's windows, samples and fewest passes, at most
`2^64 − 1` receipts a window, every pass the held plan's units, the store's root, and the registration's digest before
the first pass. -/
noncomputable def session (c : P2Protocol.Commitment) : PoUB.Session where
  windows := P2Session.SESSION.windows
  samples := P2Session.SESSION.samples
  minPasses := P2Session.SESSION.passes
  cap := 2 ^ 64 - 1
  plan _ _ := (List.range c.held.plan.length).map c.held.plan.block
  storeRoot := code c.held.reg.root
  start := code c.held.reg.digest

/-- `ms` is the log's messages as the library's words: for each window, the session's challenge and roots, the coins a
close released, and the openings a line presents; a last word for the close. -/
def Decoded (e : P2Protocol.Evidence) (s : Session.State) (ms : List (List ℕ)) : Prop :=
  ms.length = 4 * 6 + 2 ∧ ∀ t < 6,
    ms.getD (PoUB.challengeIx t) [] = [code s.windows[t]!.challenge] ∧
    ms.getD (PoUB.rootsIx t) [] = s.windows[t]!.roots.toList.map code ∧
    ∃ coin os, Released e t coin ∧ Presented e t os ∧ ms.getD (PoUB.closingIx t) [] = [code coin] ∧
      ms.getD (PoUB.openingsIx t) [] = os.toList.flatMap wordsOf

/-- **The refinement of the whole check**, not proved: where the deployed check accepts, the library's check accepts
the decoded messages, at the deployed primitives and the commitment's session. `accept_holds` is its part about the
receipts. What it needs beyond that, each a statement about a session `s` that a log replays to and one of its windows:

1. every pass's plan is the held plan and its head is none (`AcceptSession.lean` proves this of its own log only), so
   that `(s.record t).seedOf i` is `Poub.seed` of the challenge, `i` and the root sent before pass `i`;
2. the library's `place` of a unit `u` below the window's receipts is `Sound.lean`'s `place` of it;
3. a window's receipts are at most `2^64 − 1` (the session refuses `RECEIPT_LIMIT`);
4. window 0's previous root is the registration's digest, and a later window's the last root of the one before. -/
def Refines : Prop :=
  ∀ (p : P2Protocol.Params) (c : P2Protocol.Commitment) (e : P2Protocol.Evidence) (out : P2Protocol.Public)
    (prof : Lean.Json) (width coinWidth : ℕ), verify p c e = .accept out prof →
    ∃ s ms, P2Protocol.replay p c e = .ok s ∧ Decoded e s ms ∧
      PoUB.accepts (scheme c.held.reg c.held.plan width coinWidth) (session c) ms = true

/-- Every byte string of a length. -/
def strings : ℕ → List (List UInt8)
  | 0 => [[]]
  | n + 1 => (List.range 256).flatMap fun x => (strings n).map (UInt8.ofNat x :: ·)

/-- **The deployed draw is fair**, not proved; the hypothesis of the library's headline at the deployed primitives.
Over the closing coins of `length` bytes, each read whole: a set of more than 2.71% of a window's receipts is missed by
at most `2^-40 + 1,024/2^64` of the coins, the error the deployed check publishes for a window's share of its
samples. The deployed package proves the sampling bound as a probability (`sampling`, `Audited.shown`,
`FlockSoundness.Discharge.Exec.subset_spec`); `length` is the bytes a close releases (`Verifier.withCoin`). -/
def SamplerFair (length : ℕ) : Prop :=
  ∀ (reg : P2.Registration) (plan : Plan) (D : PoUB.Session) (width coinWidth : ℕ), D.samples = 1024 →
    D.cap = 2 ^ 64 - 1 → (∀ l ∈ strings length, code (⟨l.toArray⟩ : ByteArray) < 2 ^ coinWidth) →
    PoUB.Fair (scheme reg plan width coinWidth) D ((strings length).map fun l => code (⟨l.toArray⟩ : ByteArray))
      271 10000 (2 ^ 24 + 1024) (2 ^ 64)

end Verity.Constructions.Poub.Library
