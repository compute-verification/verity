import Proofs.Constructions.Poub.Verifier
import constructions.PoUB
import Mathlib.Logic.Equiv.List
import Mathlib.Algebra.BigOperators.Fin
import Mathlib.Tactic.IrreducibleDef
import Properties.Spot.Draw

/-!
# PoUB: the deployed check and the library's

`scheme` is the library's primitives (`experimental/constructions/PoUB`) at the deployed ones, a word the code of a deployed
value. `opens_checks`, `checks_opens`: a receipt opens in the deployed sense exactly when the library's check passes there.
`accept_holds`: where the deployed check accepts, every sampled receipt holds in the library's sense.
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

/-- The bytes of the coins a close releases: a whole sample's, `sampleBytes` at the pinned 1,024 samples. Irreducible, so
no check unfolds a coin's bytes one by one. -/
irreducible_def COIN : ℕ := Session.sampleBytes P2Session.SESSION.samples 1

/-- A close's coins from the library's closing word, its bytes low first. -/
def coinOf (n : ℕ) : ByteArray :=
  Properties.Spot.bytesOf fun i : Fin COIN => ⟨n / 256 ^ (i : ℕ) % 256, Nat.mod_lt _ (by norm_num)⟩

/-- The library's closing word of a close's coins. -/
def coinWord (b : ByteArray) : ℕ :=
  (finFunctionFinEquiv fun i : Fin COIN => ((b.data.getD i 0).toFin : Fin 256)).val

theorem coinOf_coinWord {b : ByteArray} (h : b.size = COIN) : coinOf (coinWord b) = b := by
  have e : (fun i : Fin COIN => (⟨coinWord b / 256 ^ (i : ℕ) % 256, Nat.mod_lt _ (by norm_num)⟩ : Fin 256)) =
      fun i : Fin COIN => ((b.data.getD i 0).toFin : Fin 256) := by
    funext i
    have := congrFun (finFunctionFinEquiv.symm_apply_apply fun i : Fin COIN => ((b.data.getD i 0).toFin : Fin 256)) i
    rw [← this]
    exact Fin.ext (finFunctionFinEquiv_symm_apply_val _ _).symm
  unfold coinOf
  rw [e]
  refine ByteArray.ext (Array.ext (by simpa [Properties.Spot.bytesOf] using h.symm) fun i h1 h2 => ?_)
  simp [Properties.Spot.bytesOf, Array.getD_eq_getD_getElem?, Array.getElem?_eq_getElem h2]

/-- The receipts of `U` a closing word draws: the proof layer's draw on its bytes, or `U` itself where it runs out. -/
def draws (word U s : ℕ) : List ℕ :=
  match Spot.Draw.sampleUnits (.subset (min s U)) U (coinOf word) with
  | .ok (us, _) => us.toList
  | .error _ => [U]

theorem draws_ok {word U s read : ℕ} {us : Array ℕ}
    (h : Spot.Draw.sampleUnits (.subset (min s U)) U (coinOf word) = .ok (us, read)) : draws word U s = us.toList := by
  unfold draws
  rw [h]

open Classical in
/-- **The library's primitives at the deployed ones.** `closes` is not instantiated: the deployed close signs lines, clock
readings included, that the library's messages lack. A draw that runs out samples a receipt that does not exist. -/
noncomputable def scheme (reg : P2.Registration) (plan : Plan) (width : ℕ) : PoUB.Scheme where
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
  sample := draws
  close _ := 0
  closes _ _ := true
  width := width
  coinWidth := 8 * COIN

theorem scheme_sample (reg : P2.Registration) (plan : Plan) (width : ℕ) : (scheme reg plan width).sample = draws := rfl

/-- An opening as the library's three words: the blocks, their paths, and the leaf with its salt and path. -/
def wordsOf (o : P2.Opening) : List ℕ :=
  [code o.blocks.toList, code (o.paths.toList.map Array.toList), code (o.leaf, o.leafSalt, o.receiptPath.toList)]

/-- The library's receipt for position `p` of a pass under `seed`. -/
def receiptOfPass (seed : ByteArray) (pass : PassRecord) (p : ℕ) : PoUB.Receipt :=
  ⟨code seed, code pass.root, p, pass.plan.block p⟩

/-- **A receipt that opens passes the library's check**, at the deployed primitives. -/
theorem opens_checks {reg : P2.Registration} {seed : ByteArray} {pass : PassRecord} {i p : ℕ} {o : P2.Opening}
    (h : Opens reg seed pass i p o) (D : PoUB.Session) (hD : D.storeRoot = code reg.root) (width : ℕ) :
    (receiptOfPass seed pass p).checks (scheme reg pass.plan width) D (code o.blocks.toList)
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
    (h : Opens reg seed pass i p o) (D : PoUB.Session) (hD : D.storeRoot = code reg.root) (width : ℕ) :
    (receiptOfPass seed pass p).Holds (scheme reg pass.plan width) D (code o.blocks.toList) :=
  PoUB.Receipt.holds_of_checks (opens_checks h D hD width)

/-- **The converse: words that pass the library's check of a receipt are an opening of it.** For a receipt whose unit
is the plan's at its position, the opening the three words code opens it under the pass's root, as any pass `i`. -/
theorem checks_opens {reg : P2.Registration} {plan : Plan} (D : PoUB.Session) (hD : D.storeRoot = code reg.root)
    {width : ℕ} {r : PoUB.Receipt} {data sp pp : ℕ} (i : ℕ) (head : Option ByteArray)
    (hu : r.unit = plan.block r.position)
    (ok : r.checks (scheme reg plan width) D data sp pp = true) :
    Opens reg (uncode r.seed) ⟨uncode r.root, plan, head⟩ i r.position
      ⟨i, r.position, blocksOf data, pathsOf sp, (leafOf pp).1, (leafOf pp).2.1, (leafOf pp).2.2.toArray⟩ := by
  simp only [PoUB.Receipt.checks, scheme, hD, decide_true, Bool.true_and, Bool.and_eq_true, decide_eq_true_eq,
    List.all_eq_true, List.mem_range, uncode_code, hu] at ok
  obtain ⟨⟨hsize, hstored⟩, ⟨hsalt, hleaf⟩, hrec⟩ := ok
  exact ⟨⟨rfl, rfl⟩, hsize, hstored, hsalt, hleaf, hrec⟩

/-- **Where the deployed check accepts, every sampled receipt holds in the library's sense**: the log presents an opening for
each receipt a close's coins draw, and it holds under its pass's seed, root and plan. -/
theorem accept_holds {p : P2Protocol.Params} {c : P2Protocol.Commitment} {e : P2Protocol.Evidence}
    {out : P2Protocol.Public} {prof : Lean.Json} (ok : verify p c e = .accept out prof) (D : PoUB.Session)
    (hD : D.storeRoot = code c.held.reg.root) (width : ℕ) :
    ∃ s, P2Protocol.replay p c e = .ok s ∧ ∀ t < 6, ∃ coin ds os, Released e t coin ∧
      receiptSample s.params.samples coin (lengths s t) = some ds ∧ Presented e t os ∧ os.size = ds.size ∧
      ∀ k, ∀ _ : k < ds.size,
        (receiptOfPass ((s.record t).seedOf ds[k]!.1) (s.record t).passes[ds[k]!.1]! ds[k]!.2).Holds
          (scheme c.held.reg (s.record t).passes[ds[k]!.1]!.plan width) D (code os[k]!.blocks.toList) := by
  obtain ⟨s, -, -, hs, -, -, haud, -⟩ := relation_of_accept ok
  refine ⟨s, hs, fun t lt => ?_⟩
  obtain ⟨-, coin, ds, os, hrel, hdraw, -, -, -, hpres, hsz, hopen⟩ := haud t lt
  refine ⟨coin, ds, os, hrel, hdraw, hpres, hsz, fun k hk => ?_⟩
  have := hopen k hk
  rw [← getElem!_pos ds k hk] at this
  exact opens_holds this D hD width

end Verity.Constructions.Poub.Library
