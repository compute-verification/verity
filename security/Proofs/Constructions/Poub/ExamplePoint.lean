import Proofs.Constructions.Poub.Example
import Proofs.Constructions.Poub.Numbers

/-!
# PoUB, an honest run with receipts left unsampled

`Example.lean`'s honest prover over a store of sixteen units (64 blocks), every pass reading all sixteen, with the
number of passes chosen per window (`counts`): five windows of four passes and a last of 80, so 64 receipts in each of
the first five and 1,280 in the last, 1,600 in all. The check opens `min(1,024, U_t)` a window: every receipt of the
first five and 1,024 of the last's 1,280, so 256 receipts are never opened. The deployed check accepts the attester's
log of the run (`evidenceOf`, the log the graph's run makes) and credits 1,565 receipts: the pooled bound
(`Pooled.pooled`) charges 35. The check is by evaluation (`#guard`), as `Example.lean`'s; `pooled_run` is the proved
bound at exactly these sizes. The graph's run through Core's interpreter is `Example.lean`'s, at the smallest session:
here its messages, bit lists, carry the openings' 17 MB a bit to a list cell, and its check would run twice.

What stops a larger run: the evaluation's time, in Lean's interpreter. Each receipt is a sketch, 16 ±1 dot products
with the unit's 8,224 bytes, which the prover computes once for each receipt and the check again for each one it
opens, and each pass derives its 16 sign rows from SHA-512. The check opens 1,344 receipts here; six windows of one
size past 1,024, where the pooled share is 0.45% (`sampling_play_even`), would open 6,144.
-/

set_option autoImplicit false

namespace Verity.Constructions.Poub.InGraph.ExamplePoint

open Rounds Rounds.Execution
open _root_.Poub
open Example (salt hexes lineOf challenges device session request signed sign)
open Lean (Json toJson)

/-- The store: sixteen units of four blocks, 64 blocks in all. -/
def store : ResourceAccounting.RateSketch.Data 16 257 0 ResourceAccounting.RateSketch.Sector
  | .inl (t, u) => fun i => Fin.ofNat 256 (7 * t + u * u + 3 * i + u * i)
  | .inr r => r.elim0

/-- The store's blocks, made once. -/
def stored : Array ByteArray := (Array.range 64).map (storeOf (fun _ => .empty) store)

def blocks (j : Nat) : ByteArray := stored[j]!

def leaves : Array ByteArray :=
  (Array.range 64).map fun j => PousVerifier.Merkle.packageLeaf (zeros P2.POUS_SALT_BYTES) (j / 4) (j % 4) (blocks j)

/-- The store registered under its own Merkle root, every pass reading all sixteen units. -/
def held : P2Session.Held :=
  ⟨⟨"n".toUTF8, 4, 16, zeros 64, zeros P2.POUS_SALT_BYTES, PousVerifier.Merkle.mth leaves 0 64, 16⟩,
    (Plan.make? #[(0, 16)] 16).getD (Plan.whole 16)⟩

def units : Array ByteArray := (Array.range 16).map (storeUnit blocks)

def blockHex : Array Json := stored.map fun b => .str (Flock.hexOf b)

def pathHex : Array Json := (Array.range 64).map fun j => hexes (PousVerifier.Merkle.path leaves j)

/-- The passes of each window: four in the first five, 80 in the last. -/
def counts : List Nat := [4, 4, 4, 4, 4, 80]

/-- Pass `i`'s receipt leaf under `seed`: each planned unit's receipt, in plan order (`Example.leafOf`). -/
def leafAt (seed : ByteArray) : ByteArray :=
  let signs := P2.unitSigns seed held.reg.rows
  (Array.range held.plan.length).foldl (fun b q =>
    let g := held.plan.block q
    b ++ P2.unitReceipt seed g (P2.int32s (P2.unitSketch signs units[g]!))) ByteArray.empty

/-- Every pass's seed, leaf and root, window `t` holding `counts[t]` passes. -/
def passes (ch : List ByteArray) : List (List (ByteArray × ByteArray × ByteArray)) :=
  ((List.range P2Session.SESSION.windows).foldl (fun (acc : Array (List (ByteArray × ByteArray × ByteArray)) × ByteArray) t =>
    let (ps, previous) := (List.range (counts.getD t 0)).foldl (fun (acc : Array (ByteArray × ByteArray × ByteArray) × ByteArray) i =>
      let seed := _root_.Poub.seed ((ch.getD t .empty).extract 0 Codec.COIN_BYTES) i acc.2
      let leaf := leafAt seed
      let d := treeDomain seed held.plan
      let root := d.root #[d.leaf 0 0 SCHEMA (_root_.Poub.hidden leaf salt)]
      (acc.1.push (seed, leaf, root), root)) (#[], acc.2)
    (acc.1.push ps.toList, previous)) (#[], held.reg.digest)).1.toList

def rootsOf (ps : List (List (ByteArray × ByteArray × ByteArray))) : List (List ByteArray) :=
  ps.map (·.map fun (_, _, root) => lineOf (Json.mkObj [("root", .str (Flock.hexOf root))]))

def openingsOf (ps : List (List (ByteArray × ByteArray × ByteArray))) (coins : List ByteArray) : List ByteArray :=
  ps.zipIdx.map fun (ps, t) =>
    let leaves := (ps.map fun (_, leaf, _) => Json.str (Flock.hexOf leaf)).toArray
    let ds := (receiptSample P2Session.SESSION.samples (coins.getD t .empty)
      (Array.replicate ps.length held.plan.length)).getD #[]
    let opening := fun ((i, q) : Nat × Nat) =>
      let js := (Array.range 4).map (4 * held.plan.block q + ·)
      Json.mkObj [("pass", toJson i), ("position", toJson q), ("blocks", .arr (js.map (blockHex[·]!))),
        ("paths", .arr (js.map (pathHex[·]!))), ("leaf", leaves[i]!), ("leaf_salt", .str (Flock.hexOf salt)),
        ("receipt_path", .arr #[])]
    lineOf (Json.mkObj [("openings", .arr (ds.map opening))])

def coins : List ByteArray := Example.coins

/-- The honest prover's passes at this run's challenges, its roots and its openings at this run's coins, each made once. -/
def honestPasses : List (List (ByteArray × ByteArray × ByteArray)) := passes challenges

def roots : List (List ByteArray) := rootsOf honestPasses

def openings : List ByteArray := openingsOf honestPasses coins

def commitment : P2Protocol.Commitment := ⟨held, .empty⟩

def params0 : P2Protocol.Params := ⟨0, request, session, held.reg.root, #[]⟩

/-- The key that verifies the attester's signature on this run's close. -/
def key : ByteArray :=
  let e := evidenceOf params0 commitment challenges roots coins openings (device .empty sign)
  ((signed (P2Close.closeRecord e.log.size e.close.chain)).map (·.1)).getD .empty

def params : P2Protocol.Params := { params0 with trusted := #[key] }

/-- The receipts each window holds, `U_t`: 64 in each of the first five, 1,280 in the last. -/
def sizes : Fin 6 → ℕ := ![64, 64, 64, 64, 64, 1280]

/-- What the deployed check credits the attester's log of the run, in bytes, if it accepts. -/
def credited : Option Nat :=
  match verify params commitment (evidenceOf params commitment challenges roots coins openings (device key sign)) with
  | .accept out _ => some out.qBytes
  | _ => none

-- The deployed check accepts the attester's log of the run, crediting 1,565 of its 1,600 receipts of 8,224 bytes (the
-- pooled bound charges 35).
#guard credited == some (1565 * P2.UNIT_BYTES)

open ResourceAccounting.Remote.Sample in
/-- **The pooled bound at this run's sizes, at `2^-40`, is under 34.31 receipts** of its 1,600: the first five windows
are opened whole, and the last's share is at most the budget over its 1,024 samples, `1,280/1,024 · B` with
`B = 1,344·(1 − 2^(-40/1,344)) ≤ 27.4432`. `sampling_play` at `δ = 2^-40` then bounds by `2^-40` plus the binding term the
probability that an accepted run of these sizes, holding no break, has 35 or more wrong receipts. -/
theorem pooled_run : pooled 6 sizes (fun t => min 1024 (sizes t)) Numbers.DELTA ≤ 3431 / 100 := by
  have hsh : Numbers.share 1344 Numbers.DELTA ≤ 20419 / 1000000 := by
    simpa using Numbers.share_le (S := 1344) (δ := Numbers.DELTA) (y := ((20419 : ℕ) : ℝ) / (1000000 : ℕ))
      (by norm_num) (Numbers.le_one (by norm_num) (by norm_num))
      (Numbers.pow_le_delta (by norm_num) (by norm_num) (by decide +kernel))
  refine Real.sSup_le ?_ (by norm_num)
  rintro x ⟨f, ⟨hf, hb⟩, rfl⟩
  have hS : ∑ t, min 1024 (sizes t) = 1344 := by decide
  rw [hS, Numbers.budget_eq] at hb
  have h0 := hf 0
  have h1 := hf 1
  have h2 := hf 2
  have h3 := hf 3
  have h4 := hf 4
  beta_reduce at hb ⊢
  rw [Fin.sum_univ_six] at hb ⊢
  simp only [sizes, Matrix.cons_val] at h0 h1 h2 h3 h4 hb ⊢
  norm_num at h0 h1 h2 h3 h4 hb ⊢
  linarith

end Verity.Constructions.Poub.InGraph.ExamplePoint
