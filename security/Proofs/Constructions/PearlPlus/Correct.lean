module

public import Proofs.Constructions.PearlPlus.Refines
public import Proofs.Pouw.PearlPlus.Semantics
public import Proofs.Pouw.PearlC.InertBound.SaltDeadStep
public import constructions.PearlPlus.Correct
meta import Proofs.Constructions.PearlPlus.Refines
meta import Proofs.Pouw.PearlPlus.Semantics
meta import Proofs.Pouw.PearlC.InertBound.SaltDeadStep
meta import constructions.PearlPlus.Correct

/-!
# PoUW: the useful output of a deployed tile, within its bound

`constructions/PearlPlus/Correct.lean` states the construction as g(x, c) = (f(x), T). The toy scheme's noise comes off
exactly. The deployed scheme's does not: the cast to E4M3 and every FP32 and BF16 step round, and the noise, so the
rounding, moves with the salt (the last `#guard` here; `PeelExactProofs.served_salt_dependent` by the kernel, at two
noises chosen as codes and not derived from salts).

* `plain` is the exact product of the rows' FP32 values. `unscale` divides the checked word `U` by both scales. The served y is `Rule.yOf` of the same three words, which rounds four times more: to y this
  file claims nothing.
* `deployed_within` is the law `Denoises` at the relation `Near`: ONE evaluation, any operands and salt, no assumption.
  At each cell on its range, the denoised word is within `cellBound` of the plain product.
* The range (`OnRange`) is `PeelExactProofs.PeelRange` at the tile's codes and noise, and α's not zero. It refuses a
  row with an E4M3 subnormal code; off it nothing is claimed.
* The bound (`cellBound`) is `peelBound`, what the peel's arithmetic rounds, plus `castErr`, what the two casts lose,
  over the two α's. Both are numbers of this tile, at this salt. `castErr` is not bounded here for all tiles: one cast
  is within `Forming.e4m3_err`.
  The bound is a worst case and loose: at small depth `peelBound` is a sizeable part of the product itself.
-/

@[expose] public section

set_option autoImplicit false

namespace Verity.Constructions.PearlPlus.Refines

open PouwCommit PouwVerifier.PearlPlus PouwVerifier.PearlPlus.Words
open _root_.Pouw.PearlC _root_.Pouw.Fp8Atom _root_.Pouw.PearlPlus.Bridge
open _root_.Pouw.PearlPlus.Bridge.SemSim _root_.Pouw.PearlPlus.Bridge.WordsSim
open _root_.Pouw.PearlC.PeelExact _root_.Pouw.PearlC.PeelExactP _root_.Pouw.PearlC.PeelExactProofs
open _root_.Constructions.PearlPlus (Operands)
open _root_.Constructions
open Matrix

/-- A finite FP32 word's value. -/
abbrev value : ℕ → ℚ := H1T.wordVal

/-! ## One cell, on the check's words -/

section Cell
variable (k : ℕ) (wn : FixedNoise) (ops : Ops) (i j : ℕ)

/-- Codes read as matrices: a cell's row of A′ and of B̃, their noise lines' BF16 words, and the bases. -/
def rowCodes (row : Array ℕ) : Matrix (Fin 1) (Fin k) Code := fun _ l => TileCircuit.code (row[l.val]!)
def lineWords (e : Array ℕ) : Matrix (Fin 1) (Fin 32) ℕ := fun _ t => codeBf16 (TileCircuit.code (e[t.val]!))
def basisCodes (basis : Array (Array ℕ)) : Matrix (Fin k) (Fin 32) Code :=
  fun l t => TileCircuit.code ((basis[l.val]!)[t.val]!)

/-- A formed row less its noise, exact. -/
def noiseless (row line : Array ℕ) (basis : Array (Array ℕ)) (l : Fin k) : ℚ :=
  (vals (rowCodes k row) - (lineWords line).map bfVal * (vals (basisCodes k basis))ᵀ) 0 l

/-- What the casts lose at a cell: the noiseless rows' products against the scaled operands'. -/
def castErr (a b : ℕ → ℚ) : ℚ :=
  ∑ l : Fin k, |noiseless k ops.a.codes[i]! ops.a.ep[i]! wn.fa l * noiseless k ops.b.codes[j]! ops.b.ep[j]! wn.fb l -
    value ops.a.alpha[i]! * a l * (value ops.b.alpha[j]! * b l)|

/-- What the peel's arithmetic rounds at a cell. -/
def cellPeelBound : ℚ :=
  peelBound (rowCodes k ops.a.codes[i]!) (rowCodes k ops.b.codes[j]!) (basisCodes k wn.fa) (basisCodes k wn.fb)
    (lineWords ops.a.ep[i]!) (lineWords ops.b.ep[j]!) 0 0

/-- The range `peelExactVal_err` states, at a cell. -/
def CellRange : Prop :=
  PeelRange (rowCodes k ops.a.codes[i]!) (rowCodes k ops.b.codes[j]!) (basisCodes k wn.fa) (basisCodes k wn.fb)
    (lineWords ops.a.ep[i]!) (lineWords ops.b.ep[j]!) 0 0

end Cell

theorem toFp8_code {w c : ℕ} (h : toFp8 w = .ok c) :
    c = (TileCircuit.code c).val ∧ (TileCircuit.code c).isNaN = false := by
  obtain ⟨hw, rfl⟩ := toFp8_ok h
  have e : Evaluate.Casts.f32ToE4m3Sat w = (e4m3Word w).val :=
    (congrFun Properties.Evaluator.Casts.f32ToE4m3Sat w).trans (CoreOps.pc8OpsAgree_coreOps.cast w)
  obtain ⟨x, hx⟩ := wordQ_of hw
  rw [e, TileCircuit.code_val]
  refine ⟨rfl, ?_⟩
  have := _root_.Pouw.PearlC.InertBound.e4m3Mag_le (abs_nonneg x)
  unfold e4m3Word
  rw [hx]
  simp only [Code.isNaN]
  split <;> simp <;> omega

/-- A row the cast wrote is codes, none NaN. -/
theorem codes_of_mapM {α : Type} [Inhabited α] {f : α → Reject ℕ} {xs : Array α} {ys : Array ℕ}
    (h : xs.mapM f = .ok ys) (cast : ∀ a c, f a = .ok c → ∃ w, toFp8 w = .ok c) :
    ∀ t < ys.size, ys[t]! = (TileCircuit.code ys[t]!).val ∧ (TileCircuit.code ys[t]!).isNaN = false := by
  obtain ⟨size, all⟩ := mapM_ok h
  intro t ht
  obtain ⟨w, hw⟩ := cast _ _ (all t (by omega))
  exact toFp8_code hw

/-- A formed side's row at depth k: its codes and its noise line. -/
theorem formed_row {rows eRows f : Array (Array ℕ)} {side : Formed} (h : formV1 rows eRows f = .ok side)
    (sizes : rows.size = eRows.size) (lines : ∀ y < eRows.size, (eRows[y]!).size = 32) {y : ℕ} (hy : y < side.codes.size) :
    side.codes.size = side.ep.size ∧ (side.codes[y]!).size = (rows[y]!).size ∧ (side.ep[y]!).size = 32 ∧
    (∀ t < (side.codes[y]!).size, (side.codes[y]!)[t]! = (TileCircuit.code (side.codes[y]!)[t]!).val) ∧
    ∀ t < 32, (side.ep[y]!)[t]! = (TileCircuit.code (side.ep[y]!)[t]!).val ∧
      (TileCircuit.code (side.ep[y]!)[t]!).isNaN = false := by
  obtain ⟨hc, he, -, all⟩ := formV1_ok h sizes
  obtain ⟨s, ρ, β, -, hep, hcodes⟩ := all y (by omega)
  have size := (mapM_ok hep).1.trans (lines y (by omega))
  refine ⟨by omega, by rw [(mapM_ok hcodes).1, Array.size_range], size, fun t ht => ?_, fun t ht => ?_⟩
  · refine (codes_of_mapM hcodes (fun a c e => ?_) t ht).1
    obtain ⟨w, -, e⟩ := bind_ok e
    exact ⟨w, e⟩
  · refine codes_of_mapM hep (fun a c e => ?_) t (by omega)
    obtain ⟨w, -, e⟩ := bind_ok e
    exact ⟨_, e⟩

/-- **The checked U of a cell is the pinned peel's**, on the codes the check formed: every step is a value. -/
theorem checked_peel {salt rootB : ByteArray} {wn : FixedNoise} {index k : ℕ} {rows cols : List ℕ}
    {aRows bRows : List ByteArray} {ops : Ops} {ch : Checked} (hwn : fixedNoise salt rootB k = .ok wn)
    (henc : encode salt rootB wn index k rows aRows cols bRows = .ok ops) (hch : checked ops = .ok ch) {i j : ℕ}
    (sizeA : rows.length = aRows.length) (sizeB : cols.length = bRows.length)
    (hi : i < aRows.length) (hj : j < bRows.length) :
    32 ∣ k ∧ ∃ v, wordQ (ch.u[i]!)[j]! = some v ∧
      peelExactVal (rowCodes k ops.a.codes[i]!) (rowCodes k ops.b.codes[j]!) (basisCodes k wn.fa) (basisCodes k wn.fb)
        (lineWords ops.a.ep[i]!) (lineWords ops.b.ep[j]!) 0 0 = some v := by
  have hadd := fp32AddIsTheSpec
  obtain ⟨-, hfaC, hfbC, hcolF, hgram⟩ := fixedNoise_ok hwn
  obtain ⟨-, -, -, hF⟩ := fixedNoiseIsTheSpec salt rootB _ wn hwn
  unfold encode at henc
  obtain ⟨ea, hea, henc⟩ := bind_ok henc
  obtain ⟨va, hva, henc⟩ := bind_ok henc
  obtain ⟨a, ha, henc⟩ := bind_ok henc
  try dsimp only at henc
  obtain ⟨eb, heb, henc⟩ := bind_ok henc
  obtain ⟨vb, hvb, henc⟩ := bind_ok henc
  obtain ⟨b, hb, henc⟩ := bind_ok henc
  obtain ⟨pas, hpas, henc⟩ := bind_ok henc
  obtain ⟨pbs, hpbs, henc⟩ := bind_ok henc
  obtain rfl := pure_ok henc
  unfold checked at hch
  try dsimp only at hch
  obtain ⟨c, hc, hch⟩ := bind_ok hch
  obtain ⟨uu, hu, hch⟩ := bind_ok hch
  obtain rfl := pure_ok hch
  try dsimp only
  obtain ⟨hvaS, hvaA⟩ := mapM_ok hva
  obtain ⟨heaS, heaA⟩ := mapM_ok hea
  obtain ⟨hvbS, hvbA⟩ := mapM_ok hvb
  obtain ⟨hebS, hebA⟩ := mapM_ok heb
  simp only [List.size_toArray, List.length_zip] at hvaS heaS hvbS hebS
  have haC := (formV1_ok ha (by omega)).1
  have hbC := (formV1_ok hb (by omega)).1
  have hi' : i < a.codes.size := by omega
  have hj' : j < b.codes.size := by omega
  obtain ⟨hase, hacs, haes, hac, hae⟩ := formed_row ha (by omega) (fun y hy => by
    have := heaA y (by simpa [List.length_zip] using (show y < min rows.length aRows.length by omega))
    exact (lineIsTheSpec _ 0 0 0 NORM_E 256 _ (by norm_num) (by norm_num) (Or.inl ⟨rfl, rfl⟩) this).1) hi'
  obtain ⟨hbse, hbcs, hbes, hbc, hbe⟩ := formed_row hb (by omega) (fun y hy => by
    have := hebA y (by simpa using (show y < cols.length by omega))
    exact (lineIsTheSpec _ 1 0 _ NORM_E 256 _ (by norm_num) (by norm_num) (Or.inl ⟨rfl, rfl⟩) this).1) hj'
  have parsed : ∀ {r : ByteArray} {w : Array ℕ}, parseRow r k = .ok w → w.size = k := by
    intro r w h
    unfold parseRow at h
    dsimp only at h
    split at h
    · obtain ⟨_, h1, -⟩ := bind_ok h
      exact (throw_ok h1).elim
    · simpa using (mapM_ok h).1
  have hka : (a.codes[i]!).size = k := hacs.trans (parsed (hvaA i (by simpa using (show i < aRows.length by omega))))
  have hkb : (b.codes[j]!).size = k := hbcs.trans (parsed (hvbA j (by simpa using (show j < bRows.length by omega))))
  obtain ⟨hcS, hcA⟩ := mapM_ok hc
  obtain ⟨-, hcxA⟩ := mapM_ok (hcA i hi')
  have hcxy := hcxA j hj'
  have hk32 := (chain_size hcxy).2
  have codeA : ∀ t (ht : t < k), (a.codes[i]!)[t]! = (rowCodes k a.codes[i]! 0 ⟨t, ht⟩).val :=
    fun t ht => hac t (by omega)
  have codeB : ∀ t (ht : t < k), (b.codes[j]!)[t]! = (rowCodes k b.codes[j]! 0 ⟨t, ht⟩).val :=
    fun t ht => hbc t (by omega)
  have col : ∀ q : Fin 32, ∀ t (ht : t < k), (wn.faCols[q.val]!)[t]! = ((basisCodes k wn.fa)ᵀ q ⟨t, ht⟩).val ∧
      (wn.fbCols[q.val]!)[t]! = ((basisCodes k wn.fb)ᵀ q ⟨t, ht⟩).val := by
    intro q t ht
    rw [((hcolF q.val q.isLt).2.2 t ht).1, ((hcolF q.val q.isLt).2.2 t ht).2]
    simp only [basisCodes, transpose_apply]
    rw [(hF t ht q).1, (hF t ht q).2, TileCircuit.code_val, TileCircuit.code_val]
    exact ⟨rfl, rfl⟩
  have hC := chain_ok hadd hka hkb codeA codeB hcxy
  have hG : ∀ p q : Fin 32, chainWordP? hopperE4m3K32 4
      (rowAtoms ((basisCodes k wn.fb)ᵀ p) ((basisCodes k wn.fa)ᵀ q)) = some ((wn.gram[p.val]!)[q.val]!) := fun p q =>
    chain_ok hadd (hcolF p.val p.isLt).2.1 (hcolF q.val q.isLt).1
      (fun t ht => (col p t ht).2) (fun t ht => (col q t ht).1) (hgram p.val p.isLt q.val q.isLt)
  obtain ⟨-, hpaS, af, haf, hpa⟩ := peelARow wn a pas i (fun q => TileCircuit.code (a.ep[i]!)[q.val]!) hpas hase hi' hfbC
    haes (fun q => (hae q.val q.isLt).1) (fun q => (hae q.val q.isLt).2)
  obtain ⟨hpbN, hpbS, bf, hbf, hpb⟩ := peelBRow wn b pbs j (fun q => TileCircuit.code (b.ep[j]!)[q.val]!)
    (fun p q => (wn.gram[p.val]!)[q.val]!) hpbs hbse hj' hbes (fun q => (hbe q.val q.isLt).1)
    (fun q => (hbe q.val q.isLt).2) (fun p q => ⟨rfl, WholeCircuit.chainWordP?_lt (hG p q), chainWordP?_wordQ (hG p q)⟩)
  have hAF : ∀ q : Fin 32, chainWordP? hopperE4m3K32 4 (rowAtoms (rowCodes k a.codes[i]! 0) ((basisCodes k wn.fb)ᵀ q)) =
      some (af q) := fun q => chain_ok hadd hka (hcolF q.val q.isLt).2.1 codeA (fun t ht => (col q t ht).2) (haf q)
  have hBF : ∀ q : Fin 32, chainWordP? hopperE4m3K32 4 (rowAtoms (rowCodes k b.codes[j]! 0) ((basisCodes k wn.fa)ᵀ q)) =
      some (bf q) := fun q => chain_ok hadd hkb (hcolF q.val q.isLt).1 codeB (fun t ht => (col q t ht).1) (hbf q)
  obtain ⟨-, huA⟩ := mapM_ok hu
  have hux := huA i (by rw [Array.size_range]; omega)
  rw [range_get! (show i < c.size by omega)] at hux
  obtain ⟨-, huxA⟩ := mapM_ok hux
  have huxy := huxA j (by rw [Array.size_range]; omega)
  rw [range_get! (show j < pbs.size by omega)] at huxy
  have hU := peel_uWord (WholeCircuit.chainWordP?_lt hC) (by omega) (by omega) huxy
  have finite : (wordQ ((uu[i]!)[j]!)).isSome :=
    foldlM_inv (fun w => (wordQ w).isSome) _ (fun w s w' _ hw => by
      obtain ⟨-, v, hv⟩ := PeelExactProofs.finite?_eq_some hw
      rw [(PeelExactProofs.finite?_eq_some hw).1, hv]; rfl) _ _ _ (chainWordP?_wordQ hC) hU
  obtain ⟨v, hv⟩ := Option.isSome_iff_exists.1 finite
  have peeled := peelExactP_of (Aq := rowCodes k a.codes[i]!) (Bq := rowCodes k b.codes[j]!) (beA := lineWords a.ep[i]!)
    (beB := lineWords b.ep[j]!) (i := 0) (j := 0) hC hAF hBF hG hpa hpb hU
  rw [peelExactP_hopper] at peeled
  refine ⟨Nat.dvd_of_mod_eq_zero (by omega), v, hv, ?_⟩
  unfold peelExactVal
  rw [peeled]
  exact hv

/-- **A cell of U**, on its range: within what the peel rounds and what the casts lose of the scaled plain product. -/
theorem cell_within {k : ℕ} (wn : FixedNoise) (ops : Ops) (i j : ℕ) (hk : 32 ∣ k) {v : ℚ} (a b : ℕ → ℚ)
    (peeled : peelExactVal (rowCodes k ops.a.codes[i]!) (rowCodes k ops.b.codes[j]!) (basisCodes k wn.fa)
      (basisCodes k wn.fb) (lineWords ops.a.ep[i]!) (lineWords ops.b.ep[j]!) 0 0 = some v)
    (range : CellRange k wn ops i j) :
    |v - value ops.a.alpha[i]! * value ops.b.alpha[j]! * ∑ l : Fin k, a l * b l| ≤
      cellPeelBound k wn ops i j + castErr k wn ops i j a b := by
  have near := peelExactVal_err _ _ _ _ _ _ 0 0 peeled range
  rw [uQ_cancel _ _ _ _ _ _ hk, mul_apply] at near
  refine (abs_sub_le _ _ _).trans (add_le_add near ?_)
  rw [Finset.mul_sum, ← Finset.sum_sub_distrib]
  refine (Finset.abs_sum_le_sum_abs _ _).trans (le_of_eq (Finset.sum_congr rfl fun l _ => ?_))
  simp only [noiseless, transpose_apply]
  congr 1
  ring

/-! ## The deployed scheme's construction -/

/-- The depth of a call's shape. -/
def depth (shape : List ℕ) : ℕ := match recordOf shape with
  | some (_, r, _) => r.matmul.k
  | none => 0

/-- Entry l of an opened row's value: its FP32 word's value, as the check parses the row. -/
def entry (k : ℕ) (v : List ℕ) (l : ℕ) : ℚ :=
  value ((parseRow (openedValue (bytesOf v)) k).toOption.getD #[])[l]!

/-- The exact product of the input words, before any device rounding. -/
def plain (x : Operands) (i j : ℕ) : ℚ :=
  ∑ l : Fin (depth x.shape), entry (depth x.shape) x.a[i]! l * entry (depth x.shape) x.b[j]! l

/-- Unscale the corrected word over the rationals. The final BF16 conversion is separate. -/
def unscale (_ : ℕ) (_ : Operands) (T : Ops × Checked) (i j : ℕ) : ℚ :=
  value (T.2.u[i]!)[j]! / (value T.1.a.alpha[i]! * value T.1.b.alpha[j]!)

/-- The fixed operand's noise at a salt, as the check derives it. -/
def noiseAt (salt : ℕ) (x : Operands) : FixedNoise := match operandOfWord x.rootB with
  | some (_, root) => (fixedNoise (uncode salt) root (depth x.shape)).toOption.getD default
  | none => default

/-- The cells the bound is claimed of: the peel's range, and α's not zero. -/
def OnRange (salt : ℕ) (x : Operands) (T : Ops × Checked) (i j : ℕ) : Prop :=
  CellRange (depth x.shape) (noiseAt salt x) T.1 i j ∧ value T.1.a.alpha[i]! ≠ 0 ∧ value T.1.b.alpha[j]! ≠ 0

/-- The bound at a cell. -/
def cellBound (salt : ℕ) (x : Operands) (T : Ops × Checked) (i j : ℕ) : ℚ :=
  (cellPeelBound (depth x.shape) (noiseAt salt x) T.1 i j +
      castErr (depth x.shape) (noiseAt salt x) T.1 i j (entry (depth x.shape) x.a[i]!) (entry (depth x.shape) x.b[j]!)) /
    |value T.1.a.alpha[i]! * value T.1.b.alpha[j]!|

/-- Outputs within the bound at each cell on its range, for as many opened rows as the tile has positions. -/
def Near (salt : ℕ) (x : Operands) (T : Ops × Checked) (y z : ℕ → ℕ → ℚ) : Prop :=
  x.tile.rows.length = x.a.length → x.tile.cols.length = x.b.length → ∀ i < x.a.length, ∀ j < x.b.length,
    OnRange salt x T i j → |y i j - z i j| ≤ cellBound salt x T i j

/-- Where the deployed product is defined, each of the check's steps is. -/
theorem product_some {width t salt rootB : ℕ} {shape : List ℕ} {g : PearlPlus.Tile}
    {a b : List (List ℕ)} {T : Ops × Checked} (h : (deployed width t).product salt ⟨rootB, shape, g, a, b⟩ = some T) :
    ∃ s r den n root wn, recordOf shape = some (s, r, den) ∧ operandOfWord rootB = some (n, root) ∧
      fixedNoise (uncode salt) root r.matmul.k = .ok wn ∧
      encode (uncode salt) root wn r.matmul.index r.matmul.k g.rows (a.map fun v => openedValue (bytesOf v))
        g.cols (b.map fun v => openedValue (bytesOf v)) = .ok T.1 ∧ checked T.1 = .ok T.2 := by
  unfold deployed at h
  dsimp only [Prove.product] at h
  split at h
  · rename_i s r den n root hr hx
    generalize hm : (do
      let wn ← fixedNoise (uncode salt) root r.matmul.k
      let ops ← encode (uncode salt) root wn r.matmul.index r.matmul.k g.rows
        (a.map fun v => openedValue (bytesOf v)) g.cols (b.map fun v => openedValue (bytesOf v))
      pure (ops, ← checked ops) : Reject (Ops × Checked)) = m at h
    cases m with
    | error e => cases h
    | ok T' =>
      obtain rfl := Option.some.inj h
      obtain ⟨wn, h1, hm⟩ := bind_ok hm
      obtain ⟨ops, h2, hm⟩ := bind_ok hm
      obtain ⟨ch, h3, hm⟩ := bind_ok hm
      obtain rfl := pure_ok hm
      exact ⟨s, r, den, n, root, wn, hr, hx, h1, h2, h3⟩
  · cases h

/-- **The deployed construction is correct within its bound**: U divided by both scales is within
`cellBound` of the plain product at every cell on its range. ONE evaluation, any operands and salt; no assumption. -/
theorem deployed_within (width t : ℕ) : (deployed width t).Denoises unscale fun c x T y => Near c x T y (plain x) := by
  intro salt x T made sizeA sizeB i hi j hj on
  obtain ⟨s, r, den, n, root, wn, hr, hx, hwn, henc, hch⟩ := product_some made
  obtain ⟨range, ha, hb⟩ := on
  have hd : depth x.shape = r.matmul.k := by simp [depth, hr]
  have hw : noiseAt salt x = wn := by simp [noiseAt, hx, hd, hwn, Except.toOption]
  rw [hd, hw] at range
  obtain ⟨hk, v, hv, peeled⟩ := checked_peel hwn henc hch (i := i) (j := j) (by simpa using sizeA)
    (by simpa using sizeB) (by simpa using hi) (by simpa using hj)
  have near := cell_within wn T.1 i j hk (entry r.matmul.k x.a[i]!) (entry r.matmul.k x.b[j]!) peeled range
  have scale : value T.1.a.alpha[i]! * value T.1.b.alpha[j]! ≠ 0 := mul_ne_zero ha hb
  have goal : |v / (value T.1.a.alpha[i]! * value T.1.b.alpha[j]!) -
      ∑ l : Fin r.matmul.k, entry r.matmul.k x.a[i]! l * entry r.matmul.k x.b[j]! l| ≤
      (cellPeelBound r.matmul.k wn T.1 i j +
        castErr r.matmul.k wn T.1 i j (entry r.matmul.k x.a[i]!) (entry r.matmul.k x.b[j]!)) /
        |value T.1.a.alpha[i]! * value T.1.b.alpha[j]!| := by
    rw [le_div_iff₀ (abs_pos.mpr scale), ← abs_mul]
    refine le_trans (le_of_eq (congrArg abs ?_)) near
    rw [sub_mul, div_mul_cancel₀ _ scale, mul_comm (∑ _, _)]
  have hu : value (T.2.u[i]!)[j]! = v := by simp [value, H1T.wordVal, hv]
  simp only [plain, unscale, cellBound]
  rw [hw, hd, hu]
  exact goal

/-- One requested tile in an accepted byte-level run. The first challenge
    and the registered roots agree with the declaration. Its leaf hashes
    both C and U. The bound applies before BF16 conversion, on its stated
    range, even when the separate work check returns false. -/
theorem opened_product (width : ℕ) {P : Params} {select : Rounds.Message → Option Declaration}
    (r : AcceptedRun Boundary.bytes P select) {c : ByteArray} {k : Coins}
    (hk : Coins.ofChallenge? c = some k) {w : Lean.Json}
    (ok : ∀ p ∈ r.passes, p.weightRoots.Perm (declaredRoots w) ∧ declaredSalt k w = .ok p.salt)
    {j tid u : ℕ} (requested : (j, tid) ∈ r.decoded.plan.todo) (atSlot : slot r.passes u = some (j, tid)) :
    let S := deployed width P.draws
    let roots := rootsOf (declaredRoots w)
    let ticket := ticketOf (declaredRoots w) r.passes
    let o := openingOf (openingAt r u)
    let challenge := S.salt (code c) roots
    ∃ flag call g root y, ∃ T : Prove.Product,
      (PearlPlus.tiles S ticket)[u]? = some (call, g) ∧ roots[call.operand]? = some root ∧
      let x : Operands := ⟨root, call.shape, g, o.a.map Prod.fst, o.b.map Prod.fst⟩
      S.decodedProduct unscale challenge x = some (y, T) ∧ Near challenge x T y (plain x) ∧
      S.opens (PearlPlus.domainT challenge (PearlPlus.tiles S ticket).length roots) ticket.root u
        (code (leaf T.2) :: o.blind) o.path = true ∧ S.within call.shape g T = flag := by
  obtain ⟨salted, registered, folded, counted⟩ := premises_declared width P.draws r hk ok
  obtain ⟨flag, holds⟩ := holds_of_opened width P.draws r salted registered folded counted requested atSlot
  exact ⟨flag, holds.result (deployed_within width P.draws)⟩

/-! ## The rounding moves with the salt -/

/-- The served y of the cell of two rows of 32 ones, at a salt and an empty root: `Rule.yOf` of the check's words. -/
def servedOnes (salt : ByteArray) : Option ℕ := (do
  let row : ByteArray := (List.range 32).foldl (fun b _ => b ++ Words.le 4 0x3F800000) .empty
  let wn ← fixedNoise salt .empty 32
  let ops ← encode salt .empty wn 0 32 [0] [row] [0] [row]
  let ch ← checked ops
  pure (Rule.yOf (ch.u[0]!)[0]! ops.a.alpha[0]! ops.b.alpha[0]!)).toOption.join

-- The plain product is 32, BF16 word 0x4200. The check's functions give 31.875 at one salt and 32.5 at another, so no
-- function of the operands alone is the served output. By evaluation, not a theorem: the kernel does not reach the noise.
#guard servedOnes ⟨#[0]⟩ = some 0x41FF
#guard servedOnes ⟨#[1]⟩ = some 0x4202

end Verity.Constructions.PearlPlus.Refines
