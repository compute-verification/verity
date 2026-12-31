module

public import Proofs.Constructions.FlockTyped.ZkWindowSplits
public import Proofs.Constructions.FlockTyped.DeployedHiddenPad
public import Proofs.Constructions.FlockTyped.DeployedOpeningPaths
public import Proofs.Flock.Soundness.ZK.Masking
public import Proofs.Flock.Soundness.Discharge.Composed.Pads
public import Mathlib.Algebra.Polynomial.Sequence

/-! Link 7 (`padding_at`): where the codes separate their positions (`CodesSeparate`), level 0's padding reaches every
vector of values at the rows both repetitions open, and each repetition's pads-code padding every vector at the columns
it shows. Level 0's X̂_c is a polynomial of degree c in the domain point (`xhatPoly`), so its padding's rows are an
interpolation's; the pads code's are a Vandermonde system's. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.FlockTyped
open Verity Verity.Security Common _root_.Polynomial

/-! ## Level 0's basis as polynomials -/

section basis
variable {F : Type} [Field F]

/-- The subspace polynomials at the normalisers `sv`: W₀ = X, W_{i+1} = W_i² + sv[i]·W_i. -/
noncomputable def subspacePoly (sv : List F) : ℕ → F[X]
  | 0 => Polynomial.X
  | i + 1 => subspacePoly sv i ^ 2 + C (sv.getD i 0) * subspacePoly sv i

theorem subspacePoly_monic (sv : List F) : ∀ i, (subspacePoly sv i).Monic ∧ (subspacePoly sv i).natDegree = 2 ^ i
  | 0 => ⟨monic_X, natDegree_X⟩
  | i + 1 => by
    obtain ⟨hm, hd⟩ := subspacePoly_monic sv i
    have hsq : (subspacePoly sv i ^ 2).natDegree = 2 ^ (i + 1) := by rw [hm.natDegree_pow, hd, pow_succ, mul_comm]
    have hlt : (C (sv.getD i 0) * subspacePoly sv i).degree < (subspacePoly sv i ^ 2).degree := by
      have hle : (C (sv.getD i 0) * subspacePoly sv i).degree ≤ (subspacePoly sv i).degree := by
        rw [← smul_eq_C_mul]
        exact degree_smul_le _ _
      rw [degree_eq_natDegree (hm.pow 2).ne_zero, hsq]
      refine lt_of_le_of_lt hle ?_
      rw [degree_eq_natDegree hm.ne_zero, hd, Nat.cast_lt]
      exact Nat.pow_lt_pow_right (by norm_num) (by omega)
    refine ⟨(hm.pow 2).add_of_left hlt, ?_⟩
    show (subspacePoly sv i ^ 2 + C (sv.getD i 0) * subspacePoly sv i).natDegree = _
    rw [natDegree_add_eq_left_of_degree_lt hlt, hsq]

theorem whatsGo_eval (sv : List F) (x : F) : ∀ (fuel i : ℕ) (out : List F),
    whatsGo sv fuel i ((subspacePoly sv i).eval x) out =
      out ++ (List.range fuel).map fun k => (subspacePoly sv (i + k)).eval x * (sv.getD (i + k) 0)⁻¹
  | 0, _, _ => by simp [whatsGo]
  | fuel + 1, i, out => by
    have step : (subspacePoly sv i).eval x * (subspacePoly sv i).eval x + sv.getD i 0 * (subspacePoly sv i).eval x =
        (subspacePoly sv (i + 1)).eval x := by
      simp only [subspacePoly, Polynomial.eval_add, Polynomial.eval_pow, Polynomial.eval_mul, Polynomial.eval_C]
      ring
    rw [whatsGo, step, whatsGo_eval sv x fuel (i + 1), List.range_succ_eq_map]
    simp only [List.map_cons, List.map_map, List.append_assoc, List.singleton_append, Nat.add_zero]
    congr 2
    refine List.map_congr_left fun k _ => ?_
    simp only [Function.comp_apply, Nat.add_succ, Nat.succ_add]

/-- Ŵ_i(ω_p) is W_i at ω_p over its normaliser. -/
theorem whats_getD (ω : ℕ → F) (sv : List F) (p n i : ℕ) (hi : i < n) :
    (whats ω sv p n).getD i 0 = (subspacePoly sv i).eval (ω p) * (sv.getD i 0)⁻¹ := by
  have h := whatsGo_eval sv (ω p) n 0 []
  rw [show (subspacePoly sv 0).eval (ω p) = ω p from Polynomial.eval_X] at h
  rw [whats, h, List.nil_append, List.getD_eq_getElem _ _ (by simpa using hi)]
  simp

/-- X̂_c on `n` bits at the normalisers `sv`, as a polynomial in the domain point. -/
noncomputable def xhatPoly (sv : List F) (n c : ℕ) : F[X] :=
  ∏ i ∈ Finset.range n, if c.testBit i then C (sv.getD i 0)⁻¹ * subspacePoly sv i else 1

theorem xhat_eval (ω : ℕ → F) (sv : List F) (n p c : ℕ) : xhat ω sv n p c = (xhatPoly sv n c).eval (ω p) := by
  rw [xhat, xhatFrom, Deployed.foldl_bits, one_mul, xhatPoly, Polynomial.eval_prod]
  refine Finset.prod_congr rfl fun i hi => ?_
  split_ifs
  · rw [whats_getD ω sv p n i (Finset.mem_range.1 hi)]
    simp only [Polynomial.eval_mul, Polynomial.eval_C, mul_comm]
  · rw [Polynomial.eval_one]

/-- Below 2^L, with the first L normalisers nonzero, X̂_c has degree c. -/
theorem xhatPoly_natDegree (sv : List F) (n L : ℕ) (hL : L ≤ n) (hsv : ∀ i < L, sv.getD i 0 ≠ 0) :
    ∀ c, c < 2 ^ L → xhatPoly sv n c ≠ 0 ∧ (xhatPoly sv n c).natDegree = c := by
  intro c
  induction c using Nat.strong_induction_on with
  | _ c ih =>
    intro hc
    rcases Nat.eq_zero_or_pos c with rfl | h0
    · have : xhatPoly sv n 0 = 1 := by simp [xhatPoly]
      simp [this]
    have hlt := Nat.lt_log2_self (n := c)
    have hle := Nat.log2_self_le (n := c) (by omega)
    have htL : c.log2 < L := (Nat.log2_lt (by omega)).2 hc
    have hlow : c - 2 ^ c.log2 < c := by have := Nat.one_le_two_pow (n := c.log2); omega
    obtain ⟨ne, deg⟩ := ih _ hlow (by omega)
    have top : xhatPoly sv n c = xhatPoly sv n (c - 2 ^ c.log2) * (C (sv.getD c.log2 0)⁻¹ * subspacePoly sv c.log2) :=
      Deployed.bits_top (fun i => C (sv.getD i 0)⁻¹ * subspacePoly sv i) n c h0 (lt_of_lt_of_le hc
        (Nat.pow_le_pow_right (by norm_num) hL))
    obtain ⟨hm, hd⟩ := subspacePoly_monic sv c.log2
    have hw : C (sv.getD c.log2 0)⁻¹ * subspacePoly sv c.log2 ≠ 0 :=
      mul_ne_zero (C_ne_zero.2 (inv_ne_zero (hsv _ htL))) hm.ne_zero
    refine ⟨top ▸ mul_ne_zero ne hw, ?_⟩
    rw [top, natDegree_mul ne hw, deg, natDegree_C_mul (inv_ne_zero (hsv _ htL)), hd]
    omega

/-- **The first t of level 0's X̂ span the degrees below t**, for t ≤ 2^L, with the first L normalisers nonzero. -/
theorem xhatPoly_span (sv : List F) (n L t : ℕ) (hL : L ≤ n) (ht : t ≤ 2 ^ L) (hsv : ∀ i < L, sv.getD i 0 ≠ 0)
    (P : F[X]) (hP : P.degree < t) : ∃ μ : Fin t → F, ∑ k, C (μ k) * xhatPoly sv n k.val = P := by
  have deg := xhatPoly_natDegree sv n L hL hsv
  let S : Sequence F :=
    { elems' := fun k => if k < t then xhatPoly sv n k else Polynomial.X ^ k
      degree_eq' := fun k => by
        split_ifs with hk
        · obtain ⟨ne, d⟩ := deg k (by omega)
          rw [degree_eq_natDegree ne, d]
        · exact degree_X_pow k }
  have hspan := S.span_degreeLT (m := t) fun i _ => isUnit_iff_ne_zero.2 (leadingCoeff_ne_zero.2 (S.ne_zero i))
  have himg : S '' Set.Iio t = Set.range fun k : Fin t => xhatPoly sv n k.val := by
    ext P
    constructor
    · rintro ⟨k, hk, rfl⟩
      exact ⟨⟨k, hk⟩, by show _ = if k < t then _ else _; simp [Set.mem_Iio.1 hk]⟩
    · rintro ⟨k, rfl⟩
      exact ⟨k.val, k.isLt, by show (if k.val < t then _ else _) = _; simp [k.isLt]⟩
  have hmem : P ∈ Submodule.span F (Set.range fun k : Fin t => xhatPoly sv n k.val) := by
    rw [← himg, hspan]
    exact mem_degreeLT.2 hP
  obtain ⟨μ, hμ⟩ := (Submodule.mem_span_range_iff_exists_fun F).1 hmem
  exact ⟨μ, by simpa only [smul_eq_C_mul] using hμ⟩

end basis

/-! ## The codes' positions -/

theorem positions_length_le {E : Type} (low : E → ℕ) (lv : Level) (coins : List E) :
    (positions low lv coins).length ≤ lv.queries := by
  simp only [positions, List.length_map, List.length_zip]
  refine (min_le_left _ _).trans (le_of_eq ?_)
  rw [List.length_flatMap]
  simp only [List.length_map, List.length_range]
  exact Deployed.strataOf_sum lv.d lv.queries lv.queries le_rfl

section padding
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ) (S : Constraints) (sl : MaskSlot) (c : MaskedSessionCoins F S) (M : Hm96Leaf leaf saltBits)

local notation "𝒯" => tableAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low S sl c M

omit [CharP F 2] [Extension F] [DecidableEq F] in
theorem opened0_length_le : (c.opened0 low).length ≤ (hiddenLevel0 S.m).tPad := by
  simp only [MaskedSessionCoins.opened0, Level.tPad]
  refine (List.dedup_sublist _).length_le.trans ?_
  rw [List.length_append]
  have h₁ := positions_length_le low (hiddenLevel0 S.m) c.first.query0.queries
  have h₂ := positions_length_le low (hiddenLevel0 S.m) c.second.query0.queries
  simp only [MaskedCoins.rows0]
  omega

/-- Level 0's padding spans fewer coefficients than its columns' code: t_pad ≤ 2^cols at every covered size. -/
theorem tPad_le (m : ℕ) (h₁ : 25 ≤ m) (h₂ : m ≤ 35) : (hiddenLevel0 m).tPad ≤ 2 ^ (hiddenLevel0 m).cols := by
  interval_cases m <;> decide

theorem getD_injective {α : Type} {l : List α} (d : α) (h : l.Nodup) :
    Function.Injective fun q : Fin l.length => l.getD q.val d := by
  intro a b e
  simp only [List.getD_eq_getElem _ _ a.isLt, List.getD_eq_getElem _ _ b.isLt] at e
  exact Fin.ext ((List.Nodup.getElem_inj_iff h).1 e)

theorem getD_mem {α : Type} {l : List α} (d : α) (q : Fin l.length) : l.getD q.val d ∈ l := by
  rw [List.getD_eq_getElem _ _ q.isLt]
  exact List.getElem_mem _

omit [DecidableEq F] in
/-- **Level 0's padding reaches the opened rows** (`Table.PadOnto`), where its domain separates them, its first `cols`
    normalisers are nonzero and its padding factor vanishes at no row. -/
theorem padOnto_at (hm₁ : 25 ≤ S.m) (hm₂ : S.m ≤ 35)
    (inj : ∀ p < 2 ^ (hiddenLevel0 S.m).d, ∀ p' < 2 ^ (hiddenLevel0 S.m).d, ω p = ω p' → p = p')
    (sv : ∀ i < (hiddenLevel0 S.m).cols, (svTable ω ((hiddenLevel0 S.m).cols + 1)).getD i 0 ≠ 0)
    (pad : ∀ p < 2 ^ (hiddenLevel0 S.m).d, padding + (whats ω (svTable ω ((hiddenLevel0 S.m).cols + 1)) p
      ((hiddenLevel0 S.m).cols + 1)).getD (hiddenLevel0 S.m).cols 0 ≠ 0) :
    (𝒯).PadOnto := by
  let lv := hiddenLevel0 S.m
  let svt := svTable ω (lv.cols + 1)
  let pos : Fin (c.opened0 low).length → ℕ := fun q => (c.opened0 low).getD q.val 0
  have hpos : ∀ q, pos q < 2 ^ lv.d := fun q => opened0_lt low S c _ (getD_mem 0 q)
  let b : Fin lv.tPad → F[X] := fun k => xhatPoly svt (lv.cols + 1) k.val
  let x : Fin (c.opened0 low).length → F := fun q => ω (pos q)
  let g : Fin (c.opened0 low).length → F := fun q =>
    padding + (whats ω svt (pos q) (lv.cols + 1)).getD lv.cols 0
  have hx : Function.Injective x := fun q q' e =>
    getD_injective 0 (opened0_nodup low S c) (inj _ (hpos q) _ (hpos q') e)
  have hsurj := FlockSoundness.ZK.padding_surjective b x hx g (fun q => pad _ (hpos q)) fun P hP => by
    rw [Fintype.card_fin] at hP
    exact xhatPoly_span svt (lv.cols + 1) lv.cols lv.tPad (by omega) (tPad_le S.m hm₁ hm₂) sv P
      (lt_of_lt_of_le hP (Nat.cast_le.2 (opened0_length_le low S c)))
  show Function.Surjective fun μ : Fin lv.tPad → F => fun q : Fin (c.opened0 low).length =>
    ∑ j, μ j * padCode0 ω padding S (pos q) j.val
  convert hsurj using 2 with μ
  funext q
  show _ = g q * (∑ k, C (μ k) * b k).eval (x q)
  rw [Polynomial.eval_finsetSum, Finset.mul_sum]
  refine Finset.sum_congr rfl fun j _ => ?_
  simp only [padCode0, Polynomial.eval_mul, Polynomial.eval_C, b, x, g, xhat_eval]
  ring

omit [DecidableEq F] in
/-- **Each repetition's pads-code padding reaches the shown columns** (`Table.PadsOnto`), where the pads code's points
    are distinct and nonzero, at coins of the deployed lengths. -/
theorem padsOnto_at (hc : c.Fit)
    (inj : ∀ i < 2 ^ innerDepth (padCount S), ∀ j < 2 ^ innerDepth (padCount S), point i = point j → i = j)
    (ne : ∀ j < 2 ^ innerDepth (padCount S), point j ≠ 0) : (𝒯).PadsOnto := by
  intro r
  have hlen := padsShown_fit low S c hc r
  let x : Fin innerQueries → F := fun k => point ((c.shown low r).getD k.val 0)
  have hmem : ∀ k : Fin innerQueries, (c.shown low r).getD k.val 0 < 2 ^ innerDepth (padCount S) := fun k =>
    padsShown_lt low _ _ _ (getD_mem 0 (Fin.cast hlen.symm k))
  have hx : Function.Injective x := fun k k' e => by
    have := getD_injective 0 (padsShown_nodup low (padCount S) (c.rep r).inner.columns)
      (a₁ := Fin.cast hlen.symm k) (a₂ := Fin.cast hlen.symm k') (inj _ (hmem k) _ (hmem k') e)
    exact Fin.ext (congrArg (fun q : Fin (padsShown (padCount S) low (c.rep r).inner.columns).length => q.val) this)
  exact FlockSoundness.Discharge.Composed.padsOnto_pow (nPad := innerPadding) (padCount S) x hx (fun k => ne _ (hmem k))
    (by decide)

end padding

section link
variable {F : Type} [Field F] [CharP F 2] [Extension F] [DecidableEq F] [Fintype F]
  (lagrange : F → Fin 64 → F) (skip : SkipDomain F) (pinned : Fin 7 → F) (packing : Packing F) (ω : ℕ → F)
  (padding : F) {Digest : Type} [Inhabited Digest] (node : Digest → Digest → Digest)
  (leaf : List Word → List Bool → Digest) (tauLeaf : Word → List Bool → Digest) (saltBits : ℕ) (point : ℕ → F)
  (low : F → ℕ)
  {Op : ℕ → Type} {Blind : Type} {width : ℕ} (D : CircuitDescription Op) (commit : Commitment Blind width)
  (constraints : DecidedStatement D commit → Constraints) (slot : DecidedStatement D commit → MaskSlot)

omit [DecidableEq F] [Fintype F] in
/-- **Link 7 holds**: where the codes separate their positions, the codes' paddings reach the opened positions. -/
theorem padding_at :
    PaddingAt lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low D commit constraints
      slot := by
  intro codes M s c cov hc
  obtain ⟨inj, ne, lv0⟩ := codes
  obtain ⟨ω_inj, sv, pad⟩ := lv0 _ cov.2.2.2.1 cov.2.2.2.2
  exact ⟨padOnto_at lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s)
      c M cov.2.2.2.1 cov.2.2.2.2 ω_inj sv pad,
    padsOnto_at lagrange skip pinned packing ω padding node leaf tauLeaf saltBits point low (constraints s) (slot s) c
      M hc (inj _ cov.2.2.2.1 cov.2.2.2.2) (ne _ cov.2.2.2.1 cov.2.2.2.2)⟩

end link

end Constructions.FlockTyped
