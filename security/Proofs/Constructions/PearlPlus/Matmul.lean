module

public import evidence.Constructions.Accounting.Matmul
import Proofs.Pouw.PearlC.Block4Sem
public import Proofs.Pouw.Exact
import Proofs.Pouw.NCP.RouteUProofs
public import Proofs.Pouw.PearlC.TileValues

/-! Reference comparisons and tiling laws. The FP results concern
the supplied words and application conversion. They do not bound
numerical error or execution cost. -/
public section
set_option autoImplicit false
namespace Constructions.Matmul.INT
open Common Pouw Pouw.D1
variable {m k n r s t : Nat}

theorem noisyMatmul_tile (d : Nat)
    (E : Matrix ℤ m r × Matrix ℤ r k)
    (F : Matrix ℤ k r × Matrix ℤ r n)
    (I : Fin s → Fin m) (J : Fin t → Fin n) (A : Matrix ℤ m k) (B : Matrix ℤ k n) :
    Prod.map (tile I J) (fun xs l => tile I J (xs l)) (noisyMatmul d E F A B) =
      noisyMatmul d (rows I E.1, E.2) (F.1, cols J F.2) (rows I A) (cols J B) := rfl

private theorem partial_eq (A B : Mat) {l : Nat} (h : l ≤ k) :
    matmul (dot l) (restrict m k A) (restrict k n B) = restrict m n (mmW l A B) := by
  funext i j
  change accW (fun u => if _ : u < k then A i u * B u j else 0) l =
    accW (fun u => A i u * B u j) l
  induction l with
  | zero => rfl
  | succ l ih =>
    rw [accW, accW, ih (by omega)]
    split
    · rfl
    · omega

private theorem mul_eq (A B : Mat) :
    mul (restrict m k A) (restrict k n B) = restrict m n (mmW k A B) :=
  partial_eq A B (Nat.le_refl _)

private theorem add_eq (A B : Mat) :
    add (restrict m n A) (restrict m n B) =
      restrict m n (fun i j => wrap32 (A i j + B i j)) := rfl

end Constructions.Matmul.INT

namespace Constructions.Matmul
section
open Pouw INT
variable {Q R S : Type} {m k n : Nat}

/-- Local correctness for every challenge and every choice of noise factors. -/
theorem d1_correct (params : D1.Params Q R S) (oracle : Q → R) (instanceId weightId : Nat)
    (challenge : S) (A : Operand ℤ m k) (B : Operand ℤ k n) (i : Fin m) (j : Fin n)
    (hk : k ≤ 2 ^ 19 - 1)
    (ha : ∀ l < k, InInt7 (A.data i l)) (hb : ∀ l < k, InInt7 (B.data l j)) :
    (d1 params oracle instanceId weightId challenge A B).1 i j = mm k A.data B.data i j := by
  simp only [d1, noisyMatmul, addNoise, INT.removeNoise, mul_eq, add_eq]
  rw [partial_eq _ _ (Nat.le_refl _)]
  exact Proofs.int32Decode k params.r A.data B.data _ _ _ _ i j hk ha hb

theorem ncp_correct (params : NCP.Params Q R S) (oracle : Q → R) (instanceId weightId : Nat)
    (challenge : S) (A : Operand ℤ m k) (B : Operand ℤ k n) (i : Fin m) (j : Fin n)
    (hk : k ≤ 2 ^ 19 - 1)
    (ha : ∀ l < k, InInt7 (A.data i l)) (hb : ∀ l < k, InInt7 (B.data l j)) :
    (ncp params oracle instanceId weightId challenge A B).1 i j = mm k A.data B.data i j :=
  NCP.RouteUProofs.mmWU_full 128 _ _ _ hk ha hb

-- Resolve a declared instance only at the comparison with the security experiment.
theorem d1_reference (P : D1.Params Q R S) (H : Q → R) (c : S)
    (W : Workload) (u : Nat) (A : Mat) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let result := d1 P H u w c (m := sh.m) (k := sh.k) (n := sh.n) ⟨A⟩ ⟨W.fixed w⟩
    result.1 = restrict sh.m sh.n (P.refOut H c W u A) ∧
    ∀ t, result.2 t = restrict sh.m sh.n (P.refChecked H c W u A t) := by
  intro sh w result
  simp only [result, d1, noisyMatmul, addNoise, INT.removeNoise, mul_eq, add_eq]
  constructor
  · rw [partial_eq _ _ (Nat.le_refl _)]
    rfl
  · intro t
    exact partial_eq _ _ (min_le_right _ _)

theorem ncp_reference (P : NCP.Params Q R S) (H : Q → R) (c : S)
    (W : Workload) (u : Nat) (A : Mat) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let result := ncp P H u w c (m := sh.m) (k := sh.k) (n := sh.n) ⟨A⟩ ⟨W.fixed w⟩
    result.1 = restrict sh.m sh.n (P.refOutU 128 H c W u A) ∧
    ∀ t, result.2 t = restrict sh.m sh.n (P.YU 128 H c W u A t) :=
  ⟨rfl, fun _ => rfl⟩

end
open Common Pouw.Fp8Atom Pouw.PearlC Pouw.PearlC.RowCircuit
open Pouw.PearlC.PeelExact Pouw.PearlC.PeelExactP
open PouwVerifier.PearlPlus.Rule (yOf)

variable {m k n r s : Nat}

namespace FP8

/-- Arithmetic used by the Pearl+ verifier. -/
@[expose] def hopper : GroupSum := ⟨hopperE4m3K32, by decide⟩

theorem noisyMatmul_tile (p : GroupSum) (z : Noise m n k 32)
    (I : Fin r → Fin m) (J : Fin s → Fin n) (A : Matrix ℚ m k) (B : Matrix ℚ k n) :
    Prod.map (tile I J) (Prod.map (tile I J) (tile I J)) (noisyMatmul p z A B) =
      noisyMatmul p ⟨rows I z.EA, z.FA, rows J z.EB, z.FB⟩ (rows I A) (cols J B) := rfl

theorem removeNoise_eq (p : GroupSum) (hk : 32 ∣ k) (a : NoisyOperand Code m k) (b : NoisyOperand Code n k) :
    removeNoise (dot p) a b (matmul (dot p) a.codes (flip b.codes)) =
      peelExactP p.val 4 a.codes b.codes a.basis b.basis a.noise b.noise := by
  have eq : dot (k := k) p = fun x y => chainWordP? p.val 4 (rowAtoms x y) := by
    funext x y
    simp only [dot, hk, ↓reduceIte]
  rw [eq]
  rfl

theorem dot_value (p : GroupSum) (a b : Fin k → Code) {t : Nat}
    (h : dot p a b = some t) : Accum.chainP p.val 4 (rowAtoms a b) = wordQ t := by
  unfold dot at h
  split at h
  · exact TileCircuit.chainWordP_value p.val 4 _ h
  · contradiction

/-- On whole steps, the BF16 result comes from the reference corrected
word. Every returned response has the reference ticket value. -/
theorem noisyMatmul_reference {Q R S : Type} (p : GroupSum) (prices : Prices)
    (noise : (Q → R) → S → (W : Workload) → (u : Nat) → Codes →
      Noise (W.layout.shape u).m (W.layout.shape u).n (W.layout.shape u).k Params.pi.r)
    (H : Q → R) (c : S) (W : Workload) (u : Nat) (act : Codes)
    (hk : 32 ∣ (W.layout.shape u).k) :
    let sem := pc8Sem coreOps p.val noise
    let sh := W.layout.shape u
    let z := noise H c W u act
    let A := wordsVal sh.m sh.k act
    let B := wordsVal sh.n sh.k (W.fixed (W.layout.fixedId u))
    let result := noisyMatmul p z A (flip B)
    let ab := sem.unitChain H c W u act
    let ea i t := codeBf16 (lineCodes (sem.beta sh.k (A i)) (z.EA i) t)
    let eb j t := codeBf16 (lineCodes (sem.beta sh.k (B j)) (z.EB j) t)
    let U := peelExactP p.val 4 ab.1 ab.2 z.FA z.FB ea eb
    let scale x := alpha8 coreOps (encRow sh.k x) sh.k
    result.2.2 = U ∧
    (∀ i j, result.1 i j = (U i j).bind fun u => yOf u (scale (A i)) (scale (B j))) ∧
    (∀ i j, (U i j).bind wordQ = sem.unitUsefulDev (devAt p.val 4 prices) H c W u act i j) ∧
    (∀ i j t, result.2.1 i j = some t → (devAt p.val 4 prices).ticket ab.1 ab.2 i j = wordQ t) := by
  intro sem sh z A B result ab ea eb U scale
  let a := addNoise p z.EA z.FA A
  let b := addNoise p z.EB z.FB B
  have eq := removeNoise_eq p hk a b
  exact ⟨eq, fun i j => congrArg (fun M => (M i j).bind fun u => yOf u (a.scale i) (b.scale j)) eq,
    fun _ _ => rfl, fun i j _ h => dot_value p (a.codes i) (b.codes j) h⟩

end FP8

namespace FP4
open Fp4 Fp4Dev
variable (output : Nat → Nat → Nat → Option Nat)

theorem noisyMatmul_tile (z : Lines4 m n k)
    (I : Fin r → Fin m) (J : Fin s → Fin n) (A : Matrix ℚ m k) (B : Matrix ℚ k n) :
    Prod.map (tile I J) (Prod.map (tile I J) (tile I J)) (noisyMatmul output z A B) =
      noisyMatmul output ⟨rows I z.EA, z.FA, rows J z.EB, z.FB⟩ (rows I A) (cols J B) := rfl

private theorem collect {α : Type} {r : Nat} (f : Fin r → α) :
    (List.ofFn fun i => some (f i)).mapM id = some (List.ofFn f) := by
  induction r with
  | zero => rfl
  | succ r ih =>
    rw [List.ofFn_succ, List.ofFn_succ, List.mapM_cons, ih]
    rfl

/-- Direct quantization into scaled blocks gives exactly the reference codes and
    scales, including its failure when any noise atom is outside the model. -/
theorem operand_noisyRow (hk : 0 < k ∧ 64 ∣ k)
    (α β : ℚ) (x : Fin k → ℚ) (e : Fin 32 → Nib) (F : Matrix Nib k 32) :
    operand (noisyRow α β x e F) = formRow α β x e F := by
  let words := fun t : Fin k => nvf4NoiseElem α (x t) β e (F t)
  cases h : (List.ofFn words).mapM id with
  | none =>
    have he : noisyRow α β x e F = fun _ => none := by
      funext i
      unfold noisyRow
      simp only [words] at h
      simp [h]
    rw [he]
    simp only [words] at h
    simp only [formRow, h, Option.bind_eq_bind, Option.bind_none]
    have fail {r : Nat} (hr : 0 < r) : operand (fun _ : Fin r => none) = none := by
      cases r with
      | zero => omega
      | succ r =>
        unfold operand
        rw [List.ofFn_succ, List.mapM_cons]
        rfl
    exact fail (by omega)
  | some ds =>
    have len := (PeelExactProofs.mapM_ofFn words 0 h).1
    have div : 16 ∣ ds.length := by omega
    have count : (ds.toChunks 16).length = k / 16 := by
      rw [Freeze.length_toChunks_of_dvd (by decide) div, len]
    let chunk := fun i : Fin (k/16) => (ds.toChunks 16)[i.val]'(by omega)
    have size (i : Fin (k/16)) : (chunk i).length = 16 :=
      Freeze.length_getElem_toChunks_of_dvd (by decide) div _ _
    let block : Fin (k/16) → Block := fun i =>
      ⟨(nvf4Block (chunk i)).1, (nvf4Block (chunk i)).2, by simp [nvf4Block, size i]⟩
    simp only [words] at h
    have he : noisyRow α β x e F = fun i => some (block i) := by
      funext i
      have get : (ds.toChunks 16)[i.val]? = some (chunk i) := List.getElem?_eq_getElem (by omega)
      simp [noisyRow, h, get, size, block]
    have enum : List.ofFn chunk = ds.toChunks 16 := by
      apply List.ext_getElem (by simp [count])
      intros
      simp [chunk]
    rw [he]
    unfold operand
    rw [collect]
    simp only [formRow, h, Option.bind_eq_bind, Option.bind, Option.pure_def]
    rw [← enum]
    simp only [List.map_ofFn, Function.comp_def, block]

private theorem codes_eq (hk : 0 < k ∧ 64 ∣ k)
    (E : Matrix Nib m 32) (F : Matrix Nib k 32) (X : Matrix ℚ m k) (i : Fin m) :
    let w := beta4 coreOps (encRow16 k (X i)) k
    let β := if (wordQ w).isSome then wordVal w else 0
    operand ((addNoise E F X).codes i) =
      formRow (wordVal (alpha4 coreOps (encRow16 k (X i)) k)) β (X i) (E i) F :=
  operand_noisyRow hk _ _ _ _ _

private theorem basis_eq (hk : 0 < k ∧ 64 ∣ k)
    (E : Matrix Nib m 32) (F : Matrix Nib k 32) (X : Matrix ℚ m k) (q : Fin 32) :
    operand (flip (addNoise E F X).basis q) = some (colF F q, onesScales sm120Nvf4 k) := by
  change operand (fun i => some (basisBlock F q i)) = _
  unfold operand
  rw [collect]
  have flatten {b : Nat} (h : k = b * 16) :
      (List.ofFn fun i : Fin b => List.ofFn fun j : Fin 16 =>
        F ⟨i.val * 16 + j.val, by omega⟩ q).flatten = colF F q := by
    subst k
    unfold colF
    rw [List.ofFn_mul]
  simp only [Option.bind_eq_bind, Option.bind, Option.pure_def, List.map_ofFn,
    Function.comp_def, basisBlock, List.ofFn_const]
  exact congrArg some (Prod.ext (flatten (by omega)) rfl)

private theorem dot_eq (hk : 0 < k ∧ 64 ∣ k) (x y : Fin (k/16) → Option Block) :
    dot k x y = (do
      let a ← operand x
      let b ← operand y
      (cTilde sm120Nvf4 a.1 b.1 a.2 b.2).bind finite?) := by
  simp [dot, guard, hk.1, hk.2]

private theorem removeNoise_eq (hk : 0 < k ∧ 64 ∣ k)
    (a : NoisyOperand (Option Block) m (k/16)) (b : NoisyOperand (Option Block) n (k/16))
    (fa fb : Matrix Nib k 32) (A : Op4 m) (B : Op4 n)
    (ha : ∀ i, operand (a.codes i) = A i)
    (hb : ∀ j, operand (b.codes j) = B j)
    (hfa : ∀ q, operand (flip a.basis q) = some (colF fa q, onesScales sm120Nvf4 k))
    (hfb : ∀ q, operand (flip b.basis q) = some (colF fb q, onesScales sm120Nvf4 k)) :
    removeNoise (dot k) a b (matmul (dot k) a.codes (flip b.codes)) =
      peelFp4 sm120Nvf4 A B fa fb a.noise b.noise := by
  funext i j
  unfold removeNoise matmul flip peelFp4
  unfold flip at hfa hfb
  dsimp only
  simp only [dot_eq hk, ha, hb, hfa, hfb]
  cases A i <;> cases B j <;> rfl

private theorem dot_value (hk : 0 < k ∧ 64 ∣ k)
    (a : Op4 m) (b : Op4 n) (i : Fin m) (j : Fin n) {t : Nat}
    (x y : Fin (k / 16) → Option Block)
    (ha : operand x = a i) (hb : operand y = b j)
    (h : dot k x y = some t) : ticket4 sm120Nvf4 a b i j = wordQ t := by
  rw [dot_eq hk, ha, hb] at h
  obtain ⟨l, hl, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨r, hr, h⟩ := Option.bind_eq_some_iff.mp h
  obtain ⟨u, hu, h⟩ := Option.bind_eq_some_iff.mp h
  unfold finite? at h
  split at h
  · contradiction
  · cases Option.some.inj h
    unfold ticket4
    rw [hl, hr]
    change (cTilde sm120Nvf4 l.1 r.1 l.2 r.2).bind wordQ = _
    rw [hu]
    rfl

/-- The model determines U and the response. Apply any cellwise output conversion
    to the same U and both original scales. -/
theorem noisyMatmul_reference {Q R S : Type}
    (lines : (Q → R) → S → (W : Workload) → (u : Nat) → Codes →
      Lines4 (W.layout.shape u).m (W.layout.shape u).n (W.layout.shape u).k)
    (H : Q → R) (c : S) (W : Workload) (u : Nat) (act : Codes)
    (hk : 0 < (W.layout.shape u).k ∧ 64 ∣ (W.layout.shape u).k) :
    let sem := pc4Sem coreOps lines
    let sh := W.layout.shape u
    let z := lines H c W u act
    let A := wordsVal sh.m sh.k act
    let B := wordsVal sh.n sh.k (W.fixed (W.layout.fixedId u))
    let result := noisyMatmul output z A (flip B)
    let ab := sem.unitForm devFp4Sm120 H c W u act
    let ea i := eTilde (z.EA i) (e4m3 (sem.beta sh.k (A i)))
    let eb j := eTilde (z.EB j) (e4m3 (sem.beta sh.k (B j)))
    let U := peelFp4 sm120Nvf4 ab.1 ab.2 z.FA z.FB ea eb
    let scale x := alpha4 coreOps (encRow16 sh.k x) sh.k
    result.2.2 = U ∧
    (∀ i j, result.1 i j = (U i j).bind fun u => output u (scale (A i)) (scale (B j))) ∧
    (∀ i j, (U i j).bind wordQ = sem.unitUseful devFp4Sm120 H c W u act i j) ∧
    (∀ i j t, result.2.1 i j = some t → devFp4Sm120.ticket ab.1 ab.2 i j = wordQ t) := by
  intro sem sh z A B result ab ea eb U scale
  let a := addNoise z.EA z.FA A
  let b := addNoise z.EB z.FB B
  have ha : ∀ i, operand (a.codes i) = ab.1 i := codes_eq hk z.EA z.FA A
  have hb : ∀ j, operand (b.codes j) = ab.2 j := codes_eq hk z.EB z.FB B
  have eq := removeNoise_eq hk a b z.FA z.FB ab.1 ab.2 ha hb
    (basis_eq hk z.EA z.FA A) (basis_eq hk z.EB z.FB B)
  exact ⟨eq, fun i j => congrArg (fun M => (M i j).bind fun u => output u (a.scale i) (b.scale j)) eq,
    fun _ _ => rfl, fun i j _ h => dot_value hk ab.1 ab.2 i j (a.codes i) (b.codes j) (ha i) (hb j) h⟩

end FP4

-- At the experiment boundary, weights are stored by output column.
-- These equalities let both noisyMatmul_reference theorems apply verbatim.
theorem pearlFP8_reference {Q R : Type} (base : PearlCSem Q R (List Nat)) (H : Q → R)
    (params : FP8.GroupSum) (challenge : List Nat)
    (rootB : Nat → List Nat) (W : Workload) (u : Nat) (act : Codes) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let z := (sha512Sem base id rootB).noise H challenge W u act
    pearlFP8 params u (rootB w) challenge (m := sh.m) (k := sh.k) (n := sh.n)
      ⟨act⟩ ⟨flip (W.fixed w)⟩ =
    FP8.noisyMatmul params z (wordsVal sh.m sh.k act) (flip (wordsVal sh.n sh.k (W.fixed w))) := rfl

theorem pearlFP4_reference {Q R : Type} (base : Fp4Sem Q R (List Nat)) (H : Q → R)
    (params : FP4.Params) (challenge : List Nat)
    (rootB : Nat → List Nat) (W : Workload) (u : Nat) (act : Codes) :
    let sh := W.layout.shape u
    let w := W.layout.fixedId u
    let z := (sha512Fp4Sem base id params.rootA rootB).lines H challenge W u act
    pearlFP4 params u (rootB w) challenge (m := sh.m) (k := sh.k) (n := sh.n)
      ⟨act⟩ ⟨flip (W.fixed w)⟩ =
    FP4.noisyMatmul params.unscale z (wordsVal sh.m sh.k act) (flip (wordsVal sh.n sh.k (W.fixed w))) := rfl

/-- Choosing a different application conversion, even one that rejects a
    corrected word, cannot change the response. -/
theorem pearlFP4_response_eq (params : FP4.Params) (other : Nat → Nat → Nat → Option Nat)
    (instanceId : Nat) (rootB challenge : List Nat) (A : Operand Nat m k) (B : Operand Nat k n) :
    (pearlFP4 params instanceId rootB challenge A B).2 =
    (pearlFP4 {params with unscale := other} instanceId rootB challenge A B).2 := rfl

end Constructions.Matmul
