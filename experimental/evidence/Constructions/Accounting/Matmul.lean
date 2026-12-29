module

public import constructions.Common.Matmul
public import Definitions.Pouw.D1
public import Definitions.Pouw.NCP.RouteU
public import Definitions.Pouw.PearlC.RowSem
public import Definitions.Pouw.PearlC.Device
public import Definitions.Pouw.PearlC.NoiseSha512
public import PouwPearlPlus.Rule

/-! D1, NCP and Pearl on the declared operands. The interaction supplies the challenge.
    Derive noise for the full unit before selecting individual rows and columns. -/
@[expose] public section
set_option autoImplicit false
namespace Constructions.Matmul
open Common

open Pouw.D1 (blockEnd nSegments)

/-- Save the accumulator at each block end, including a possible short tail. -/
def blockEnds {α : Type} (d depth : Nat) (acc : Nat → α) (t : Fin (nSegments d depth)) :=
  acc (blockEnd d depth t)

namespace INT
open Pouw Pouw.D1
variable {m k n r : Nat}

def dot (depth : Nat) (a b : Fin k → ℤ) : ℤ :=
  accW (fun l => if h : l < k then a ⟨l,h⟩ * b ⟨l,h⟩ else 0) depth

def mul (A : Matrix ℤ m k) (B : Matrix ℤ k n) := matmul (dot k) A B

def add (A B : Matrix ℤ m n) : Matrix ℤ m n :=
  fun i j => wrap32 (A i j + B i j)

def sub (A B : Matrix ℤ m n) : Matrix ℤ m n :=
  fun i j => wrap32 (A i j - B i j)

def addNoise (factors : Matrix ℤ m r × Matrix ℤ r k) (A : Matrix ℤ m k) :=
  add A (mul factors.1 factors.2)

def removeNoise (factorsA : Matrix ℤ m r × Matrix ℤ r k)
    (factorsB : Matrix ℤ k r × Matrix ℤ r n)
    (A : Matrix ℤ m k) (b : Matrix ℤ k n) (T : Matrix ℤ m n) :=
  let AF := mul (mul A factorsB.1) factorsB.2
  let Eb := mul factorsA.1 (mul factorsA.2 b)
  sub (sub T AF) Eb

/-- T l is the noisy product after l terms. The response keeps every
block end, including the final block when d does not divide k. -/
def noisyMatmul (d : Nat)
    (factorsA : Matrix ℤ m r × Matrix ℤ r k)
    (factorsB : Matrix ℤ k r × Matrix ℤ r n)
    (A : Matrix ℤ m k) (B : Matrix ℤ k n) :=
  let a := addNoise factorsA A
  let b := addNoise factorsB B
  let T l := matmul (dot l) a b
  let Y := removeNoise factorsA factorsB A b (T k)
  (Y, blockEnds d k T)

/-- Read only the declared rectangle of a D1 matrix. -/
def restrict (m n : Nat) (A : Mat) : Matrix ℤ m n := fun i j => A i j

/-- E = EL · ER depends on the activation. F = FL · FR is weight noise. -/
def forcedMatmul {Q R S : Type} (scheme : Params Q R S) (oracle : Q → R) (workload : Workload) (unit : Nat)
    (challenge : S) (A : Mat) :=
  let sh := workload.layout.shape unit
  let B := workload.fixed (workload.layout.fixedId unit)
  let (EL, ER) := scheme.actF oracle challenge workload unit A
  let (FL, FR) := scheme.wtF oracle challenge workload unit
  noisyMatmul scheme.d
    (restrict sh.m scheme.r EL, restrict scheme.r sh.k ER)
    (restrict sh.k scheme.r FL, restrict scheme.r sh.n FR)
    (restrict sh.m sh.k A) (restrict sh.k sh.n B)

end INT

namespace NCP
open Pouw

/-- Route U uses the same block schedule as D1 on a product of depth 3k.
    The final accumulator already contains the useful result. -/
def forcedMatmul {Q R S : Type} (scheme : Pouw.NCP.Params Q R S) (oracle : Q → R)
    (workload : Workload) (unit : Nat) (challenge : S) (A : Mat) :=
  let sh := workload.layout.shape unit
  let B := workload.fixed (workload.layout.fixedId unit)
  let E := scheme.e1 oracle challenge workload unit A
  let (F, permutation) := scheme.wtNoise oracle challenge workload unit
  let T l := INT.restrict sh.m sh.n (Pouw.NCP.mmWU 128 sh.k A B E F permutation l)
  (T (3 * sh.k), blockEnds scheme.d (3 * sh.k) T)

end NCP

open Pouw.Fp8Atom Pouw.PearlC Pouw.PearlC.RowCircuit
open Pouw.PearlC.PeelExact Pouw.PearlC.PeelExactP
open PouwVerifier.PearlPlus.Rule (yOf)

variable {m k n : Nat}

/-- One side of the multiplication. The depth is measured in entries
of type α. For NVFP4 each entry is an optional scaled block of 16 codes. -/
structure NoisyOperand (α : Type) (m d : Nat) where
  codes : Matrix α m d
  basis : Matrix α d 32
  noise : Matrix Nat m 32
  scale : Fin m → Nat

variable {α : Type} {d : Nat}

/-- The three smaller products used to remove the noise. Order matters. -/
def removeNoise (dot : (Fin d → α) → (Fin d → α) → Option Nat)
    (a : NoisyOperand α m d) (b : NoisyOperand α n d)
    (T : Matrix (Option Nat) m n) : Matrix (Option Nat) m n :=
  let af := matmul dot a.codes b.basis
  let bf := matmul dot b.codes a.basis
  let gram := matmul dot (flip b.basis) a.basis
  fun i j => do
    let c ← T i j
    let x ← (List.ofFn (af i)).mapM id
    let y ← (List.ofFn (bf j)).mapM id
    let g ← (List.ofFn fun q => (List.ofFn (gram q)).mapM id).mapM id
    let pa ← paRow? (List.ofFn (a.noise i)) x
    let pb ← pbRow? (List.ofFn (b.noise j)) y g
    uWord? c pa pb

/-- Both Pearl formats commit to C and U. The application converts U
    with both original scales. Its choice of output cannot change either word. -/
def pearl (unscale : Nat → Nat → Nat → Option Nat)
    (dot : (Fin d → α) → (Fin d → α) → Option Nat)
    (a : NoisyOperand α m d) (b : NoisyOperand α n d) :=
  let C := matmul dot a.codes (flip b.codes)
  let U := removeNoise dot a b C
  let Y i j := (U i j).bind fun u => unscale u (a.scale i) (b.scale j)
  (Y, (C, U))

open PouwVerifier.PearlPlus.Words (Checked)

/-- The verifier hashes a tile only if both matrices have all their words. -/
def checkedWords {m n : Nat} (response : Matrix (Option Nat) m n × Matrix (Option Nat) m n) :
    Option Checked := do
  let read (M : Matrix (Option Nat) m n) :=
    (Array.ofFn M).mapM fun row => (Array.ofFn row).mapM id
  return ⟨← read response.1, ← read response.2⟩

namespace FP8

/-- An FP8 instruction consumes exactly 32 pairs, in nonempty groups.
    A shorter list of groups would silently discard the remaining products. -/
abbrev GroupSum := {s : Pipeline // s.groups.sum = 32 ∧ ∀ g ∈ s.groups, 0 < g}

def dot (accumulation : GroupSum) (a b : Fin k → Code) : Option Nat :=
  if 32 ∣ k then chainWordP? accumulation.val 4 (rowAtoms a b) else none

def addNoise (accumulation : GroupSum) (E : Matrix Code m 32) (F : Matrix Code k 32)
    (X : Matrix ℚ m k) : NoisyOperand Code m k :=
  let α i := alpha8 coreOps (encRow k (X i)) k
  let β i := wordVal (beta8 coreOps (encRow k (X i)) k)
  let codes := (pc8Form coreOps accumulation.val).quant (wordVal ∘ α) β X E F
  let e i q := codeBf16 (lineCodes (β i) (E i) q)
  ⟨codes, F, e, α⟩

def noisyMatmul (accumulation : GroupSum) (factors : Noise m n k 32)
    (A : Matrix ℚ m k) (B : Matrix ℚ k n) :=
  let a := addNoise accumulation factors.EA factors.FA A
  let b := addNoise accumulation factors.EB factors.FB (flip B)
  pearl yOf (dot accumulation) a b

/-- The FP8 reference stores the columns of B as rows of words. -/
def forcedMatmul (accumulation : GroupSum) (rootB : Nat → List Nat)
    (workload : Workload) (unit : Nat) (challenge : List Nat) (A : Codes) :=
  let sh := workload.layout.shape unit
  let weight := workload.layout.fixedId unit
  let B := workload.fixed weight
  let factors := NoiseSha512.unitNoise challenge (rootB weight) sh unit A
  noisyMatmul accumulation factors (wordsVal sh.m sh.k A) (flip (wordsVal sh.n sh.k B))

end FP8

namespace FP4
open Fp4 Fp4Dev

/-- One NVFP4 block owns its sixteen codes and its shared scale. -/
structure Block where
  codes : List Nib
  scale : Fin 256
  size : codes.length = 16

/-- Quantize each group of sixteen directly into the matrix entry that owns its scale. -/
def noisyRow (α β : ℚ) (x : Fin k → ℚ) (e : Fin 32 → Nib) (F : Matrix Nib k 32) :
    Fin (k / 16) → Option Block :=
  let chunks := ((List.ofFn fun t => nvf4NoiseElem α (x t) β e (F t)).mapM id).map (·.toChunks 16)
  fun i => do
    let blocks ← chunks
    let block ← blocks[i.val]?
    if h : block.length = 16 then
      let p := nvf4Block block
      return ⟨p.1, p.2, by simp [p, nvf4Block, h]⟩
    else none

/-- A column of the noise basis has unit scales. -/
def basisBlock (F : Matrix Nib k 32) (q : Fin 32) (i : Fin (k / 16)) : Block :=
  ⟨List.ofFn fun j : Fin 16 => F ⟨i.val * 16 + j.val, by omega⟩ q,
   scaleOne sm120Nvf4.fmt, List.length_ofFn⟩

/-- Present the codes and scales in the order the instruction consumes them. -/
def operand {b : Nat} (x : Fin b → Option Block) : Option Row4 := do
  let blocks ← (List.ofFn x).mapM id
  return ((blocks.map Block.codes).flatten, blocks.map Block.scale)

/-- This SM120 operation consumes four blocks per step. A partial
step must be rejected before any part of the row can be dropped. -/
def dot (k : Nat) (a b : Fin (k / 16) → Option Block) : Option Nat := do
  guard (0 < k ∧ 64 ∣ k)
  let x ← operand a
  let y ← operand b
  let c ← cTilde sm120Nvf4 x.1 y.1 x.2 y.2
  finite? c

def addNoise (E : Matrix Nib m 32) (F : Matrix Nib k 32)
    (X : Matrix ℚ m k) : NoisyOperand (Option Block) m (k / 16) :=
  let α i := alpha4 coreOps (encRow16 k (X i)) k
  let β i :=
    let w := beta4 coreOps (encRow16 k (X i)) k
    if (wordQ w).isSome then wordVal w else 0
  let codes i := noisyRow (wordVal (α i)) (β i) (X i) (E i) F
  let basis i q := some (basisBlock F q i)
  let e i := eTilde (E i) (e4m3 (β i))
  ⟨codes, basis, e, α⟩

/-- The NVFP4 reference ends at U. The caller supplies the application conversion,
    for example Pearl+'s yOf for checked BF16 before bias. -/
def noisyMatmul (unscale : Nat → Nat → Nat → Option Nat) (factors : Lines4 m n k)
    (A : Matrix ℚ m k) (B : Matrix ℚ k n) :=
  let a := addNoise factors.EA factors.FA A
  let b := addNoise factors.EB factors.FB (flip B)
  pearl unscale (dot k) a b

/-- FP4 h0 uses the commitment to the activation rows. The caller must provide
    the actual commitment function and the root of each declared weight. -/
def forcedMatmul (unscale : Nat → Nat → Nat → Option Nat)
    (rootA : List Nat → Nat → Codes → List Nat) (rootB : Nat → List Nat)
    (workload : Workload) (unit : Nat) (challenge : List Nat) (A : Codes) :=
  let sh := workload.layout.shape unit
  let weight := workload.layout.fixedId unit
  let B := workload.fixed weight
  let factors := NoiseSha512Fp4.unitNoise challenge (rootA challenge unit A) (rootB weight) sh unit
  noisyMatmul unscale factors (wordsVal sh.m sh.k A) (flip (wordsVal sh.n sh.k B))

end FP4
end Constructions.Matmul
