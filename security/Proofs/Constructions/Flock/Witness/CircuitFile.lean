module

public import Proofs.Flock.SessionLoop.Concrete.Inputs
public import Proofs.Flock.SessionLoop.Concrete.Sizes
public import Proofs.Flock.Soundness.Refine.Walk
public meta import Lean.Elab.SyntheticMVars

/-!
# A circuit file with a committed output, and what `HmOut.parseCommit` makes of it

The file of one unit, `copy16` (`FlockDeploy.Concrete.unitLaid`: 16 input bits copied to 16 output bits), whose input
row `x` and output row `out` are both `hm96-sha512/row/v1` rows hashed in the circuit: `FlockDeploy.Concrete`'s file with
a second row, a second `hm96` slot and the bindings the served statement `verity/flock-circuit` reads. The verifier's two
fixed nets are the parameters `ls` and `lh`, so that no term here asks the kernel to build them.

`parse_circ` walks `HmRow.parse` on the file's bytes (`bytesH`) to the circuit `circ`, and `commit_circ` is
`HmOut.parseCommit`'s. Their hypotheses are the facts `FixedNetsBuild` gives of the two nets, the file's two digests and
the canonical forms the parse compares.
-/

@[expose] public section

set_option autoImplicit false
set_option maxHeartbeats 0 -- the walks below step through the parse and leave closed checks to the kernel
set_option maxRecDepth 200000

namespace FlockArgument.Witness.Copy16

open _root_.Flock RecDeploy.VStarNets FlockVBridge.Names FlockDeploy.Concrete
open Lean (Json)

/-! ## Digests computed as the file compiles -/

/-- The bytes as one numeral, big-endian. -/
def natOf (b : ByteArray) : ℕ := b.data.toList.foldl (fun a x => 256 * a + x.toNat) 0

open Lean Meta Elab Term in
/-- The numeral the kernel's `whnf` takes the closed `e` to. -/
meta def kernelNat (e : Expr) : TermElabM ℕ := do
  match Kernel.whnf (← getEnv) {} e with
  | .ok (.lit (.natVal n)) => return n
  | _ => throwError "the kernel does not compute{indentExpr e}"

open Lean Meta Elab Term in
/-- `hex% b`: the lowercase hex of the closed bytes `b` as a string literal, which the kernel's `whnf` computes here. The
value is trusted nowhere: a theorem beside each use proves it is `hexOf b`. -/
elab "hex% " t:term : term => do
  let b ← elabTermEnsuringType t (mkConst ``ByteArray)
  synthesizeSyntheticMVarsNoPostponing
  let b ← instantiateMVars b
  let n ← kernelNat (mkApp (mkConst ``natOf) b)
  let size ← kernelNat (mkApp (mkConst ``ByteArray.size) b)
  let ds := (Nat.toDigits 16 n).map Char.toLower
  return mkStrLit (String.ofList (List.replicate (2 * size - ds.length) '0' ++ ds))

/-- The verifier's program: a descriptor of one primitive Definition, `copy16`. -/
def programH : ByteArray :=
  "{\"callees\":[],\"definitions\":{\"copy16\":{\"form\":\"primitive\"}},\"root\":\"copy16\",\"schema\":\"verity-ir/descriptor/v2\"}".toUTF8

/-- `program_sha512` of the program, as META binds it and as the partition's digest: `programH` is its own canonical text. -/
def progHex : String := hex% (Sha512.hash programH)

theorem progHex_eq : progHex = hexOf (Sha512.hash programH) := by decide +kernel

/-- The zero row's commitment under a zero salt, which the padding instance pins for both rows. -/
def dummyHex : String := hex% BC

theorem dummyHex_eq : dummyHex = hexOf BC := by decide +kernel

/-- ASCII characters as one numeral, a leading 1 before them. -/
def natOfChars (cs : List Char) : ℕ := cs.foldl (fun a c => 256 * a + c.toNat) 1

open Lean Meta Elab Term in
/-- `chars% cs`: the closed ASCII characters `cs` as a literal list, computed as `hex%` computes. -/
elab "chars% " t:term : term => do
  let cs ← elabTermEnsuringType t (← mkAppM ``List #[mkConst ``Char])
  synthesizeSyntheticMVarsNoPostponing
  let n ← kernelNat (mkApp (mkConst ``natOfChars) (← instantiateMVars cs))
  return toExpr ((Nat.digits 256 n).reverse.drop 1 |>.map Char.ofNat)

/-- Words of 64 bits as one numeral, the first the highest. -/
def natOfWords (ws : Array UInt64) : ℕ := ws.foldl (fun a w => 2 ^ 64 * a + w.toNat) 0

open Lean Meta Elab Term in
/-- `nat% n`: the closed numeral `n` as a literal, computed as `hex%` computes. -/
elab "nat% " t:term : term => do
  let n ← elabTermEnsuringType t (mkConst ``Nat)
  synthesizeSyntheticMVarsNoPostponing
  return mkRawNatLit (← kernelNat (← instantiateMVars n))

/-- The SHA-512 state after a row's prefix. -/
def midNat : ℕ := nat% (natOfWords (HmRow.midstate 64))

theorem midNat_eq : midNat = natOfWords (HmRow.midstate 64) := by decide +kernel

/-- Word `i` of that state, big-endian. -/
def midWord (i : ℕ) : ByteArray := ⟨(Array.range 8).map fun k => (midNat / 2 ^ (8 * (63 - (8 * i + k)))).toUInt8⟩

/-! The state's eight words, as META lists them. -/

def mid0 : String := hex% (midWord 0)
def mid1 : String := hex% (midWord 1)
def mid2 : String := hex% (midWord 2)
def mid3 : String := hex% (midWord 3)
def mid4 : String := hex% (midWord 4)
def mid5 : String := hex% (midWord 5)
def mid6 : String := hex% (midWord 6)
def mid7 : String := hex% (midWord 7)

theorem mids_eq : [mid0, mid1, mid2, mid3, mid4, mid5, mid6, mid7] = (List.range 8).map fun i => hexOf (midWord i) := by
  decide +kernel

/-- The words, with the quotes and commas between them. -/
def midChars : List Char :=
  mid0.toList ++ ['"', ',', '"'] ++ mid1.toList ++ ['"', ',', '"'] ++ mid2.toList ++ ['"', ',', '"'] ++ mid3.toList ++
    ['"', ',', '"'] ++ mid4.toList ++ ['"', ',', '"'] ++ mid5.toList ++ ['"', ',', '"'] ++ mid6.toList ++
    ['"', ',', '"'] ++ mid7.toList

/-! The file's META line, past `META `, is the segments below with the digests between them. -/

def meta0 : List Char :=
   ['{', '"', 'f', 'o', 'r', 'm', 'a', 't', '"', ':', '"', 'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i',
    't', '"', ',', '"', 's', 't', 'a', 't', 'e', 'm', 'e', 'n', 't', '"', ':', '"', 'v', 'e', 'r', 'i', 't', 'y', '/',
    'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i', 't', '"', ',', '"', 's', 'c', 'h', 'e', 'm', 'e', '"',
    ':', '"', 'f', 'r', 'a', 'm', 'e', '-', 'v', '3', '-', 's', 'h', 'a', '5', '1', '2', '/', 'h', 'm', '9', '6', '-',
    's', 'h', 'a', '5', '1', '2', '"', ',', '"', 'r', 'o', 'w', '_', 's', 'c', 'h', 'e', 'm', 'a', '"', ':', '"', 'h',
    'm', '9', '6', '-', 's', 'h', 'a', '5', '1', '2', '/', 'r', 'o', 'w', '/', 'v', '1', '"', ',', '"', 'p', 'r', 'o',
    'g', 'r', 'a', 'm', '_', 's', 'h', 'a', '5', '1', '2', '"', ':', '"']

def meta1 : List Char :=
   ['"', ',', '"', 'p', 'a', 'r', 't', 'i', 't', 'i', 'o', 'n', '"', ':', '{', '"', 'r', 'u', 'l', 'e', '"', ':', '"',
    'f', 'l', 'o', 'c', 'k', '-', 'c', 'i', 'r', 'c', 'u', 'i', 't', '/', 'u', 'n', 'i', 't', '-', 'c', 'o', 'v', 'e',
    'r', '/', 'v', '0', '"', ',', '"', 'd', 'i', 'g', 'e', 's', 't', '"', ':', '"']

def meta2 : List Char :=
   ['"', '}', ',', '"', 'p', 'o', 'r', 't', 's', '"', ':', '[', '[', '"', 'x', '"', ',', '6', '4', ',', '1', ']', ',',
    '[', '"', 'o', 'u', 't', '"', ',', '6', '4', ',', '1', ']', ']', ',', '"', 'i', 'n', 'p', 'u', 't', '_', 'p', 'o',
    'r', 't', 's', '"', ':', '1', ',', '"', 'r', 'o', 'w', 's', '"', ':', '[', '{', '"', 'p', 'r', 'e', 'f', 'i', 'x',
    '"', ':', '"', '7', '6', '6', '5', '7', '2', '6', '9', '7', '4', '7', '9', '2', 'f', '7', '3', '6', '8', '6', '1',
    '3', '5', '3', '1', '3', '2', '2', 'd', '7', '2', '6', 'f', '7', '7', '2', 'f', '7', '6', '3', '1', '0', '0', '0',
    '1', '1', '0', '0', '0', '0', '0', '0', '0', '4', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '"', ',', '"', 'm', 'i', 'd', 's', 't', 'a', 't', 'e', '"', ':', '[', '"']

def meta3 : List Char :=
   ['"', ']', ',', '"', 'p', 'a', 'd', '"', ':', '"', '8', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '8', '0', '0', '"', '}', ',', '{', '"', 'p', 'r', 'e', 'f', 'i',
    'x', '"', ':', '"', '7', '6', '6', '5', '7', '2', '6', '9', '7', '4', '7', '9', '2', 'f', '7', '3', '6', '8', '6',
    '1', '3', '5', '3', '1', '3', '2', '2', 'd', '7', '2', '6', 'f', '7', '7', '2', 'f', '7', '6', '3', '1', '0', '0',
    '0', '1', '1', '0', '0', '0', '0', '0', '0', '0', '4', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '"', ',', '"', 'm', 'i', 'd', 's', 't', 'a', 't', 'e', '"', ':', '[', '"']

def meta4 : List Char :=
   ['"', ']', ',', '"', 'p', 'a', 'd', '"', ':', '"', '8', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '0',
    '0', '0', '0', '0', '0', '0', '0', '0', '0', '0', '8', '0', '0', '"', '}', ']', ',', '"', 'r', 'o', 'w', '_', 'k',
    'e', 'y', '_', 's', 'h', 'a', '5', '1', '2', '"', ':', '"']

def meta5 : List Char :=
   ['"', ',', '"', 'k', '_', 'l', 'o', 'g', '"', ':', '2', '2', ',', '"', 'v', 'u', 's', '_', 'p', 'e', 'r', '_', 'b',
    'l', 'o', 'c', 'k', '"', ':', '1', ',', '"', 'u', 'n', 'i', 't', 's', '_', 'p', 'e', 'r', '_', 'v', 'u', '"', ':',
    '1', ',', '"', 'm', 'a', 's', 'k', '_', 'l', 'o', 'g', '"', ':', '1', '4', ',', '"', 'r', 'a', 'n', 'g', 'e', 's',
    '"', ':', '[', '{', '"', 't', 'y', 'p', 'e', '"', ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 'n', 'e', 't', '"',
    ':', '"', 'h', 'm', '9', '6', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '1', '8', ',', '"',
    'p', 'o', 's', '0', '"', ':', '0', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '2', '}', ',', '{', '"', 't', 'y',
    'p', 'e', '"', ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 'n', 'e', 't', '"', ':', '"', 's', 'h', 'a', '5', '1',
    '2', 'x', '3', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '1', '8', ',', '"', 'p', 'o', 's',
    '0', '"', ':', '2', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}', ',', '{', '"', 't', 'y', 'p', 'e', '"',
    ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 'n', 'e', 't', '"', ':', '"', 'u', 'n', 'i', 't', '"', ',', '"', 's',
    'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '9', ',', '"', 'p', 'o', 's', '0', '"', ':', '1', '5', '3', '6', ',',
    '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}', ',', '{', '"', 't', 'y', 'p', 'e', '"', ':', '"', 'm', 'a', 's',
    'k', '"', ',', '"', 's', 'l', 'o', 't', '_', 'l', 'o', 'g', '"', ':', '1', '4', ',', '"', 'p', 'o', 's', '0', '"',
    ':', '4', '9', ',', '"', 'c', 'o', 'u', 'n', 't', '"', ':', '1', '}', ']', ',', '"', 'l', 'e', 'a', 'v', 'e', 's',
    '_', 'i', 'n', '"', ':', '[', '[', '0', ']', ']', ',', '"', 'l', 'e', 'a', 'v', 'e', 's', '_', 'o', 'u', 't', '"',
    ':', '[', '[', '0', ']', ']', ',', '"', 'd', 'u', 'm', 'm', 'y', '"', ':', '{', '"', 'b', 'c', '"', ':', '[', '"']

def meta6 : List Char :=
   ['"', ',', '"']

def meta7 : List Char :=
   ['"', ']', ',', '"', 'o', 'u', 't', 'p', 'u', 't', 's', '"', ':', '[', '0', ']', '}', ',', '"', 'o', 'u', 't', '_',
    'p', 'o', 'r', 't', 's', '"', ':', '[', '[', '"', 'o', 'u', 't', '"', ',', '1', ']', ']', ',', '"', 'p', 'e', 'r',
    '_', 'v', 'u', '"', ':', '{', '"', 'h', 'm', '9', '6', '"', ':', '2', ',', '"', 's', 'h', 'a', '5', '1', '2', 'x',
    '3', '"', ':', '1', ',', '"', 'u', 'n', 'i', 't', '"', ':', '1', '}', ',', '"', 'w', 'i', 'r', 'e', 's', '"', ':',
    '[', '[', '"', 'h', 'm', '9', '6', '"', ',', '0', ',', '0', ',', '"', 's', 'h', 'a', '5', '1', '2', 'x', '3', '"',
    ',', '0', ',', '0', ']', ',', '[', '"', 'h', 'm', '9', '6', '"', ',', '1', ',', '0', ',', '"', 's', 'h', 'a', '5',
    '1', '2', 'x', '3', '"', ',', '0', ',', '1', ']', ']', ',', '"', 'l', 'e', 'a', 'f', '_', 's', 'c', 'h', 'e', 'm',
    'e', '"', ':', '{', '"', 'i', 'd', '"', ':', '"', 'h', 'm', '9', '6', '-', 's', 'h', 'a', '5', '1', '2', '/', 'v',
    '1', '"', ',', '"', 'i', 'n', 'n', 'e', 'r', '"', ':', '"', 's', 'h', 'a', '5', '1', '2', ' ', 'c', 'o', 'l', 'u',
    'm', 'n', ' ', 'd', 'i', 'g', 'e', 's', 't', '"', ',', '"', 'k', 'e', 'y', '"', ':', '"', 'd', 'e', 'f', 'a', 'u',
    'l', 't', '_', 'k', 'e', 'y', ',', ' ', 'a', ' ', 's', 't', 'a', 't', 'e', 'm', 'e', 'n', 't', ' ', 'c', 'o', 'n',
    's', 't', 'a', 'n', 't', ' ', 'f', 'o', 'r', ' ', 'e', 'v', 'e', 'r', 'y', ' ', 't', 'r', 'e', 'e', '"', ',', '"',
    'k', 'e', 'y', '_', 's', 'h', 'a', '5', '1', '2', '"', ':', '"']

def meta8 : List Char :=
   ['"', ',', '"', 's', 'a', 'l', 't', '_', 'b', 'y', 't', 'e', 's', '"', ':', '1', '9', '2', ',', '"', 's', 'a', 'l',
    't', '_', 's', 'o', 'u', 'r', 'c', 'e', '"', ':', '"', 'o', 's', ' ', 'b', 'y', 't', 'e', 's', ' ', '(', 'g', 'e',
    't', 'r', 'a', 'n', 'd', 'o', 'm', ')', ',', ' ', '1', '9', '2', ' ', 'p', 'e', 'r', ' ', 'l', 'e', 'a', 'f', ',',
    ' ', 'e', 'a', 'c', 'h', ' ', 't', 'r', 'e', 'e', '\'', 's', ' ', 'r', 'e', 'a', 'd', ' ', 'o', 'n', 'c', 'e',
    ',', ' ', 'n', 'e', 'v', 'e', 'r', ' ', 'r', 'e', 'u', 's', 'e', 'd', ' ', 'o', 'r', ' ', 's', 't', 'o', 'r', 'e',
    'd', '"', '}', '}']

/-- The file's META line, past `META `: the program's digest, the default key's, the rows' midstates and the zero row's
commitment stand between its segments. -/
def metaParts : List Char :=
  meta0 ++ progHex.toList ++ meta1 ++ progHex.toList ++ meta2 ++ midChars ++ meta3 ++ midChars ++ meta4 ++
    KH.toList ++ meta5 ++ dummyHex.toList ++ meta6 ++ dummyHex.toList ++ meta7 ++ KH.toList ++ meta8

/-- The file's META line, past `META `, as one literal list. -/
def metaH : List Char := chars% metaParts

theorem metaH_eq : metaH = metaParts := by decide +kernel

def metaS : String := String.ofList metaH

/-- META, as `JsonParse` reads it: each object's keys inserted in the order they arrive. -/
def mjH : Json :=
  .obj (((((((((((((((((((((((∅ : Std.TreeMap.Raw String Json compare).insert "format" (.str "flock-circuit")).insert "statement" (.str "verity/flock-circuit")).insert "scheme" (.str "frame-v3-sha512/hm96-sha512")).insert "row_schema" (.str "hm96-sha512/row/v1")).insert "program_sha512" (.str (progHex))).insert "partition" (.obj (((∅ : Std.TreeMap.Raw String Json compare).insert "rule" (.str "flock-circuit/unit-cover/v0")).insert "digest" (.str (progHex))))).insert "ports" (.arr #[.arr #[.str "x", .num ⟨64, 0⟩, .num ⟨1, 0⟩], .arr #[.str "out", .num ⟨64, 0⟩, .num ⟨1, 0⟩]])).insert "input_ports" (.num ⟨1, 0⟩)).insert "rows" (.arr #[.obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "prefix" (.str "7665726974792f7368613531322d726f772f7631000110000000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000")).insert "midstate" (.arr #[.str mid0, .str mid1, .str mid2, .str mid3, .str mid4, .str mid5, .str mid6, .str mid7])).insert "pad" (.str "8000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000800")), .obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "prefix" (.str "7665726974792f7368613531322d726f772f7631000110000000400000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000")).insert "midstate" (.arr #[.str mid0, .str mid1, .str mid2, .str mid3, .str mid4, .str mid5, .str mid6, .str mid7])).insert "pad" (.str "8000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000800"))])).insert "row_key_sha512" (.str (KH))).insert "k_log" (.num ⟨22, 0⟩)).insert "vus_per_block" (.num ⟨1, 0⟩)).insert "units_per_vu" (.num ⟨1, 0⟩)).insert "mask_log" (.num ⟨14, 0⟩)).insert "ranges" (.arr #[.obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "hm96")).insert "slot_log" (.num ⟨18, 0⟩)).insert "pos0" (.num ⟨0, 0⟩)).insert "count" (.num ⟨2, 0⟩)), .obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "sha512x3")).insert "slot_log" (.num ⟨18, 0⟩)).insert "pos0" (.num ⟨2, 0⟩)).insert "count" (.num ⟨1, 0⟩)), .obj ((((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "unit")).insert "net" (.str "unit")).insert "slot_log" (.num ⟨9, 0⟩)).insert "pos0" (.num ⟨1536, 0⟩)).insert "count" (.num ⟨1, 0⟩)), .obj (((((∅ : Std.TreeMap.Raw String Json compare).insert "type" (.str "mask")).insert "slot_log" (.num ⟨14, 0⟩)).insert "pos0" (.num ⟨49, 0⟩)).insert "count" (.num ⟨1, 0⟩))])).insert "leaves_in" (.arr #[.arr #[.num ⟨0, 0⟩]])).insert "leaves_out" (.arr #[.arr #[.num ⟨0, 0⟩]])).insert "dummy" (.obj (((∅ : Std.TreeMap.Raw String Json compare).insert "bc" (.arr #[.str dummyHex, .str dummyHex])).insert "outputs" (.arr #[.num ⟨0, 0⟩])))).insert "out_ports" (.arr #[.arr #[.str "out", .num ⟨1, 0⟩]])).insert "per_vu" (.obj ((((∅ : Std.TreeMap.Raw String Json compare).insert "hm96" (.num ⟨2, 0⟩)).insert "sha512x3" (.num ⟨1, 0⟩)).insert "unit" (.num ⟨1, 0⟩)))).insert "wires" (.arr #[.arr #[.str "hm96", .num ⟨0, 0⟩, .num ⟨0, 0⟩, .str "sha512x3", .num ⟨0, 0⟩, .num ⟨0, 0⟩], .arr #[.str "hm96", .num ⟨1, 0⟩, .num ⟨0, 0⟩, .str "sha512x3", .num ⟨0, 0⟩, .num ⟨1, 0⟩]])).insert "leaf_scheme" (.obj (((((((∅ : Std.TreeMap.Raw String Json compare).insert "id" (.str "hm96-sha512/v1")).insert "inner" (.str "sha512 column digest")).insert "key" (.str "default_key, a statement constant for every tree")).insert "key_sha512" (.str (KH))).insert "salt_bytes" (.num ⟨192, 0⟩)).insert "salt_source" (.str "os bytes (getrandom), 192 per leaf, each tree's read once, never reused or stored"))))

theorem metaH_parse : JsonParse.parseList metaH = .ok mjH := by kernel_rfl'

/-- The served statement's tags. -/
def tS : Tags := Tags.circuit
def coinsH : Coins := .tree (Zk.coinSpec #[tS.table])
/-- The masked session's tags: `Masked.tags` of files whose META names a mask slot of `2^14` bits. -/
def tM : Tags := Zk.tags tS 14 1

def linesH (ls lh : HmNets.Laid) : List String := fileLs "copy16" metaS unitLaid ls lh
/-- The circuit file. -/
def bytesH (ls lh : HmNets.Laid) : ByteArray := (joinNl (linesH ls lh)).toUTF8

theorem linesH0 (ls lh : HmNets.Laid) : (linesH ls lh).getD 0 "" = "flock-circuit copy16" := rfl
theorem linesH1 (ls lh : HmNets.Laid) : (linesH ls lh).getD 1 "" = "META " ++ metaS := rfl
theorem startsH : ("META " ++ metaS).startsWith "META " = true := startsWith_append _ _
theorem dropH : (("META " ++ metaS).drop 5).toString = metaS := drop_append "META " metaS
theorem metaH_last : metaH.getLast? = some '}' := by decide +kernel

theorem trimH : ("META " ++ metaS).trimAsciiEnd.toString = "META " ++ metaS := by
  apply trim_of
  simp only [String.toList_append, metaS, String.toList_ofList, List.getLast?_append, metaH_last]
  rfl

theorem trim_head : "flock-circuit copy16".trimAsciiEnd.toString = "flock-circuit copy16" :=
  trim_of _ (by decide +kernel)

theorem parseH : JsonParse.parse metaS = .ok mjH := by
  rw [JsonParse.parse_eq, metaS, String.toList_ofList]; exact metaH_parse

theorem noNl_metaS : NoNl metaS := by
  unfold NoNl metaS; rw [String.toList_ofList]; decide +kernel

abbrev PH : List String := ["flock-circuit copy16", "META " ++ metaS]

section
variable (ls lh : HmNets.Laid) (hls : VStar.netLines ls = 256002) (hlh : VStar.netLines lh = 246786)
include hls hlh

theorem linesH_eq : linesH ls lh =
    PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh) := by
  simp only [linesH, fileLs, secLs, VStar.SHA_NET, VStar.HM_NET, unit_lines, hls, hlh]
  simp

theorem size_linesH : (linesH ls lh).toArray.size = 503051 := by
  rw [linesH_eq ls lh hls hlh]
  simp only [List.size_toArray, List.length_append, List.length_cons, netLs_length, unit_lines, hls, hlh]
  rfl

theorem lineH_unit (i : Nat) (hi : i = 2) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "unit" ++ " " ++ toString 258 := by
  have e : linesH ls lh = PH ++ (cU :: netLs "copy16" unitLaid) ++
      ((cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh)) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]; exact (getD_mid _ _ _ _ _ i (by simp [hi])).trans circuit_unit

theorem lineH_sha (i : Nat) (hi : i = 261) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "sha512x3" ++ " " ++ toString 256002 := by
  rw [linesH_eq ls lh hls hlh]
  exact (getD_mid _ _ _ _ _ i (by simp [hi, netLs_length, unit_lines])).trans circuit_sha

theorem lineH_hm (i : Nat) (hi : i = 256264) :
    (linesH ls lh).getD i "" = "CIRCUIT" ++ " " ++ "hm96" ++ " " ++ toString 246786 := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls)) ++
      (cH :: netLs "hm96" lh) ++ [] := by
    rw [linesH_eq ls lh hls hlh, List.append_nil]
  rw [e]; exact (getD_mid _ _ _ _ _ i (by simp [hi, netLs_length, unit_lines, hls])).trans circuit_hm

theorem extH_unit (a b : Nat) (ha : a = 3) (hb : b = 261) :
    (linesH ls lh).toArray.extract a b = (netLs "copy16" unitLaid).toArray := by
  have e : linesH ls lh = (PH ++ [cU]) ++ netLs "copy16" unitLaid ++
      ((cS :: netLs "sha512x3" ls) ++ (cH :: netLs "hm96" lh)) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]; exact extract_mid _ _ _ a b (by simp [ha]) (by simp [hb, netLs_length, unit_lines])

theorem extH_sha (a b : Nat) (ha : a = 262) (hb : b = 256264) :
    (linesH ls lh).toArray.extract a b = (netLs "sha512x3" ls).toArray := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ [cS]) ++ netLs "sha512x3" ls ++
      (cH :: netLs "hm96" lh) := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]
  exact extract_mid _ _ _ a b (by simp [ha, netLs_length, unit_lines]) (by simp [hb, netLs_length, unit_lines, hls])

theorem extH_hm (a b : Nat) (ha : a = 256265) (hb : b = 503051) :
    (linesH ls lh).toArray.extract a b = (netLs "hm96" lh).toArray := by
  have e : linesH ls lh = (PH ++ (cU :: netLs "copy16" unitLaid) ++ (cS :: netLs "sha512x3" ls) ++ [cH]) ++
      netLs "hm96" lh ++ [] := by
    rw [linesH_eq ls lh hls hlh]; simp
  rw [e]
  exact extract_mid _ _ _ a b (by simp [ha, netLs_length, unit_lines, hls])
    (by simp [hb, netLs_length, unit_lines, hls, hlh])

end

theorem hutfH (ls lh : HmNets.Laid) : String.fromUTF8? (bytesH ls lh) = some (joinNl (linesH ls lh)) :=
  fromUTF8?_toUTF8 _
theorem hsplitH (ls lh : HmNets.Laid) : (joinNl (linesH ls lh)).splitOn "\n" = linesH ls lh ++ [""] :=
  splitOn_join _ (fileLs_noNl _ _ _ _ _ noNl_copy16 noNl_metaS)

/-- `isSha512Hex` over the string's characters, which the kernel reads. -/
theorem hex_eq (s : String) : HmRow.isSha512Hex s =
    (s.length == 128 && s.toList.all fun c => c.isDigit || ('a' ≤ c && c ≤ 'f')) := by
  simp only [HmRow.isSha512Hex, String.all_bool_eq]

def lsH : Json := match J.get mjH "leaf_scheme" "" with | .ok j => j | .error _ => .null
def pinH : Json := tM.pinnedLeafScheme.getD .null

fwd_def circ parse_circ (ls lh : HmNets.Laid) (H K : ByteArray) (A B A' B' : Sparse) (s1 : String)
    (hH : Sha512.hash (bytesH ls lh) = H)
    (hK : HmRow.classOf (bytesH ls lh) "flock-circuit copy16" mjH = .ok K)
    (hls : VStar.netLines ls = 256002) (hlh : VStar.netLines lh = 246786)
    (hps : Net.parse (netLs "sha512x3" ls).toArray = .ok (shaB A B))
    (hph : Net.parse (netLs "hm96" lh).toArray = .ok (hmB A' B'))
    (hc1 : canon lsH = .ok s1) (hc2 : canon pinH = .ok s1)
    (hck : ∀ c : Circuit, (c.nets.getD c.shaNet default).2 = shaB A B → (c.nets.getD c.hmNet default).2 = hmB A' B' →
      HmNets.check c = .ok ()) :
    HmRow.parse tM (bytesH ls lh) [] by
  [hH, hK, hex_eq, hutfH ls lh, hsplitH ls lh, lines_if _, getD_toArray, getElem!_toArray, linesH0, linesH1, trimH, trim_head,
    startsH, dropH, parseH, trim_of, size_linesH ls lh hls hlh, lineH_unit ls lh hls hlh, lineH_sha ls lh hls hlh,
    lineH_hm ls lh hls hlh, tokens3, getD3, toNat?_toString, extH_unit ls lh hls hlh, extH_sha ls lh hls hlh,
    extH_hm ls lh hls hlh, FlockDeploy.Concrete.parse_unit, hps, hph, forIn_yield, forIn_done, hc1, hc2, bne_self, hck, unit_eq, open_none,
    res_none, sparse_none, opening_none]
  block [HmNets.check, HmNets.shaLaid, HmNets.hmLaid, HmNets.sha512x3Net, HmNets.hm96Net, canon, canonUtf8, Net.parse,
    HmRow.classOf]
  shallow [metaS]

end FlockArgument.Witness.Copy16
