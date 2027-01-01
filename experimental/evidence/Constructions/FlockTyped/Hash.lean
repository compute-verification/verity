module

public import Proofs.Constructions.FlockTyped.RowHash
public import constructions.FlockTyped.Compile
public import Proofs.Constructions.Hm96Parameters
public import constructions.Common.MerkleCorrect
public import evidence.Constructions.FlockTyped.Programs
public import verity.runtime.Circuit

/-! Exercise the same finite tree programs on Flock's actual codewords
and its public address bits. The deployed functions supply test vectors. -/
@[expose] public section
set_option autoImplicit false
namespace FlockTest.Hash
open Verity Verity.Circuit Constructions.Common Constructions.FlockTyped
open Constructions.FlockTyped.Deployed Word64
open Shape (axis)

open Hm96 (big parameters)

def node := Sha512.node parameters.k parameters.iv

local instance : BooleanValue UInt64 where
  flag b := if b then 1 else 0
  read? x := if x = 0 then some false else if x = 1 then some true else none
  read_iff v b := by cases b <;> split <;> simp_all <;> split <;> simp_all

/-- Execute once with a trace and unroll with the observed address bits. -/
def traced {I O : Shape} (p : Code I O) (x : I.Pos → UInt64) : IO (O.Pos → UInt64) := do
  return (← traceProgram eval p x).2.2

def bytes (r : IOP.Row) : ByteArray := Flock.MerkleScheme.rowBytes (r.map packing.pack).toArray

def same {I : Shape} (x y : I.Pos → UInt64) : Bool :=
  (List.ofFn I.order.name).all fun i => x i == y i

def vectors : IO Unit := do
  for n in [0,1,13,14,15,16,17,32,128] do
    let msg := ByteArray.mk (Array.ofFn (n := n*8) fun i => (i.val+7).toUInt8)
    let some p := reload (Sha512.hash parameters.k parameters.iv n) | throw (.userError "invalid hash program")
    let y ← traced p (big msg)
    unless same (I := Sha512.Digest) y (big (Flock.Sha512.hash msg)) do
      throw (.userError s!"SHA-512 mismatch at {n} words")
  IO.println "SHA-512 matched on nine input lengths, including both sides of the padding boundary."

abbrev Record (n : Nat) := (axis n).sum Hm96.Salt

/-- Convert a sequence of SHA-512 words back to bytes in wire order. -/
def unpack {n : Nat} (x : Fin n → UInt64) : ByteArray :=
  ⟨Array.ofFn (n := 8*n) fun i =>
    let j : Fin n := ⟨i.val / 8,by omega⟩
    (x j >>> (8*(7-i.val%8)).toUInt64).toUInt8⟩

def bit (x : ByteArray) (i : Nat) : Bool :=
  (x.get! (i/8)).toNat.testBit (i%8)

/-- Check the received bytes before converting them to SHA-512 words.
The circuit is loaded once per tree, independent of the answers. -/
def verifyPath {c k n : Nat}
    (check : Code ((Merkle.Cap Sha512.Digest c).sum
      ((axis (c+k)).sum (Merkle.Proof (Record n) Sha512.Digest k))) (axis 1))
    (i : Nat) (cap : List ByteArray) (row salt : ByteArray) (path : List ByteArray) : Bool :=
  row.size == 8*n && salt.size == 192 && cap.all (·.size == 64) && path.all (·.size == 64) &&
    Merkle.checkListWith eval (· != 0) (fun b => if b then 1 else 0) (big (n := 8))
      check i cap (Sum.elim (big row) (big salt)) path

/-- Load one program per public shape. Each closure keeps its decoded
program for all queries in both repetitions. No dimensions come from
the untrusted reply. -/
def loadPaths (shapes : List (Nat × Nat × Nat)) : Option (CheckPath ByteArray) := do
  let programs ← shapes.eraseDups.mapM fun (c,d,w) => do
    let some check := reload (Merkle.checkProgram (Hm96.leaf parameters (2*w)) node (Word64.equal 8) c (d-c)) | none
    let verify := fun (i : Nat) (cap : List ByteArray) (row : List Word) (salt : List Bool) (path : List ByteArray) =>
      row.length == w && salt.length == 1536 && verifyPath check i cap (bytes row) (saltOf salt) path
    return ((c,d,w),verify)
  return fun cap c d w i row salt path =>
    match programs.lookup (c,d,w) with
    | some verify => verify i cap row salt path
    | none => false

/-- Only the prover keeps the rows and tree. The verifier gets the cap
before it supplies any addresses to the second program. -/
def commit (lv : Level) (table : IOP.Codeword) (salts : List (List Bool)) :
    IO (List ByteArray × (List Nat → IO (Queried ByteArray))) := do
  let c := lv.cap
  let k := lv.d - c
  let n := 2 * 2^lv.lanes
  let height := Merkle.count (Merkle.count 1 c) k
  unless c ≤ lv.d && table.length == height && salts.length == height &&
      table.all (·.length == 2^lv.lanes) && salts.all (·.length == 1536) do
    throw (.userError "incorrect row, salt or table size")
  let leaf := Hm96.leaf parameters n
  let some build := reload (Merkle.prepare leaf node c k) | throw (.userError "invalid tree program")
  let some send := reload (Merkle.answerProgram (Record n) Sha512.Digest c k) | throw (.userError "invalid query program")
  let some check := reload (Merkle.checkProgram leaf node (equal 8) c k) | throw (.userError "invalid path program")
  let rows := ((table.zip salts).map fun (r,s) =>
    let data := bytes r
    let salt := saltOf s
    Sum.elim (big (n := n) data) (big (n := 24) salt)).toArray
  let source : (Merkle.Rows (Record n) c k).Pos → UInt64 := fun (i,j) => rows[i.val]! j
  let state ← Program.runGates eval (· != 0) build source
  let cap := Array.ofFn (n := Merkle.count 1 c) fun i => unpack (n := 8) fun j => state (.inr (i,j))
  let actual : (Merkle.Cap Sha512.Digest c).Pos → UInt64 := fun (i,j) => big cap[i.val]! j
  return (cap.toList, fun is => do
    let mut out : Queried ByteArray := ⟨[],[],[]⟩
    for (p,j) in is.zipIdx do
      unless p < height do throw (.userError "invalid address")
      let addr := fun i : Fin (c+k) => if p.testBit i.val then (1 : UInt64) else 0
      let proof ← traced send (Sum.elim source (Sum.elim (fun i => state (.inl i)) addr))
      if j = 0 then
        let verdict ← traced check (Sum.elim actual (Sum.elim addr proof))
        unless verdict 0 == 1 do throw (.userError "traced opening rejected")
      let data := unpack (n := n) fun i => proof (.inl (.inl i))
      let salt := unpack (n := 24) fun i => proof (.inl (.inr i))
      let row : IOP.Row := (List.range (2^lv.lanes)).map fun i j => bit data (128*i+j.val)
      let path := List.ofFn (n := k) fun i => unpack (n := 8) fun t => proof (.inr (i,t))
      let verify := verifyPath check p
      unless verify cap.toList data salt path do throw (.userError "received opening rejected")
      if verify (cap.toList.map fun d => d.set! 0 (d.get! 0 ^^^ 1)) data salt path then
        throw (.userError "altered cap accepted")
      if j = 0 then
        let extra := ByteArray.empty.push 0
        if verify cap.toList (data ++ extra) salt path ||
            verify cap.toList data (salt ++ extra) path ||
            verify (cap.toList.map (· ++ extra)) data salt path ||
            verify (cap.toList.drop 1) data salt path ||
            verify cap.toList data salt (extra :: path) ||
            (k > 0 && verify cap.toList data salt (path.drop 1)) ||
            verifyPath check height cap.toList data salt path then
          throw (.userError "malformed opening accepted")
      out := ⟨row :: out.rows, (List.range 1536).map (bit salt) :: out.salts, path :: out.paths⟩
    IO.println s!"{height} leaves, {cap.size} cap digests, {is.length} openings checked."
    return ⟨out.rows.reverse,out.salts.reverse,out.paths.reverse⟩)

def sameAnswers (a b : Openings ByteArray) : Bool :=
  a.length == b.length && (a.zip b).all fun (x,y) =>
    x.rows.map bytes == y.rows.map bytes && x.salts == y.salts && x.paths == y.paths

/-- Use the same compiler as the pure proof with serialized Merkle
programs in place of the reference tree operations. -/
def session {E : Type} {S : Constraints} (low : E → Nat) (saltBits : Nat) (sch : List Level)
    (tape : List Bool) (c : SessionCoins E S) (t : IOP.Transcript E S) :
    IO (SessionResponse ByteArray E E S) := do
  if sch.isEmpty then throw (.userError "empty schedule")
  for (ch,r) in [(c.first,t.first),(c.second,t.second)] do
    unless (IOP.rounds sch ch.opening).length == r.opening.folds.length do
      throw (.userError "wrong number of levels")
  IOP.compileM saltBits low commit Prod.fst (fun tree _ => tree.2) tape c t sch

end FlockTest.Hash
