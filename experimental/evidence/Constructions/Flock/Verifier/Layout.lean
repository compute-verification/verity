import Flock.ZkProof
import evidence.Constructions.Flock.Verifier.Carry

/-! A file's byte layout as data: reads of a fixed width, sequences, and
    lists whose length the file states and the layout fixes. `Layout.run`
    is the deployed reader it describes. -/
set_option autoImplicit false
namespace Verity.Flock.Argument.Verifier
open _root_.Flock
open _root_.Flock.Reader (M)
open Verity.Local

/-- What a part of a proof file holds. -/
inductive Item where
  | unit | bit | word32 | word64 | number | f128 | f256 | bytes
  | option (a : Item) | list (a : Item) | both (a b : Item)
  | params | zerocheck | lincheck | level | final | ligerito | proof | level0 | inner | masked
  deriving DecidableEq, Repr

@[reducible] def Item.type : Item → Type
  | .unit => Unit
  | .bit => Bool
  | .word32 => UInt32
  | .word64 => UInt64
  | .number => Nat
  | .f128 => F128
  | .f256 => F256
  | .bytes => ByteArray
  | .option a => Option a.type
  | .list a => Array a.type
  | .both a b => a.type × b.type
  | .params => PcsParams
  | .zerocheck => ZerocheckProof
  | .lincheck => LincheckProof
  | .level => LevelProof
  | .final => FinalProof
  | .ligerito => LigeritoProof
  | .proof => Proof
  | .level0 => _root_.Flock.Zk.Level0Msgs
  | .inner => _root_.Flock.Zk.InnerProof
  | .masked => _root_.Flock.Zk.ZkProof

/-- One read of a width fixed by the layout. -/
inductive Read : Item → Type where
  | u32 : Read .word32
  | u64 : Read .word64
  | f128 : Read .f128
  | f256 : Read .f256
  | bytes (n : Nat) : Read .bytes
  /-- a u64 that must be 0 -/
  | zero (why : String) : Read .word64
  /-- the length of a list that must be empty -/
  | empty (what : String) : Read .unit
  /-- an Option's tag. `missing` refuses the tag of none. -/
  | tag (missing : Option String) (bad : String) : Read .bit

/-- The bytes a read takes. -/
def Read.width {t : Item} : Read t → Nat
  | .u32 => 4
  | .u64 | .zero _ | .empty _ => 8
  | .f128 => 16
  | .f256 => 32
  | .bytes n => n
  | .tag _ _ => 1

def Read.name {t : Item} : Read t → String
  | .u32 => "read u32"
  | .u64 => "read u64"
  | .f128 => "read F128"
  | .f256 => "read F256"
  | .bytes _ => "read bytes"
  | .zero _ => "read zero"
  | .empty _ => "read empty list"
  | .tag _ _ => "read tag"

def Read.run {t : Item} : Read t → M t.type
  | .u32 => Reader.u32
  | .u64 => Reader.u64
  | .f128 => Reader.f128
  | .f256 => Reader.f256
  | .bytes n => Reader.bytes n
  | .zero why => do
    let n ← Reader.u64
    if n != 0 then throw why
    pure n
  | .empty what => do
    let n ← Reader.u64
    if n.toNat != 0 then throw s!"{what}: length {n}, want {0}"
  | .tag missing bad => do
    match ← Reader.u8 with
    | 0 => match missing with
      | none => pure false
      | some why => throw why
    | 1 => pure true
    | _ => throw bad

/-- The layout of a file. -/
inductive Layout : Item → Type where
  | read {a : Item} (r : Read a) : Layout a
  | both {a b : Item} (x : Layout a) (y : Layout b) : Layout (.both a b)
  /-- a tag, and one read if it is set -/
  | option {a : Item} (tag : Read .bit) (r : Read a) : Layout (.option a)
  /-- a list the layout gives total - short items: its stated length n is
      refused unless n + short = total -/
  | list {a : Item} (total short : Nat) (what : String) (item : Nat → Layout a) : Layout (.list a)
  /-- a list of any length the rest of the file can hold, each item taking
      `least` bytes or more. An honest file's has `usual` items. -/
  | upTo {a : Item} (usual least : Nat) (what : String) (item : Layout a) : Layout (.list a)
  /-- a length and that many bytes -/
  | blob : Layout .bytes
  /-- a value the file does not hold -/
  | given {a : Item} (x : a.type) : Layout a
  | as {a b : Item} (name : String) (f : a.type → b.type) (x : Layout a) : Layout b

/-- `Layout.as`, whose function is read after the layout it takes. -/
abbrev Layout.into {a b : Item} (name : String) (x : Layout a) (f : a.type → b.type) : Layout b := .as name f x

infixr:35 " ⋆ " => Layout.both

/-- The stated length of a list the layout fixes. -/
def lengthIs (total short : Nat) (what : String) : M Unit := do
  let n ← Reader.u64
  if n.toNat + short != total then throw s!"{what}: length {n}, want {total - short}"

/-- The stated length of a list the rest of the file bounds. -/
def lengthUpTo (least : Nat) (what : String) : M Nat := do
  let n ← Reader.u64
  let r ← get
  if n.toNat * least > r.data.size - r.pos then throw s!"{what}: length {n} exceeds the input"
  pure n.toNat

/-- Read one more item of a list. -/
def oneMore {α : Type} (x : M α) (xs : Array α) : M (Array α) := do return xs.push (← x)

/-- The deployed reader of a layout. -/
def Layout.run {t : Item} : Layout t → M t.type
  | .read r => r.run
  | .both x y => do
    let a ← x.run
    let b ← y.run
    return (a,b)
  | .option tag r => do
    if ← tag.run then some <$> r.run else return none
  | .list total short what item => do
    lengthIs total short what
    steps (fun i => oneMore (item i).run) (total - short) #[]
  | .upTo _ least what item => do
    let n ← lengthUpTo least what
    steps (fun _ => oneMore item.run) n #[]
  | .blob => do
    let n ← Reader.u64
    Reader.bytes n.toNat
  | .given x => pure x
  | .as _ f x => do return f (← x.run)

section Deployed
variable {α β : Type}

theorem forIn_push (n : Nat) (f : Nat → M α) (xs : Array α) :
    (forIn [0:n] xs fun i out => do
      let a ← f i
      pure (ForInStep.yield (out.push a))) = steps (fun i => oneMore (f i)) n xs :=
  forIn_steps n xs _ _ fun i s => by simp [oneMore]

theorem vecExact_run (n : Nat) (x : M α) (what : String) : Reader.vecExact n x what = (do
    lengthIs n 0 what
    steps (fun _ => oneMore x) n #[]) := by
  unfold Reader.vecExact lengthIs
  simp only [bind_pure,forIn_push,Nat.add_zero,Nat.sub_zero,bind_assoc]
  refine bind_congr fun k => ?_
  split <;> simp <;> rfl

theorem vecAny_run (least : Nat) (x : M α) (what : String) : Reader.vecAny least x what = (do
    let n ← lengthUpTo least what
    steps (fun _ => oneMore x) n #[]) := by
  unfold Reader.vecAny lengthUpTo
  simp only [bind_pure,forIn_push,bind_assoc]
  refine bind_congr fun k => bind_congr fun r => ?_
  split <;> simp <;> rfl

/-- An empty list is one read. -/
theorem vecExact_empty (x : M α) (what : String) (k : Array α → M β) :
    (Reader.vecExact 0 x what >>= k) = (Read.empty what).run >>= fun _ => k #[] := by
  rw [vecExact_run]
  unfold lengthIs Read.run
  simp only [steps,List.range'_zero,List.foldlM_nil,Nat.add_zero,Nat.sub_zero,bind_assoc,pure_bind]
end Deployed

end Verity.Flock.Argument.Verifier
