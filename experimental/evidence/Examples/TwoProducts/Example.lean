import evidence.Examples.TwoProducts.Security
import evidence.Examples.TwoProducts.Opening
import evidence.Examples.Rounds.Disclosure

/-! Run this file. A deliberately transparent one-bit checksum makes every
    message easy to inspect. The outer test proof publishes all openings. -/
set_option autoImplicit false
namespace Demo.Example
open Rounds
open Verity.Example.TinyMul.Shared (eight)

def checksum (c : Triple) (z : Row) : Digest 1 :=
  if c.1 ^^ z false ^^ z true then 1 else 0

def x : Triple := (true, true, false)
def c : Triple := (false, true, true)
def bits (z : Row) := [z false, z true]

#eval bits (challenged x c).1
#eval bits (challenged x c).2
#eval encode (hashed checksum x c).2
#eval play (protocol checksum) x c (honest (hashed checksum))

-- Test setup only. Both the commitment and the outer proof disclose the reply.
def transparent : Recursion.Commit := fun _ reply blind => reply ++ blind

def runGraph (build : Except String (Graph Input 1))
    (x c : Triple) (send : Reply) : Except String (Option Message) :=
  match build with
  | .error e => .error e
  | .ok graph =>
    let supply : Provider Input Id := provider (pack c) send (fun _ => [true])
    .ok ((runFlow (m := Id) (I := Input) graph (fun a => a) supply (fun _ _ => ()) (fun _ => some (pack x))) ())

def fixed := (normalize (protocol checksum)).graph
def wrapped := recursive (protocol checksum) transparent (Examples.discloseGraph "P" "V")

#eval runGraph fixed x c (honest (hashed checksum))
#eval runGraph wrapped x c (honest (hashed checksum))

def agrees (x c : Triple) (send : Reply) (expected : Option Message) : Bool :=
  let verdict := play (protocol checksum) x c send
  let matchesVerdict := fun graph => match runGraph graph x c send with
    | .ok result => result == expected
    | .error _ => false
  verdict == expected && matchesVerdict fixed && matchesVerdict wrapped

def test (x c : Triple) : Bool :=
  let good := honest (hashed checksum)
  let bad := fun x c => (good x c).map (List.map (!·))
  agrees x c good (some [true]) &&
  agrees x c bad (some [false]) &&
  agrees x c (fun _ _ => none) none &&
  agrees x c (fun _ _ => some []) none &&
  agrees x c (fun _ _ => some [false,true]) none

#guard eight.all fun x => eight.all (test x)

/-- Enumerate all 16 maps from two bits to one. This test uses complete
    tables, independently of the two-entry count in the general proof. -/
def table (h : Fin 16) (_ : Triple) (z : Row) : Digest 1 :=
  let i := (z false).toNat + 2 * (z true).toNat
  if h.val.testBit i then 1 else 0

def successes (x : Triple) (query : Row → Row) : Nat :=
  (eight.map fun c => (List.finRange 16).countP fun h =>
    let H := table h
    let r := H c (query (challenged x c).2)
    play (protocol H) x c (fun _ _ => some (encode r)) == some [true]).sum

def repeatFirst (z : Row) : Row := fun _ => z false

-- 8 challenges × 16 functions. The repeated answer hits exactly 7/8.
#eval (successes x id, successes x repeatFirst)
#guard eight.all fun x => successes x id == 128 && successes x repeatFirst == 112

end Demo.Example
