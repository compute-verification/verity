import evidence.Examples.TwoProducts.Example
set_option autoImplicit false
namespace Demo.Example
open Rounds
open Verity.Example.TinyMul.Shared (eight)

/-- Each request consumes the next item on that party's tape. -/
abbrev Tapes := List Message × List Reply

def supply : Provider Input (StateM Tapes) := fun {_ _} req => match req with
  | .challenge => fun (cs,rs) => (cs.head?, cs.drop 1, rs)
  | .reply => fun (cs,rs) => (rs.head?, cs, rs.drop 1)
  | .blind _ => pure (some [true])

def run (g : Graph Input 1) (x : Triple) (cs : List Message) (rs : List Reply) :=
  let (out, remaining) := (runFlow g (fun a => a) supply (fun _ _ => pure ())
    (fun _ => some (pack x))).run (cs, rs)
  (out (), remaining.1.length, remaining.2.length)

def check (p : Inner) (x : Triple) (cs : List Message) (rs : List Reply)
    (expected : Option Message) : Bool :=
  let test := fun g => run g x cs rs == (expected, 0, 0)
  let built := fun g => match g with
    | Except.ok g => test g
    | Except.error (_ : String) => false
  test (p.mapOps Move.action) && built (normalize p).graph &&
    built (recursive p transparent (Examples.discloseGraph "P" "V"))

def good := honest (hashed checksum)
def bad : Reply := fun x c => (good x c).map (List.map (!·))
def refuse : Reply := fun _ _ => none

#guard (normalize (protocol checksum)).challenges.length == 1
#guard (normalize (twice checksum)).challenges.length == 2

def atChallenge (c : Triple) : Reply :=
  fun x seen => if seen == pack c then good x seen else none

def testPair (c d : Triple) : Bool :=
  let ok := check (twice checksum) x [pack c, pack d]
  ok [atChallenge c, atChallenge d] (some [true]) && ok [bad, good] (some [false]) &&
    ok [good, bad] (some [false]) && ok [good, refuse] none

#guard eight.all fun c => eight.all (testPair c)

/-- A full digest check followed by a one-bit echo. -/
def echo : Reply := fun _ challenge => some challenge
def mixed := finish ((audit checksum).pipe (round 1 1 echo))
#guard check mixed x [pack c, [true]] [good, echo] (some [true])
#guard check mixed x [pack c, [true]] [good, fun _ _ => some [false]] (some [false])

end Demo.Example
