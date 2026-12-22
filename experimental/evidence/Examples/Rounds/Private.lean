import evidence.Examples.Rounds.Declaration

/-! The ideal checker stores each private message before it acknowledges
    receipt. The verifier gets two receipts and one bit. This models the
    information flow a replacement proof would have to implement. -/
set_option autoImplicit false
namespace Rounds.Examples.Private
open Verity Declaration

-- The first bit chooses single or adjacent children. The next twelve
-- give the chain lengths and outputs from the public example.
def sampler (x : Message) := design (x.headD false) x.tail

def eligible (x : Message) :=
  x.length == 13 && Compute.sufficient (sampler x) target

def check (x a t r : Message) :=
  eligible x && t.length == 7 && checkChildren (sampler x) x.tail t (number a,number r)

inductive Input : Inputs where
  | declaration : Input "P" Message
  | reply : Input "P" (Message → Option Message)
  | first : Input "V" Message
  | second : Input "V" Message

private def receipt (i : Nat) : Round Input :=
  ⟨"ideal", [i], .none, fun _ _ => some [], false⟩

def protocol : Protocol Input :=
  [⟨"P", [], .ask .declaration, fun x _ => some x, false⟩,
   receipt 0,
   challenge "V" [1] .first,
   ⟨"P", [2], .ask .reply, fun reply xs => xs.head?.bind reply, false⟩,
   receipt 3,
   challenge "V" [4] .second,
   ⟨"ideal", [0,2,3,5], .none, fun _ xs => match xs with
     | [x,a,t,r] => some [check x a t r]
     | _ => none, false⟩,
   verdict "V" [6] (fun xs => match xs with | [[b]] => b | _ => false)]

def supply (x : Message) (reply : Message → Option Message) (w : Nat × Nat) :
    Provider Input (Except String) :=
  fun {_ _} req => match req with
  | .declaration => pure (some x)
  | .reply => pure (some reply)
  | .first => pure (some (bits 2 w.1))
  | .second => pure (some (bits 3 w.2))

def pairs := (List.range 4).flatMap fun i => (List.range 8).map (Prod.mk i)

def run (x : Message) (reply : Message → Option Message) (w : Nat × Nat) :=
  (protocol.run (supply x reply w)).toOption

def view (h : History) := (protocol.known "V" protocol.length).map fun i => h[i]?.join

def honest (_ : Message) : Option Message := some (List.replicate 7 false)

#guard protocol.valid && protocol.outputs == [7] &&
  protocol.known "V" protocol.length == [1,2,4,5,6,7]

private def chains (mask : Nat) := true :: (bits 8 255 ++ bits 4 mask)

private def verdictAt (x : Message) (w : Nat × Nat) :=
  ((run x honest w).bind fun h => h[7]?.join) == some [true]

def exercise : IO Unit := do
  let mut supported := 0
  for mode in [false,true] do
    for layout in List.range 256 do
      let x := mode :: bits 12 layout
      let b := eligible x
      supported := supported + b.toNat
      for w in pairs do
        let expected := [some [],some (bits 2 w.1),some [],some (bits 3 w.2),some [b],some [b]]
        unless (run x honest w).map view == some expected do
          throw (IO.userError "private verifier view")
  unless supported == 369 && !verdictAt [] (0,0) &&
      ((run (chains 0) (fun _ => none) (0,0)).map view ==
        some [some [],some (bits 2 0),none,none,none,none]) do
    throw (IO.userError "private declaration or abort")

  -- Both declarations lose two chains. A late choice can always
  -- put them outside the first sample.
  let late := pairs.countP fun w => verdictAt (chains (if w.1 < 2 then 12 else 3)) w
  unless [3,12].all (fun m => pairs.countP (verdictAt (chains m)) == 28) && late == 32 do
    throw (IO.userError "private declaration order")

  -- Each rotation is a permutation of the eight raw second
  -- challenges. Keep the declaration and intermediate bits fixed.
  let test := fun (offset : Nat) (w : Nat × Nat) =>
    verdictAt (chains 3) (w.1,(w.2+offset)%8)
  let fixed := [0,2].map fun j => pairs.countP (test j)
  let before := (List.range 16).map fun mask =>
    pairs.countP fun w => test (if mask.testBit w.1 then 2 else 0) w
  let after := pairs.countP fun w => test 0 w || test 2 w
  unless fixed == [28,28] && before.all (· == 28) && after == 32 do
    throw (IO.userError "private sampling order")

  -- Two requests with one incorrect output. The verifier can test
  -- the joint event that the first challenge is zero and the verdict is zero.
  let counts := fun mask => (pairs.countP (verdictAt (chains mask)),
    pairs.countP fun w => w.1 == 0 && !verdictAt (chains mask) w)
  unless counts 1 == (30,2) && counts 2 == (30,0) do
    throw (IO.userError "challenge and verdict correlation")
  IO.println s!"Private SPOT: {supported}/512 supported, 28/32 on time, {late}/32 late declaration, {after}/32 late rotation"
  IO.println "Equal verdict counts, distinct views for incorrect outputs: 2/32 vs 0/32"

end Rounds.Examples.Private
