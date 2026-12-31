module

public import evidence.Examples.Rounds.Declaration
meta import evidence.Examples.Rounds.Declaration

/-! The ideal checker stores each private message before it acknowledges
    receipt. The verifier gets two receipts and one bit. This models the
    information flow a replacement proof would have to implement. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Examples.Private
open Verity Declaration

-- The first bit puts consecutive children together or four apart.
-- Each of the four positions needs its own chain. Every child is
-- assigned once and each group has room for at most two children.
def batch : Compute.Batch Nat Nat := ⟨List.range 4,fun i => [i]⟩

def sampler (x : Message) :=
  batch.grouped 4 (fun i => 2^(power x.tail i).val) fun _ k =>
    ⟨(if x.headD false then k.val / 2 else k.val) % 4, Nat.mod_lt _ (by decide)⟩

-- The threshold is fixed before the prover supplies any private input.
#guard Compute.checkGroupedCoverage 4 4 threshold && !Compute.checkGroupedCoverage 4 8 threshold

def eligible (x : Message) := x.length == 13

def check (x a t r : Message) :=
  let s := sampler x
  eligible x && t.length == 7 && (s.decode a r).any (checkChildren s x.tail t)

inductive Input : Inputs where
  | declaration : Input "P" Message
  | reply : Input "P" (Message → Option Message)
  | first : Input "V" Message
  | second : Input "V" Message

private def receipt (i : Nat) : Round Input :=
  ⟨"ideal", [i], .none, fun _ _ => some [], false⟩

def protocol : RoundList Input :=
  [⟨"P", [], .ask .declaration, fun x _ => some x, false⟩,
   receipt 0,
   challenge "V" [1] (.first,2),
   ⟨"P", [2], .ask .reply, fun reply xs => xs.head?.bind reply, false⟩,
   receipt 3,
   challenge "V" [4] (.second,2),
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
  | .second => pure (some (bits 2 w.2))

def pairs := (List.range 4).flatMap fun i => (List.range 4).map (Prod.mk i)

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
        let expected := [some [],some (bits 2 w.1),some [],some (bits 2 w.2),some [b],some [b]]
        unless (run x honest w).map view == some expected do
          throw (IO.userError "private verifier view")
  unless supported == 512 && !verdictAt [] (0,0) &&
      ((run (chains 0) (fun _ => none) (0,0)).map view ==
        some [some [],some (bits 2 0),none,none,none,none]) do
    throw (IO.userError "private declaration or abort")

  -- Both declarations lose two chains. A late choice can always
  -- put them outside the first sample.
  let late := pairs.countP fun w => verdictAt (chains (if w.1 < 2 then 12 else 3)) w
  unless [3,12].all (fun m => pairs.countP (verdictAt (chains m)) == 14) && late == 16 do
    throw (IO.userError "private declaration order")

  -- The last copy in each incorrect chain disagrees with its input.
  -- Checking only the first member of each group skips both errors.
  let x := chains 3
  let s := sampler x
  let firstOnly := {s with perParent := fun a r j => (s.perParent a r j).take 1}
  unless pairs.countP (checkChildren firstOnly x.tail (List.replicate 7 false)) == 16 do
    throw (IO.userError "partial group control")

  -- Each rotation is a permutation of the four raw second
  -- challenges. Keep the declaration and intermediate bits fixed.
  let test := fun (offset : Nat) (w : Nat × Nat) =>
    verdictAt (chains 3) (w.1,(w.2+offset)%4)
  let fixed := [0,2].map fun j => pairs.countP (test j)
  let before := (List.range 16).map fun mask =>
    pairs.countP fun w => test (if mask.testBit w.1 then 2 else 0) w
  let after := pairs.countP fun w => test 0 w || test 2 w
  unless fixed == [14,14] && before.all (· == 14) && after == 16 do
    throw (IO.userError "private sampling order")

  -- Two requests with one incorrect output. The verifier can test
  -- the joint event that the first challenge is zero and the verdict is zero.
  let counts := fun mask => (pairs.countP (verdictAt (chains mask)),
    pairs.countP fun w => w.1 == 0 && !verdictAt (chains mask) w)
  unless counts 1 == (15,1) && counts 2 == (15,0) do
    throw (IO.userError "challenge and verdict correlation")
  IO.println s!"Private SPOT: {supported}/512 supported, 14/16 on time, {late}/16 late declaration, {after}/16 late rotation"
  IO.println "Equal verdict counts, distinct views for incorrect outputs: 1/16 vs 0/16"

end Rounds.Examples.Private
