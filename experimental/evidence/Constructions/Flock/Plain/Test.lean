module

public import evidence.Constructions.Flock.Plain.SessionTest
public import evidence.Constructions.Flock.Plain.Full
public import evidence.Proofs.Flock.Plain.Delivery
public import constructions.Flock.Plain.Session
public import constructions.Flock.Plain.Endpoints
public import constructions.Flock.Plain.Projection
public import constructions.Flock.Field
public import security.Proofs.Rendezvous

@[expose] public section

/- Compare the graph to the actual FlockTyped table prover and independent
   verifier. The two nonzero weights are a small test fixture. -/
set_option autoImplicit false
namespace FlockTest
open Verity Verity.Dataflow Layout Constructions.Flock.Plain Party Linear
open Constructions.FlockTyped
open Flock (F128)
local instance : Zero F128 := ⟨F128.zero⟩

def weights (x : F128) (i : Fin 64) : F128 :=
  if i.val == 0 then 1 + x else if i.val == 1 then x else 0

def shape (n : Nat) : Constraints :=
  ⟨6+n, 0, by omega, fun i => [i], fun _ => [], ⟨0, Nat.two_pow_pos _⟩, []⟩

def word (sender : Party) (v : F128) : List (Party × Bool) :=
  (List.ofFn fun i => (sender, v.lo.toBitVec.getLsbD (i : Fin 64).val)) ++
  (List.ofFn fun i => (sender, v.hi.toBitVec.getLsbD (i : Fin 64).val))

def expected {S : Constraints} (d : LincheckCoins F128 S) (m : LincheckResponse F128 S) :=
  word verifier d.α ++ word verifier d.β ++
  ((List.finRange (S.kLog-6)).flatMap fun i =>
    word prover (m.rounds i).1 ++ word prover (m.rounds i).2 ++ word verifier (d.rounds i)) ++
  ((List.finRange 64).flatMap fun i => word prover (m.row i)) ++ word verifier d.last


def check (n : Nat) (bad : Bool) : IO Unit := do
  let S := shape n
  let d : LincheckCoins F128 S :=
    ⟨⟨445, 3⟩, ⟨119, 53⟩, ⟨15, 147⟩, fun i => ⟨i.val.toUInt64+7, 123⟩⟩
  let z : Table S := fun _ j => j.val % 64 < 2 || j.val % 7 == 0
  let pe : Values F128 S := ⟨⟨13, 7⟩, fun _ => ⟨4, 83⟩, fun _ => 0, 1, 0, 0⟩
  let ve := if bad then {pe with a := 0} else pe
  let (pc,m) := Constructions.FlockTyped.lincheck weights S z pe d
  let (vc,eqs) := checkLincheck weights S ve m d
  let ok := eqs.all fun e => decide (e.1 = e.2)
  unless ok == !bad do throw (.userError "reference test failed")
  let x := encode (z,pe,ve,d.α,d.β,d.rounds,d.last)
  let g := Constructions.Flock.Plain.lincheck weights S
  let f := foldedRow weights S
  let some _ := endpoints weights S f | throw (.userError "projection failed")
  let out := (cached (placed g) x).get
  let want := encode (pc,vc,ok)
  let order := Layout.order (A := Output F128 S)
  unless (List.finRange order.size).all (fun i => out (order.name i) == want (order.name i)) do
    throw (.userError "claim or verdict mismatch")
  let t := traffic (placed g) (source F128 S) x (target F128 S) (ports weights S f)
  let trace := t.map fun e => (e.src, e.value)
  unless trace == expected d m && (t.all fun e => decide (e.src ≠ e.dst)) &&
      t.length == 128 * (67 + 3*n) do throw (.userError "delivery mismatch")
  unless (calls g).count "message" == n do throw (.userError "wrong number of rounds")
  IO.println s!"n={n}, {t.length} bits, both claims match, check={ok}"
  (← IO.getStdout).flush
end FlockTest

def main (args : List String) : IO Unit := do
  FlockTest.Session.check false
  FlockTest.Session.check true
  for n in [0,1,2] do
    FlockTest.check n false
    FlockTest.check n true
  for m in [22:36] do
    let some _ := Constructions.Flock.Plain.peers (FlockTest.Full.shape (m-10))
      | throw (.userError s!"plain Flock projection failed at m={m}")
  IO.println "Projected both parties for m=22 through 35."
  if args.contains "--full" then FlockTest.Full.check
