import evidence.legacy.Constructions.Recursion
import verity.circuits.Composition
import verity.circuits.Repeat
import evidence.legacy.Verity
import evidence.legacy.SPOT
import evidence.legacy.Runtime

/- Two stage-one blocks each compute x ↦ ¬x ↦ x. Each stage-two
   block is one negation. Transparent commitments and proof for testing. -/
namespace Exchange.Examples.SPOT
open Verity

inductive Op : Nat → Type where
  | neg : Op 1
  | xor : Op 2

def eval : ∀ {n}, Op n → Bits n → Bool
  | _, .neg, x => !(x 0)
  | _, .xor, x => x 0 ^^ x 1

def block := Repeat.map (count := 1) (u := 1) (fun _ => Op.neg) (fun _ _ => 0)

-- The same circuit makes the commitments during the protocol and
-- checks them in the proof. Each value has its own randomness input.
def commitments (n : Nat) : CircuitDescription Op :=
  let c := Repeat.map (count := n) (u := 2*n) (fun _ => Op.xor)
    (fun i j => ⟨i.val + (if j.val == 0 then 0 else n), by split <;> omega⟩)
  { c with outputCount := 2*n, output := fun i =>
      ⟨(if i.val % 2 == 0 then 2*n else n) + i.val / 2, by
        change _ < 2*n + n
        split <;> omega⟩ }

private def commit (v r : Bool) : Bits 2 :=
  let c := commitments 1
  c.evaluate eval (fun i => if i.val == 0 then v else r) ∘ c.output

def statement := block.compose (commitments 2) (m := 2) id (by decide) (by
  intro i
  simp [commitments, Repeat.map, Repeat.scan, Repeat.ofOperations, Fin.castLE, show i.val < 4 by omega])

-- The proof system sees a circuit and public outputs. Disclose the
-- witness for testing. No knowledge of sampling, salts or commitments.
def transparent {I : Inputs} (c : CircuitDescription Op) (expected : Expr (Option (Bits c.outputCount)))
    (witness : Expr (I prover → Packed c.size)) : Script I Unit := do
  let x ← publish witness
  check ((fun y w _ => y.any fun out =>
    List.ofFn (c.evaluate eval w ∘ c.output) == List.ofFn out) <$> expected <*> x)

private def pair (x y : Bits 2) : Bits 4 := Fin.addCases (m := 2) (n := 2) x y

-- The first challenge chooses one of two parents, the second one of its
-- two children. The same intermediate commitment is used on either side.
private def audit (change : Bool) : Script (fun _ => Bool) Unit :=
  period (n := 8) prover (fun r => .pure fun i =>
    let x := decide (4 ≤ i.val)
    pair (commit x r) (commit x r) ⟨i.val % 4,by omega⟩)
    (fun _ _ => true)
    (fun initial => do
      let select := fun (d : Bits 8) (a : Bits 1) (mid : Bits 2) (b : Bits 1) =>
        let endAt := fun (k : Nat) (hk : k ≤ 2) (i : Fin 2) =>
          d ⟨(if a 0 then 4 else 0) + k + i.val, by split <;> omega⟩
        some (if b 0 then pair mid (endAt 2 (by decide)) else pair (endAt 0 (by decide)) mid)
      let request ← spot prover 1 1 (pure fun a r => .pure (commit (!(a 0) ^^ change) r))
        (select <$> initial)
      transparent statement request ((fun q r => Thunk.pure fun i =>
        if i.val == 0 then q.any (fun y => y 0 ^^ r) else r) <$> request))
    []

private def run (p : Protocol (fun _ => Bool) verifier) (a b r : Bool) : Option Bool := do
  let coins ← (p.tape [⟨1,fun _ => a⟩,⟨1,fun _ => b⟩]).toOption
  let result ← (p.simulate [prover,verifier] (fun _ _ => r) (fun _ => coins)).toOption
  result.verdict

-- Alter only the openings in the outer proof, after the commitments.
private def recursive (inner : Protocol (fun _ => Bool) verifier) (alter : Bool) :=
  Recursion.hide (J := fun _ => Bool) prover inner
    (width := 8) (B := Unit) (fun _ {n} v _ j =>
      if h : j.val < n then v ⟨_,h⟩ else false) |>.map fun hide =>
    build (hide (outerVerifier := verifier) prover (pure fun x _ => x) (fun _ _ => ()) fun verify answers =>
      let change := fun (f : Bool → Recursion.Replies) x k =>
        (f x k).map fun v i => v i ^^ alter
      Recursion.disclose prover inner (pure id) verify (change <$> answers))

#guard [false,true].all fun a => [false,true].all fun b => [false,true].all fun r =>
  [false,true].all fun change =>
    let p := build (audit change)
    let checkOuter := fun alter => (recursive p alter).toOption.bind fun q => run q a b r
    run p a b r == some (!change) && checkOuter false == some (!change) &&
      checkOuter true == some false

end Exchange.Examples.SPOT
