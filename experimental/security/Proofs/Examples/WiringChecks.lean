import security.Proofs.Examples.Wiring
import security.Proofs.Examples.Interactive

namespace Verity.Wiring
open Party

private def plain : Commit 1 2 := Opening.encode
private def frame (w : Witness 1) := (declare plain none w).get
private def run (w : Witness 1) (c : Bits 2) (limit := 2) (paths := [[3]])
    (observed := frame w) (reg := some (plain (w.2 0)).get) (extra : Option Bool := none) : Bool :=
  let inputs := fun i => (Parties.inputs reg w i,Memory.inputs i)
  let test (p : Protocol (Obs 2) (Both (Parties (Option (Bits 2)) (Witness 1)) Memory.Dev)
      (Parties (Option (Declaration 2)) Unit)) (bits : Bits (Schedule.challengeBits p.order)) :=
    p.run inputs (Memory.tape observed (Memory.clocks true) p.order bits)
  match extra with
  | none => test (system plain (Opening.disclose (relation plain)) limit paths) c
  | some b => test (system plain (Example.interactive (relation plain)) limit paths)
      (Example.withChallenge c b)

-- Expected results use the ordinary running product, independently of queries.
private def witness (chain : Bool) (x : Bits 5) : Witness 1 :=
  (chain,fun g => ⟨(if h : g.val < 5 then x ⟨g.val,h⟩ else
    if chain then (List.finRange 5).all fun i => i.val > g.val-4 || x i
    else x 0 && x ⟨g.val-4,by omega⟩),fun _ => g.val % 2 == 1⟩)

private def coins (j : Fin 4) : Bits 2 := fun i => if i == 0 then j.val ≥ 2 else j.val % 2 == 1
private def passes (w : Witness 1) (expected : List Bool) :=
  [none,some false,some true].all fun e =>
    (List.finRange 4).map (fun j => run w (coins j) (extra := e)) == expected

-- The prover nominates just product 3. Sampling still ranges over all four.
#guard [false,true].all fun chain => (List.range 32).all fun n =>
  passes (witness chain (fun i => n.testBit i.val)) [true,true,true,true]

-- The carry after the first step is zero. Reinterpreting the same opening
-- table changes precisely the equation at the second multiplication.
private def shared := witness false (fun i => i != 1)
private def carried := witness true (fun i => i != 1)
#guard passes (true,shared.2) [true,false,true,true]
#guard passes (false,carried.2) [true,false,false,false]
#guard run shared (coins 0) 1 && !run carried (coins 0) 1 &&
  !run shared (coins 0) (paths := [[1],[1]]) &&
  !run shared (coins 0) (paths := [[4]]) &&
  !run shared (coins 0) (reg := none) &&
  !run shared (coins 0) (observed := frame (true,shared.2))

/-- Every real opening here ends with a zero. The initial string has no
    opening. Merely requiring all its openings to agree with a bit permits
    both choices. A later step of the scan verifies without touching it. -/
private def tagged : Commit 0 2 := fun u => Vector.ofFn fun i => i == 0 && u.value
private def unused : Declaration 2 := ⟨fun _ => true, fun i => i.val == 0⟩

theorem unopened (b : Bool) :
    fixed tagged unused (Fin.cases b (fun _ => false)) ∧
    (audit (O := Done) (Opening.disclose (relation tagged))).verify unused (coins 3,(fun _ => false)) = true ∧
    (audit (O := Done) (Opening.disclose (relation tagged))).verify unused (coins 0,(fun _ => false)) = false := by
  refine ⟨?_,rfl,rfl⟩
  intro g u eq
  induction g using Fin.cases with
  | zero =>
    have bad : false = true := congrFun eq 1
    contradiction
  | succ i =>
    have same := congrFun eq 0
    change u.value = false
    change u.value = (1 + (i.val*2 + 0) == 0) at same
    simpa [Nat.add_comm 1] using same

/-- The same left operand times one cannot yield two different results.
    Each block alone has a witness if that operand is left free. -/
theorem separate :
    let ids := fun b : Bool => if b then (1 : Fin 4) else 0
    let opens := fun (_ : Fin 4) (τ : Bits 9) => τ 1 = true ∧ τ 2 = true ∧ τ 5 = false ∧ τ 6 = true
    let correct := fun j τ => (diagram false).correctAt Binary.eval τ (Repeat.result 5 j)
    (∀ b, ∃ τ, opens (ids b) τ ∧ correct (ids b) τ) ∧
    ¬ SPOT.sampled ids opens correct := by
  intro ids opens correct
  constructor
  · intro b
    refine ⟨fun g => if g == 0 then b else g != 5,⟨rfl,rfl,rfl,rfl⟩,?_⟩
    cases b <;> rfl
  · rintro ⟨τ,ok⟩
    obtain ⟨⟨a,b,c,d⟩,x⟩ := ok false
    have y := (ok true).2
    change τ 5 = (τ 0 && τ 1) at x
    change τ 6 = (τ 0 && τ 2) at y
    rw [c,a,Bool.and_true] at x
    rw [d,b,Bool.and_true,← x] at y
    contradiction

end Verity.Wiring

namespace Verity.Wiring
/-- One common right operand and the preceding result on the left. -/
private def lastOnly (n : Nat) (h : 0 < n) : Bool := Id.run do
  let d := Repeat.scan (count := n) (u := 2) (fun _ => Binary.Op.mul) fun j i =>
    if i == 0 then ⟨1+j.val,by omega⟩ else ⟨0,by omega⟩
  let z := d.output ⟨n-1,by change n-1 < n; omega⟩
  let some b := d.query [n-1] | return false
  let .apply .mul src := d.gate z | return false
  return z.val == n+1 && (src 0).val == n && (src 1).val == 0 &&
    b.inputs.map Fin.val == [n,0] && b.outputs == [z] && b.contains z && (d.query [n]).isNone

#guard lastOnly 1000000000000 (by decide)
end Verity.Wiring

-- Sharing preserves both uses. One shifted wire invalidates a whole row,
-- even if all gate values happen to match.
#guard Verity.resolveRows 2 (fun i : Nat => some (i/2)) (fun i j => 2*i+j)
  #[4,5,4,5] == some #[2,2]
#guard (Verity.resolveRows 2 (fun i : Nat => some (i/2)) (fun i j => 2*i+j)
  #[4,5,4,7]).isNone
