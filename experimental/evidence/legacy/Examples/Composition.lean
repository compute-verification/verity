import evidence.legacy.Sharing
import evidence.legacy.SPOT
import evidence.legacy.Constructions.Recursion
import evidence.legacy.Examples.Integrated

/- Two independent checks of one matrix product. Rows.encode is transparent.
   Re-execution here tests the statements and gives no resource guarantee. -/
set_option autoImplicit false
namespace Exchange.Examples.Composition
open Verity Verity.Matrix
open Verity.Matrix.Example (bits data)

-- Eight operands followed by four dot products. Each dot product has
-- two stage-two blocks, computing m = a₀b₀ and y = m + a₁b₁.
abbrev Input := roles Pearl.Inputs Unit Unit Unit
abbrev Roots := Bits (12 * 16)
abbrev Word := Bits 16

private def encode (x : UInt8) : Rows.Row 8 8 := ⟨bits x, fun _ => false⟩
private def packRows {k : Nat} (x : Fin k → UInt8) := Rows.publish Rows.encode (encode ∘ x)
private def read {k : Nat} (x : Bits (k * 16)) (i : Fin k) : UInt8 :=
  byte (Rows.decode (w := 8) (r := 8) (word x i)).value

private def opens {k : Nat} (roots : Fin k → Word) (x : Bits (k * 16)) :=
  Rows.check Rows.encode roots id (fun i => Rows.decode (w := 8) (r := 8) (word x i))

private def dot (v : Fin 4 → UInt8) := Pearl.dot (v 0,v 1) (v 2,v 3)

private def commit (x : Pearl.Inputs) : Packed (12 * 16) :=
  packRows (Fin.addCases (m := 8) (n := 4) x (fun t => dot (x ∘ Pearl.inputs t)))

private def inputs (r : Roots) (t : Fin 4) (k : Fin 4) : Word :=
  word r ((Pearl.inputs t k).castAdd 4)

private def output (r : Roots) (t : Fin 4) : Word := word r (Fin.natAdd 8 t)

private def intermediate (i : Bits 2) (x : Pearl.Inputs) : Packed 16 :=
  let v := x ∘ Pearl.inputs (first i)
  packRows (fun _ : Fin 1 => v 0 * v 2)

private def four {T : Type} (a b c d : T) : Fin 4 → T
  | 0 => a
  | 1 => b
  | 2 => c
  | _ => d

-- Both blocks use the same circuit (a,b,c) ↦ a*b + c.
private def select (r : Roots) (i : Bits 2) (mid : Word) (j : Bits 1) : Fin 4 → Word :=
  let v := inputs r (first i)
  if j 0 then four (v 1) (v 3) mid (output r (first i))
  else four (v 0) (v 2) (Rows.encode (encode 0)).get mid

private def proveBlock (i : Bits 2) (j : Bits 1) (x : Pearl.Inputs) : Packed (4 * 16) :=
  let v := x ∘ Pearl.inputs (first i)
  let m := v 0 * v 2
  packRows (if j 0 then four (v 1) (v 3) m (dot v) else four (v 0) (v 2) 0 m)

private def verifyBlock (roots : Fin 4 → Word) (a : Bits (4 * 16)) : Bool :=
  let v := read a
  opens roots a && (v 0 * v 1 + v 2 == v 3)

private def products (s : Bits 8) (x : Pearl.Inputs) : Packed (4 * 16) :=
  packRows (fun t : Fin 4 => (Pearl.honest s x t).1)

private def reveal (s : Bits 8) (i : Bits 2) (x : Pearl.Inputs) : Packed (6 * 16) :=
  let t := first i
  let y := Pearl.honest s x t
  packRows (Fin.addCases (m := 4) (n := 2) (x ∘ Pearl.inputs t) (fun j => if j == 0 then y.1 else y.2))

private def verifyWork (r : Roots) (s : Bits 8) (f : Bits (4 * 16)) (i : Bits 2)
    (reply : Bits (6 * 16)) : Bool :=
  let t := first i
  let roots := Fin.addCases (m := 4) (n := 2) (inputs r t)
    (fun j => if j == 0 then word f t else output r t)
  opens roots reply && Pearl.checkTile s t (read reply)

private theorem agree {k l : Nat} {x : Fin k → Word} {y : Fin l → Word}
    {a : Bits (k * 16)} {b : Bits (l * 16)}
    (lOk : opens x a = true) (rOk : opens y b = true)
    (i : Fin k) (j : Fin l) (same : x i = y j) : read a i = read b j := by
  have h := (Rows.checked lOk).1 i
  have g := (Rows.checked rOk).1 j
  simp only [id_eq] at h g
  rw [← h, ← g] at same
  have rows := congrArg (Rows.decode (w := 8) (r := 8)) same
  rw [Rows.roundtrip, Rows.roundtrip] at rows
  unfold read
  rw [rows]

-- When both checks open the result of the same dot product, their
-- answers agree even if the intermediate commitments differ.
theorem sameOutput {r : Roots} {i : Bits 2} {mid : Word} {s : Bits 8}
    {f a : Bits (4 * 16)} {b : Bits (6 * 16)}
    (left : verifyBlock (select r i mid (fun _ => true)) a = true)
    (right : verifyWork r s f i b = true) : read a 3 = read b 5 := by
  simp only [verifyBlock, verifyWork, Bool.and_eq_true] at left right
  exact agree left.1 right.1 3 5 rfl

-- Each child stands alone. Only the verifier needs the derived statement.
private def proof (abort : Bool) : Script Input Unit := do
  let roots ← publish (pure commit)
  spotWith prover 2 1 (pure intermediate) ((fun r i m j => some (select r i m j)) <$> roots)
    fun request i j => do
      let reply ← message? prover [verifier] ((fun a b x =>
        if abort then none else some (proveBlock a b x).get) <$> i <*> j)
      check ((fun q a _ => q.any fun s => verifyBlock s a) <$> request <*> reply)

private def work (emit : Pearl.Inputs → Packed 192) : Script Input Unit := do
  let roots ← publish (pure emit)
  let salt ← random 8
  let formed ← publish (products <$> salt)
  let sample ← random 2
  discard <| checkedMessage prover (reveal <$> salt <*> sample)
    ((fun r s f i a _ => verifyWork r s f i a) <$> roots <*> salt <*> formed <*> sample)

private def together (abort : Bool) := parallel (proof abort) (work (fun x => commit x))
private def separate := build (together false)
def combined := separate.share

-- The same operation on different inputs must stay separate.
#guard (build (parallel (proof false) (work (fun x => commit (fun i => x (i+1)))))).share.messages.size == 10

-- The first shared send starts where the parent put these protocols.
#guard
  let p := (build (I := Input) (v := verifier) do
    let a ← random 1
    check ((fun b _ => b 0) <$> a)
    checkpoint
    together false).share
  (p.validate [prover,verifier]).toOption.isSome &&
    p.decisions.map (·.before) == [1,6] &&
    p.messages.toList.map (·.round) == [0,1,2,3,4,5,2,3,4,5]

private abbrev Coins := List (Σ n, Bits n)
private def play (p : Protocol Input verifier) (coins : Coins)
    (x : Pearl.Inputs := byte ∘ data) : Option Run := do
  let tape ← (p.tape coins).toOption
  (p.simulate [prover,verifier] (fun role _ => assign x () () () role) (fun _ => tape)).toOption

private def packets (r : Run) := r.sent.map fun m =>
  (m.sender, m.recipients, m.round, m.data.map List.ofFn)

private def compare (i : Fin 4) (j : Bool) (s : UInt8) (k : Fin 4)
    (x : Pearl.Inputs := byte ∘ data) : Bool := Id.run do
  let a := (⟨2,sampleBits i⟩ : Σ n, Bits n)
  let b := (⟨1,fun _ => j⟩ : Σ n, Bits n)
  let c := (⟨8,bits s⟩ : Σ n, Bits n)
  let d := (⟨2,sampleBits k⟩ : Σ n, Bits n)
  let some p := play (build (proof false)) [a,b] x | return false
  let some w := play (build (work commit)) [c,d] x | return false
  let some two := play separate [a,c,b,d] x | return false
  let some one := play combined [a,c,b,d] x | return false
  let parallelRounds := (packets p).zip (packets w) |>.flatMap fun (a,b) => [a,b]
  return [p,w,two,one].all (·.verdict == some true) &&
    (packets p).head? == (packets w).head? &&
    packets two == parallelRounds && packets one == parallelRounds.eraseIdx 1

#guard [0,173].all fun s => (List.finRange 4).all fun i =>
  [false,true].all fun j => (List.finRange 4).all fun k => compare i j s k

#guard
  let p := combined
  p.rounds == 5 && Recursion.eligible prover p &&
    p.messages.toList.map (·.round) == [0,1,2,3,4,1,2,3,4] &&
    p.messages.toList.map (fun m => m.source.needs.map (·.id)) ==
      [[],[],[1],[],[1,3],[],[5],[],[5,7]]

-- Recursion must preserve both pairs of simultaneous challenges and
-- both pairs of simultaneous prover replies after sharing the first send.
#guard
  let commit : Commitment Unit 192 := fun _ {n} v _ j =>
    if h : j.val < n then v ⟨_,h⟩ else false
  (Recursion.hide (J := Input) prover combined commit).toOption.any fun wrap =>
    let p : Protocol Input verifier := build (wrap prover (pure fun x _ => x)
      (fun _ _ => ()) (Recursion.disclose prover combined (pure id)))
    (p.messages.toList.take 9).map (·.round) == [0,1,1,2,2,3,3,4,4] &&
    [0,173].all fun s => (List.finRange 4).all fun i =>
      [false,true].all fun j => (List.finRange 4).all fun k =>
        let coins : Coins := [⟨2,sampleBits i⟩,⟨8,bits s⟩,⟨1,fun _ => j⟩,⟨2,sampleBits k⟩]
        (play p coins).any (·.verdict == some true)

-- An explicit abort in the base argument leaves the PoUW opening intact.
#guard
  let aborted := (build (together true)).share
  let coins : Coins := [⟨2,sampleBits 0⟩,⟨8,bits 173⟩,⟨1,fun _ => true⟩,⟨2,sampleBits 1⟩]
  (play aborted coins).any fun stopped =>
    (play combined coins).any fun normal =>
      stopped.verdict.isNone && (stopped.sent.filter (·.data.isNone)).map (·.key.id) == [4] &&
        (packets stopped).eraseIdx 7 == (packets normal).eraseIdx 7

-- The two replies depend on different private inputs. The prover can
-- recover inputs through the current round, including after an idle round.
#guard
  let emit : Build (fun _ => Bool) "v" (Expr (Bits 1)) :=
    message "p" ["v"] (pure fun x => Thunk.pure fun _ => x)
  let inner := build do
    let a ← emit
    advance
    let b ← emit
    check ((fun a b _ => a 0 != b 0) <$> a <*> b)
  let copy : Commitment Unit 1 := fun _ {n} x _ _ => if h : 0 < n then x ⟨0,h⟩ else false
  (Recursion.hide (J := fun _ => Nat → Bool) "p" inner copy).toOption.any fun wrap =>
    let reveal := Recursion.disclose (J := fun _ => Nat → Bool) (w := "v") "p" inner
      (pure fun _ => false)
    let outer := build (wrap "p" (pure id) (fun _ _ => ()) reveal)
    outer.messages.toList.map (·.round) == [0,2,3,4] &&
    [false,true].all fun x => [false,true].all fun y =>
      let input := fun (t : Nat) => if t == 0 then x else y
      let direct := inner.simulate ["p","v"] (fun _ => input) (fun _ _ => none)
      let recursive := outer.simulate ["p","v"] (fun _ now t => t ≤ now && input t) (fun _ _ => none)
      (direct.toOption.bind Run.verdict) == some (x != y) && recursive.toOption.any fun r =>
        r.verdict == some (x != y) && r.sent.map (·.data.map List.ofFn) ==
          [some [x],some [y],some [x],some [y]]

end Exchange.Examples.Composition
