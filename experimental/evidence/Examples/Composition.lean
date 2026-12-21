import evidence.Examples.At
import evidence.Examples.Integrated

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

private def commit (x : Pearl.Inputs) : Message (12 * 16) :=
  packRows (Fin.addCases (m := 8) (n := 4) x (fun t => dot (x ∘ Pearl.inputs t)))

private def inputs (r : Roots) (t : Fin 4) (k : Fin 4) : Word :=
  word r ((Pearl.inputs t k).castAdd 4)

private def output (r : Roots) (t : Fin 4) : Word := word r (Fin.natAdd 8 t)

private def intermediate (i : Bits 2) (x : Pearl.Inputs) : Message 16 :=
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

private def proveBlock (i : Bits 2) (j : Bits 1) (x : Pearl.Inputs) : Message (4 * 16) :=
  let v := x ∘ Pearl.inputs (first i)
  let m := v 0 * v 2
  packRows (if j 0 then four (v 1) (v 3) m (dot v) else four (v 0) (v 2) 0 m)

private def verifyBlock (roots : Fin 4 → Word) (a : Bits (4 * 16)) : Bool :=
  let v := read a
  opens roots a && (v 0 * v 1 + v 2 == v 3)

private def base (statement : At verifier (Fin 4 → Word))
    (i : At prover (Bits 2)) (j : At prover (Bits 1)) : Script Input (At verifier Bool) := do
  let reply ← send verifier (proveBlock <$> i <*> j)
  return verifyBlock <$> statement <*> reply

private def products (s : Bits 8) (x : Pearl.Inputs) : Message (4 * 16) :=
  packRows (fun t : Fin 4 => (Pearl.honest s x t).1)

private def reveal (s : Bits 8) (i : Bits 2) (x : Pearl.Inputs) : Message (6 * 16) :=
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

abbrev proof : FirstMessage Input 192 :=
  ⟨commit, fun r => spot 2 1 r intermediate select base⟩

abbrev work : FirstMessage Input 192 :=
  ⟨fun x => commit x, fun r => pouw 8 2 r products reveal verifyWork⟩

def combined := shareFirst proof work
private def separate := both proof.run work.run

-- Changing which inputs are committed keeps both messages.
#guard
  let shifted : FirstMessage Input 192 :=
    ⟨fun x => commit (fun i => x (i + 1)), work.rest⟩
  (compile (shareFirst proof shifted)).messages.size == 10

-- The unshared schedule has an extra copy at address 5. All other
-- addresses in the second protocol shift by one, including its coins.
private def sharedKey (k : Key) : Key :=
  ⟨if k.id == 5 then 0 else if k.id > 5 then k.id - 1 else k.id, k.width⟩

private def routes (p : Protocol Input verifier) (rename : Key → Key) :=
  p.messages.toList.map fun m =>
    let coin := match m.source with | .challenge => true | .compute _ => false
    ({m.toRoute with key := rename m.key}, coin, m.source.needs.map rename)

/-- After renaming addresses the only extra send is the duplicate.
    Each challenge keeps its round, sender, recipient and width. -/
theorem sameSchedule :
    let a := routes (compile combined) id
    let b := routes (compile separate) sharedKey
    b = a.take 5 ++ a.take 1 ++ a.drop 5 ∧
    (compile combined).rounds = (compile separate).rounds := by
  dsimp only [routes, compile, build, buildWith, combined, separate, shareFirst, both,
    FirstMessage.run, proof, work, spot, pouw, base, sendFresh, send, send?, check, checkpoint]
  exact ⟨rfl,rfl⟩

private def decision (s : Protocol Input verifier) (get : Fresh) : Option Bool := do
  let [d] := s.decisions | none
  let f ← d.test.eval fun k _ => get k
  return f ()

/-- On arbitrary message contents, expanding the first message twice
    preserves the verifier's test. Transport faults are handled separately. -/
theorem sameDecision (get : Fresh) :
    decision (compile combined) get = decision (compile separate) (fun k => get (sharedKey k)) := by
  dsimp only [decision, compile, build, buildWith, combined, separate, shareFirst, both,
    FirstMessage.run, proof, work, spot, pouw, base, sendFresh, send, send?, check, checkpoint]
  rfl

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
  let some p := play (compile proof.run) [a,b] x | return false
  let some w := play (compile work.run) [c,d] x | return false
  let some two := play (compile separate) [a,c,b,d] x | return false
  let some one := play (compile combined) [a,c,b,d] x | return false
  let parallelRounds := (packets p).zip (packets w) |>.flatMap fun (a,b) => [a,b]
  return [p,w,two,one].all (·.verdict == some true) &&
    (packets p).head? == (packets w).head? &&
    packets two == parallelRounds && packets one == parallelRounds.eraseIdx 1

#guard [0,173].all fun s => (List.finRange 4).all fun i =>
  [false,true].all fun j => (List.finRange 4).all fun k => compare i j s k

#guard
  let p := compile combined
  p.rounds == 5 && Recursion.eligible p &&
    p.messages.toList.map (·.round) == [0,1,2,3,4,1,2,3,4] &&
    p.messages.toList.map (fun m => m.source.needs.map (·.id)) ==
      [[],[],[1],[],[1,3],[],[5],[],[5,7]]

-- An explicit abort in the base argument leaves the PoUW opening intact.
#guard
  let aborted : Script Input (At verifier Bool) := do
    let r ← send (p := prover) verifier (pure commit)
    let a ← spot 2 1 r intermediate select fun statement _ j => do
      let stop : At prover (Pearl.Inputs → Option (Bits (4 * 16))) := pure fun _ => none
      let reply ← send? verifier (stop.after j)
      return verifyBlock <$> statement <*> reply
    let b ← work.rest r
    return (· && ·) <$> a <*> b
  let coins : Coins := [⟨2,sampleBits 0⟩,⟨8,bits 173⟩,⟨1,fun _ => true⟩,⟨2,sampleBits 1⟩]
  (play (compile aborted) coins).any fun stopped =>
    (play (compile combined) coins).any fun normal =>
      stopped.verdict.isNone && (stopped.sent.filter (·.data.isNone)).map (·.key.id) == [4] &&
        (packets stopped).eraseIdx 7 == (packets normal).eraseIdx 7

end Exchange.Examples.Composition
