import verity.protocols.Verity
import verity.protocols.Sharing
import verity.runtime.Runtime

namespace Exchange.Examples
open Verity (Bits Message)

abbrev Script := Build (fun _ => Bool) "V"
def names := ["P","V","M"]

/-- The two messages from P at the second round belong to different children. -/
def overlap : Script Unit := do
  parallel (do
    let c ← challenge "V" ["P"] 1
    let x ← message? "P" ["V"] ((fun b stop => if stop then none else some b) <$> c)
    check ((fun a b _ => a 0 == b 0) <$> c <*> x))
    (do
      let q ← message "M" ["P"] (pure fun _ => .pure fun _ => true : Expr (Bool → Message 1))
      let a ← message "P" ["M"] ((fun bits _ => Thunk.pure bits) <$> q)
      let r ← message "M" ["V"] ((fun bits _ => Thunk.pure bits) <$> a)
      check ((fun bits _ => bits 0) <$> r))

def play (stop : Bool) (deliver : Party → History → History := fun _ => id) :=
  ((build overlap).simulate names (fun p _ => p == "P" && stop)
    (fun _ _ => some fun _ => false) deliver).toOption

#guard (play false).bind Run.verdict == some true
#guard (play true).any fun r =>
  r.verdict.isNone && (r.localState "M").history.all (·.data.isSome) &&
  r.sent.any (fun m => m.sender == "M" && m.round == 2 && m.data.isSome)

-- Lost private data becomes visible only when M cannot finish its own report.
#guard (play false (fun p batch => if p == "M" then [] else batch)).any fun r =>
  r.verdict.isNone && (r.localState "M").faults.map Prod.snd == [.missing] &&
    (r.localState "V").faults.isEmpty && r.sent.any (fun m => m.round == 2 && m.data.isNone)
#guard (play false (fun p b => if p == "M" then b ++ b else b)).any fun r =>
  r.verdict.isNone && (r.localState "M").faults.map Prod.snd == [.malformed]
#guard (play false (fun p b => if p == "M" then b.map fun m => {m with sender := "V"}
    else b)).any fun r => (r.localState "M").faults.map Prod.snd == [.malformed]

-- Private failures do not leak into independent verifier decisions.
def privateOnly : Script Unit := do
  discard (message? "P" ["M"] (pure fun _ => none : Expr (Bool → Option (Bits 0))))
  discard (message "P" ["V"] (pure fun _ => .pure Fin.elim0 : Expr (Bool → Message 0)))

#guard ((build privateOnly).simulate names (fun _ _ => true) (fun _ _ => none)).toOption.any
  fun r => r.verdict == some true && (r.localState "V").history.length == 1

def hidden : Script Unit := do
  let privateBit ← challenge "M" ["P"] 1
  check ((fun b _ => b 0) <$> privateBit)
#guard ((build hidden).validate names).toOption.isNone
#guard ((build overlap).validate ["V","P"]).toOption.isNone

-- A child cannot publish a verdict while its sibling is still running.
#guard
  let closed : Script Unit := do
    check (pure fun _ => true)
    checkpoint
  let invalid := build (parallel closed overlap)
  (invalid.validate names).toOption.isNone &&
    ((build (parallel overlap closed)).validate names).toOption.isNone

-- Any sender can share. Other recipients, senders, rounds and fresh bits stay distinct.
#guard
  let send := fun (p : Party) (to : List Party) => do
    discard (message p to (pure fun x => Thunk.pure fun _ : Fin 1 => x) : Script _)
  let pair := send "M" ["P","V"]
  let fresh : Script Unit := do discard (challenge "M" ["P","V"] 1)
  let p := (build do
    parallelAll [pair, pair, send "M" ["V"], send "P" ["V"], fresh, fresh]
    pair).share
  p.messages.size == 6 && p.candidates.isEmpty &&
    (p.validate names).toOption.isSome &&
    (p.messages.toList.map fun m => (m.round,m.sender,m.recipients)) ==
      [(0,"M",["P","V"]),(0,"M",["V"]),(0,"P",["V"]),
       (0,"M",["P","V"]),(0,"M",["P","V"]),(1,"M",["P","V"])]

-- Sharing the first send makes the second pair read the same address.
-- The challenges and their replies must stay separate.
private def child : Exchange.Script (fun _ => Bool) Unit := do
  let a ← publish (pure fun x => Thunk.pure fun _ : Fin 1 => x)
  let b ← publish ((fun a _ => Thunk.pure fun i : Fin 1 => !a i) <$> a)
  let c ← random 1
  let y ← publish ((fun b c _ => Thunk.pure fun i : Fin 1 => b i ^^ c i) <$> b <*> c)
  check ((fun b c y _ => (b 0 ^^ c 0) == y 0) <$> b <*> c <*> y)

#guard
  let once := (build (parallelAll [child, child])).share
  let p := once.share (by apply Protocol.Match.found; rfl)
  once.messages.size == 7 && p.messages.size == 6 && p.share.messages.size == 6 &&
    (p.tape [⟨1,fun _ => false⟩,⟨1,fun _ => true⟩]).toOption.any fun coins =>
      (p.simulate [prover, verifier] (fun _ _ => true) (fun _ => coins)).toOption.any fun r =>
        r.verdict == some true && (r.sent.filter (·.round == 3)).map (·.data.map List.ofFn) ==
          [some [false],some [true]]

-- Replay the same deliveries through each extracted local algorithm.
def replay (stop : Bool) : Bool := Id.run do
  let some r := play stop | return false
  for p in names do
    let .ok alg := (build overlap).compile names p | return false
    let localRun := alg.run (M := Id) (fun _ => p == "P" && stop)
      (fun _ => some fun _ => false)
      (fun t _ _ => r.sent.filter fun m => m.round == t && m.recipients.contains p)
      (fun _ _ => ())
    let summary := fun (s : State) => (s.history.map fun m =>
      (m.toRoute,m.data.map List.ofFn),s.decisions)
    if summary localRun != summary (r.localState p) then return false
  return true

#guard replay true && replay false

/-- Decide once per period. Carry the earlier publication by reference. -/
def linked : Script Unit := do
  let prior ← message "P" ["V"] (pure fun b => .pure fun _ => b : Expr (Bool → Message 1))
  check ((fun x valid => valid && x 0) <$> prior)
  checkpoint
  let now ← message? "P" ["V"] ((fun x stop => if stop then none else some x) <$> prior)
  check ((fun a b _ => a 0 == b 0) <$> prior <*> now)

def decisions (valid stop : Bool) :=
  ((build linked).simulate names (fun _ t => if t == 0 then valid else stop)
    (fun _ _ => none)).toOption.map fun r => (r.localState "V").decisions

#guard decisions true false == some #[(1,some true),(2,some true)]
#guard decisions true true == some #[(1,some true),(2,none)]
#guard decisions false false == some #[(1,some false),(2,some false)]

-- A verdict is published before any input to the next period is read.
-- In particular the runner never requests a fictitious third input.
private def ordered : Bool := Id.run do
  let s := build linked
  let .ok r := s.simulate names (fun _ t => t == 0) (fun _ _ => none) | return false
  let (v,events) := ((s.project "V").run (M := StateM (List (Nat × Option Bool)))
    (fun t => do modify (· ++ [(t,none)]); return t == 0) (fun _ => pure none)
    (fun t _ _ => pure (r.sent.filter (·.round == t)))
    (fun t b => modify (· ++ [(t,b)]))).run []
  return v.decisions == (r.localState "V").decisions &&
    events == [(0,none),(1,some true),(1,none),(2,some true)]

#guard ordered

end Exchange.Examples
