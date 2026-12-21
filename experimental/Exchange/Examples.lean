import Exchange.Runtime

namespace Exchange.Examples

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
#guard ((build overlap).issueFrom "V" "outer" |>.validate ("outer" :: names)).toOption.isSome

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

end Exchange.Examples
