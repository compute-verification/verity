module

public import constructions.Network.Honest
public import constructions.Network.Sound
public import constructions.Network.Count
meta import constructions.Network.Honest
meta import constructions.Network.Sound
meta import constructions.Network.Count

/-! A period of two windows by evaluation, under two sessions of the attester's key; the breaks of runs
    of the graph, honest and forged; and K at a schedule of 9,600 connections of at most 4,096 cells. -/

@[expose] public section
set_option autoImplicit false
namespace Constructions.Network.Toy
open Rounds Rounds.Execution

/-- Key 5 signs windows 3 and 4 in session 2; key 6 signs from window 5 on in session 9. The period
    is windows 4 and 5. -/
def two : Params scheme := ⟨[⟨5, 2, 3⟩, ⟨6, 9, 5⟩], 4, 2, 77, 9⟩

def rowsOf (w : Nat) : List (List Bool) × List (List Bool) := ([[w % 2 == 0, true], [false]], [[true], []])

/-- The honest attester's report of windows 4 and 5. -/
def report : List (ExecutionPhase scheme) :=
  [4, 5].filterMap fun w => attest scheme two sign 8 0 w (rowsOf w).1 (rowsOf w).2

/-- The registration of window w names the commitments of its two rows under their domains. -/
def registration (w : Nat) : List Nat :=
  ((entryAt two w).map fun e => [.ingress, .egress].map fun d =>
    Common.Toy.mix [scheme.commit (if d = .ingress then (rowsOf w).1 else (rowsOf w).2),
      scheme.domain (e.stamp d w) two.schedule]).getD []

def declaration : Declaration scheme := ⟨[registration 4, registration 5], [[42]]⟩

def answers (d : Declaration scheme) : Answers scheme :=
  ⟨d.windows.map fun reg => ⟨scheme.id reg, true, 9⟩, d.audits.map fun reg => ⟨scheme.id reg, true, 0⟩⟩

-- The period is accepted.
#guard accepts two declaration report (answers declaration)

-- The windows' reports exchanged: each is signed for the other window, under the other session.
#guard !accepts two declaration report.reverse (answers declaration)

-- A registration that names window 4's rows for window 5.
#guard !accepts two ⟨[registration 4, registration 4], [[42]]⟩ report (answers ⟨[registration 4, registration 4], [[42]]⟩)

-- A window's answer that does not accept.
#guard !accepts two declaration report
  { answers declaration with windows := (answers declaration).windows.map fun a => { a with accept := false } }

-- A period that starts before the first entry's stretch.
#guard !accepts { two with first := 2 } declaration report (answers declaration)

/-- The entry of `params`. -/
def key : Entry scheme := ⟨5, 2, 3⟩

/-- The device of the graph's honest run: it saw `traffic` and signed the report's rows and records. -/
def attester : Attester scheme where
  issued _ := [.rows (key.stamp .ingress 4) 0 traffic.1, .rows (key.stamp .egress 4) 0 traffic.2] ++
    [.ingress, .egress, .fails].map fun d => .record (key.stamp d 4) 8
  seen st := if st.end = .ingress then traffic.1 else traffic.2

/-- The verdict of a run in which `σ` plays the attester, and for ingress and egress whether the
    finder returns a break of its report. -/
def attesterRun (σ : Strategy) : Option Message × Option (List Bool) :=
  let out := (σ.play "attester" (inputs traffic) protocol nofun).run []
  (out.1 (), match out.2 with
    | .turn _ _ _ (some report) :: _ => (reader.report report).map fun r => r.flatMap fun x =>
        (x.rows.zip [.ingress, .egress]).map fun (ρ, d) =>
          (attester.findBreak params key 4 d ρ).isSome
    | _ => none)

-- The attester's own report is accepted and gives no break.
#guard attesterRun (fun _ => some (observe traffic)) = (some [true], some [false, false])

-- A report of other ingress rows under the attester's key is accepted, and the finder returns its break.
#guard attesterRun (fun _ => some (observe ([[false, false], [], [true]], traffic.2))) = (some [true], some [true, false])

-- K with no window's term: 13 bits a connection, for the schedules and again for the lengths.
#guard K (List.replicate 9600 4096) 0 [] = 249600

-- A window's bits: 5 free, at most 37 sets of incorrect proof blocks, 16 bits they can set, 9 jitter patterns.
#guard K [] 0 [⟨5, 37, 16, 9, 0⟩] = 5 + 6 + 16 + 4

end Constructions.Network.Toy
