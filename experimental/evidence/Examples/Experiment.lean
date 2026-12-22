import security.Proofs.Interaction
import verity.protocols.accounting.memory.PoUS

/-! One timed read as an experiment. The attester's clock reads the
    program's own use, coins don't, and every failed run stays in the
    denominator. -/
set_option autoImplicit false
namespace Rounds.Examples.Experiment

inductive Request : Party → Type → Type where
  | store : Request "P" (Bool × Bool)
  | address : Request "A" Message
  | reading : Request "A" (Bool × Nat)

/-- The stored bits, then the address. -/
abbrev Trial := (Bool × Bool) × Bool

def word (t : Trial) : Bool := if t.2 then t.1.2 else t.1.1

def protocol : Protocol Request :=
  pous "P" "A" "V" 1 .store (fun _ => .address) (fun _ => .reading)
    (fun x q => some [word (x, q == [true])])
    fun _ (truth, elapsed) _ b => b == [truth] && decide (elapsed ≤ 5)

def bits : List Bool := [false,true]

def experiment : Rounds.Experiment Request Trial where
  trials := bits.flatMap fun a => bits.flatMap fun b => bits.map fun q => ((a,b),q)
  uniform := by
    refine ⟨by decide, by decide, ?_⟩
    rintro ⟨⟨a,b⟩,q⟩
    cases a <;> cases b <;> cases q <;> decide
  answer t := fun {_ _} r _ => match r with
    | .store => some t.1
    | .address => some [t.2]
    | .reading => none

/-- A program answers after `elapsed` ticks, or never. `forgets` keeps only
    the first word and guesses the second. -/
structure Program where
  elapsed : Nat
  replies : Bool := true
  forgets : Bool := false

/-- A program reads its store. Its use is the time it takes. -/
abbrev model : Model (Bool × Bool) Trial Nat where
  Program := Program
  strategy prog x _ xs _ :=
    if prog.replies then
      xs.head?.bind fun q => some [word ((x.1, !prog.forgets && x.2), q == [true])]
    else none
  usage prog _ := prog.elapsed

/-- Only the attester's reading is measured. Its address is a coin. -/
def clock : Measurement Request "P" "V" Trial Nat where
  measured := fun {_ _} r => match r with
    | .reading => true
    | _ => false
  attested := by intro _ _ r; cases r <;> simp
  reading t elapsed := fun {_ _} r _ => match r with
    | .reading => some (word t, elapsed)
    | _ => none

abbrev Accepted (prog : Program) (t : Trial) : Prop :=
  model.Accepted experiment clock Prod.fst (fun _ => protocol) prog t

def history (prog : Program) (t : Trial) : Option History :=
  protocol.played "P" (model.strategy prog t.1) (clock.supply experiment t (model.usage prog t))

def accepted (prog : Program) : Nat := experiment.trials.countP fun t => decide (Accepted prog t)

#guard protocol.valid
-- On time, late, silent and forgetful, out of the same eight trials.
#guard experiment.trials.length == 8
#guard accepted ⟨5,true,false⟩ == 8
#guard accepted ⟨6,true,false⟩ == 0
#guard accepted ⟨5,false,false⟩ == 0
#guard accepted ⟨5,true,true⟩ == 6
-- A late answer completes with verdict zero. A missing one is never timed,
-- and its verdict is absent.
#guard history ⟨6,true,false⟩ ((true,false),false) ==
  some #[some [false], some [true], some [false], some [false], some [false]]
#guard history ⟨5,false,false⟩ ((true,false),false) == some #[some [false], none, none, none, none]

/-- The same program and trial give the attester the same address whatever
    time is reported. -/
theorem address_fixed (t : Trial) (u : Nat) (n : Nat) :
    clock.supply experiment t u .address n = some [t.2] := rfl

/-- The clock reads the time of the program that ran. -/
theorem reading_measured (t : Trial) (prog : Program) (n : Nat) :
    clock.supply experiment t (model.usage prog t) .reading n = some (word t, prog.elapsed) := rfl

private theorem rounds : protocol =
    [challenge "A" [] .address,
     ⟨"P", [0], .ask .store, fun x xs => xs.head?.bind fun q => some [word (x, q == [true])], false⟩,
     ⟨"A", [0,1], .ask .reading, fun x xs => match xs with
        | [_,b] => some [b == [x.1] && decide (x.2 ≤ 5)]
        | _ => none, false⟩,
     ⟨"A", [2], .none, fun _ xs => some [1 > 0 && xs.all (· == [true])], false⟩,
     report "V" 3] := rfl

/-- The prompt program implements the honest reads and always passes, and a
    late one fails. -/
theorem discriminates :
    model.Discriminates experiment clock Prod.fst fun _ => protocol := by
  refine ⟨⟨⟨5,true,false⟩, ?_, by decide +kernel⟩, ⟨6,true,false⟩, ((false,false),false), ?_, ?_⟩
  · intro t _
    apply Protocol.Follows.implements rfl
    intro i r e mine n xs memory
    have at_i := (congrArg (·[i]?) rounds).symm.trans e
    match i with
    | 0 | 2 | 3 | 4 => cases at_i; simp [challenge, report, verdict] at mine
    | 1 =>
      cases at_i
      obtain ⟨⟨a,b⟩,q⟩ := t
      rfl
    | _+5 => cases at_i
  · decide
  · decide +kernel

/-- The forgetful program passes with probability 3/4. Its two failures
    stay in the denominator. -/
theorem forgetful : Verity.hits experiment.trials (Accepted ⟨5,true,true⟩) = 6 ∧
    Verity.hits experiment.trials (fun t => ¬Accepted ⟨5,true,true⟩ t) = 2 := by
  have six : Verity.hits experiment.trials (Accepted ⟨5,true,true⟩) = 6 := by
    rw [Verity.hits.count _ (fun t => decide (Accepted ⟨5,true,true⟩ t)) (by simp)]
    decide +kernel
  have all := Verity.hits.total experiment.trials (Accepted ⟨5,true,true⟩)
  rw [six] at all
  exact ⟨six, by simpa using Nat.add_left_cancel (all.trans (by decide : _ = 6 + 2))⟩

/-- Every run of a silent program aborts. It is never accepted, and
    dropping its aborts would leave nothing to count. -/
theorem silent : experiment.atMost 0 (Accepted ⟨5,false,false⟩) ∧
    Verity.hits experiment.trials (fun t => ¬Accepted ⟨5,false,false⟩ t) = 8 := by
  have zero : Verity.hits experiment.trials (Accepted ⟨5,false,false⟩) = 0 := by
    rw [Verity.hits.count _ (fun t => decide (Accepted ⟨5,false,false⟩ t)) (by simp)]
    decide +kernel
  have all := Verity.hits.total experiment.trials (Accepted ⟨5,false,false⟩)
  rw [zero, Nat.zero_add] at all
  refine ⟨?_, all⟩
  unfold Rounds.Experiment.atMost Verity.atMost
  rw [zero]
  decide +kernel

/-! ## What validity leaves open -/

/-- No experiment runs over an empty type, though the empty list lists each
    of its elements exactly once. -/
theorem no_empty {I : Inputs} : Rounds.Experiment I Empty → False := fun E => by
  obtain ⟨some, _⟩ := List.exists_mem_of_ne_nil _ E.uniform.1
  exact some.elim

def always : Protocol Request := [verdict "V" [] fun _ => true]
def never : Protocol Request := [verdict "V" [] fun _ => false]

/-- Both graphs are valid. One rejects nobody and the other accepts nobody. -/
theorem valid_only : always.valid = true ∧ never.valid = true ∧
    ¬(model.Discriminates experiment clock Prod.fst fun _ => always) ∧
    ¬(model.Discriminates experiment clock Prod.fst fun _ => never) := by
  refine ⟨rfl, rfl, ?_, ?_⟩
  · rintro ⟨_, prog, t, _, rejected⟩
    exact rejected ⟨#[some [true]], rfl, (by decide : always.accepts "V" _)⟩
  · rintro ⟨⟨prog, _, all⟩, _⟩
    obtain ⟨h, run, accept⟩ := all ((false,false),false) (by decide)
    have : some #[some [false]] = some h := run
    cases this
    exact absurd accept (by decide)

end Rounds.Examples.Experiment
