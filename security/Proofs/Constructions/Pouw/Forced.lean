import Proofs.Constructions.Pouw.Graph
import Proofs.Constructions.Pouw.Published
import Proofs.Constructions.Pouw.Tied

/-!
# PoUW, the forced problems: what an accepted run of the graph makes the prover solve

One ticket under one salt poses one problem per audit tile (`Problem`). Two coins stay apart:

* the **salt** generates the problems: a tile's noise is SHA-512's stream on the salt, its fixed operand's root and, for an
  activation row, the row's digest (`Problem.shared`);
* the **sample** tests them: it is drawn after the ticket (`TicketFirst`), and `forced` bounds, over it, the chance that the
  run publishes more than the solved problems' work.

`forced` is stated at one salt, for every salt: nothing in it reads how the ticket varies with the salt.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pouw

open PouwVerifier.PearlPlus Properties.Pouw.PearlPlus
open _root_.Pouw (pr)
open _root_.Pouw.PearlPlus.Sample

/-! ## The problems -/

/-- When a value of a run is fixed. Each stage's values are functions of the earlier stages' and of that stage's coin. -/
inductive Stage
  | declared
  | salt
  | committed
  | sample
  | opened
  deriving DecidableEq, Repr

/-- The order of the graph's steps. -/
def Stage.index : Stage → ℕ
  | .declared => 0
  | .salt => 1
  | .committed => 2
  | .sample => 3
  | .opened => 4

/-- A value a problem reads or shares. A fixed operand's rows are the declaration's, registered by W before the salt; an
activation row is the prover's, fixed with the ticket, so after the salt. A fixed operand's noise is one for a pass and
operand, an activation row's one for a call and row. -/
inductive Value
  | salt
  | fixedRow (operand row : ℕ)
  | activationRow (call row : ℕ)
  | fixedNoise (pass operand : ℕ)
  | activationNoise (call row : ℕ)
  | word (call row col : ℕ)
  deriving DecidableEq, Repr

/-- The stage at which a value is fixed. -/
def Value.stage : Value → Stage
  | .salt => .salt
  | .fixedRow .. => .declared
  | .fixedNoise .. => .salt
  | .activationRow .. | .activationNoise .. | .word .. => .committed

/-- **One forced problem**: an audit tile of a call, as the ticket's records place it. -/
structure Problem where
  tile : _root_.Pouw.PearlPlus.Sample.Cell

namespace Problem

variable (c : Problem)

/-- The call the tile is of, and the fixed operand the call multiplies by. -/
def call : ℕ := c.tile.r.matmul.index
def operand : ℕ := c.tile.r.matmul.weight

/-- What the problem reads: the salt, its columns' rows of the fixed operand, and its rows of the call's activations. -/
def inputs : List Value := .salt :: c.tile.cols.map (.fixedRow c.operand) ++ c.tile.rows.map (.activationRow c.call)

/-- The intermediate values it computes that other problems read too: the fixed operand's noise, shared by every tile of
the pass with that operand, and each of its activation rows' noise, shared along the row. -/
def shared : List Value := .fixedNoise c.tile.i c.operand :: c.tile.rows.map (.activationNoise c.call)

/-- What it must output: the committed words of its credited rows and columns. -/
def outputs : List Value :=
  (c.tile.r.credited c.tile.rows c.tile.cols).1.flatMap fun i =>
    (c.tile.r.credited c.tile.rows c.tile.cols).2.map fun j => .word c.call i j

/-- Two problems depend on one another's values: they read one input beside the salt, or share an intermediate. -/
def Linked (c' : Problem) : Prop := ∃ x ∈ c.inputs.tail ++ c.shared, x ∈ c'.inputs.tail ++ c'.shared

end Problem

/-- A problem's outputs are fixed after everything it reads, and before the sample. -/
theorem Problem.ordered (c : Problem) :
    (∀ x ∈ c.inputs ++ c.shared, ∀ y ∈ c.outputs, x.stage.index ≤ y.stage.index) ∧
      ∀ y ∈ c.outputs, y.stage.index < Stage.sample.index := by
  refine ⟨fun x hx y hy => ?_, fun y hy => ?_⟩
  all_goals
    obtain ⟨i, -, hy⟩ := List.mem_flatMap.1 hy
    obtain ⟨j, -, rfl⟩ := List.mem_map.1 hy
  · cases x <;> simp [Value.stage, Stage.index]
  · simp [Value.stage, Stage.index]

/-! ## One prover's accepted runs -/

variable {B : Boundary} {select : Rounds.Message → Option Statement}

/-- **The ticket precedes the sample**: the accepted runs `runs` of one prover, which differ in the sample's coin alone, have
one declaration, one salt and one ticket. The graph sends the ticket before it draws the sample (`Transcript.log`), so a
prover whose reply is a function of what it has read meets this; that Core's `Program` is one is Core's to state. -/
def TicketFirst (runs : AcceptedRun B select → Prop) : Prop :=
  ∀ r r', runs r → runs r' → r.transcript.declaration = r'.transcript.declaration ∧
    r.transcript.salt = r'.transcript.salt ∧ r.transcript.ticket = r'.transcript.ticket

variable {runs : AcceptedRun B select → Prop} {r r' : AcceptedRun B select}

theorem TicketFirst.statement (h : TicketFirst runs) (hr : runs r) (hr' : runs r') : r.statement = r'.statement :=
  Option.some.inj (r.stated.symm.trans (((h r r' hr hr').1 ▸ rfl : select r.transcript.declaration =
    select r'.transcript.declaration).trans r'.stated))

/-- **One ticket, one set of problems**: the runs load the same passes, so pose the same problems. -/
theorem TicketFirst.passes (h : TicketFirst runs) (hr : runs r) (hr' : runs r') : r.passes = r'.passes := by
  obtain ⟨-, hs, ht⟩ := h r r' hr hr'
  have hc : r.decoded.coins = r'.decoded.coins :=
    Option.some.inj (r.decoded.salt_eq.symm.trans ((congrArg B.coins hs).trans r'.decoded.salt_eq))
  have hm : r.decoded.manifests = r'.decoded.manifests :=
    Option.some.inj (r.decoded.ticket_eq.symm.trans ((congrArg B.manifests ht).trans r'.decoded.ticket_eq))
  have e := (planMeans _ _ r.decoded.planned).2.1
  have e' := (planMeans _ _ r'.decoded.planned).2.1
  simp only [inputOf] at e e'
  rw [hc, hm] at e
  exact Except.ok.inj (e.symm.trans e')

/-- The problems a run's ticket poses under its salt. -/
def AcceptedRun.problems (r : AcceptedRun B select) : List Problem := (cells r.passes).map Problem.mk

/-- What the prover answers on each sample: the check's input and openings of some run of `runs`. -/
def answers (runs : AcceptedRun B select → Prop) (passes : List Pass) (t : ℕ) : Answers passes t :=
  fun _ i opener => ∃ r, runs r ∧ i = r.input ∧ opener = r.opener

/-- The run `r` drew the sample `c` and published `n` multiply-accumulates. -/
def AcceptedRun.Published (r : AcceptedRun B select) {passes : List Pass} {t : ℕ} (c : Sample passes t) (n : ℕ) : Prop :=
  Publishes r.input r.opener r.decoded.plan n ∧
    r.decoded.plan.picks = List.ofFn fun j => tileOf (tickets passes) (c j)

/-- **The declaration's part**: a run on a window record at version 2 has each fixed operand one, at the root W registers. -/
theorem AcceptedRun.oneOperand (r : AcceptedRun B select) {w : Lean.Json} (hw : r.statement.window = some w)
    (version : wVersion w = .ok W_VERSION) : OneOperand r.passes :=
  oneOperand_of_tie r.decoded.planned hw version

/-! ## The solved set -/

section Solved

variable {Q R S : Type} (H : Q → R) (s : S) (passes : List Pass) (U : _root_.Pouw.PearlC.Workload)
  (τ : _root_.Pouw.PearlC.Trace)

/-- A problem is solved by the values `U`, `τ`: its tile is good at them (`GoodCell`). -/
def Problem.Solved (q : Problem) : Prop :=
  GoodCell (fun _ : S => runSalt passes) (runRoot passes) H s passes U τ q.tile

open Classical in
/-- **The solved problems**: those of the passes' problems the values solve. -/
noncomputable def solved : List Problem :=
  ((cells passes).filter fun c => GoodCell (fun _ : S => runSalt passes) (runRoot passes) H s passes U τ c).map Problem.mk

theorem mem_solved {q : Problem} (h : q ∈ solved H s passes U τ) : q.tile ∈ cells passes ∧ q.Solved H s passes U τ := by
  obtain ⟨c, hc, rfl⟩ := List.mem_map.1 h
  have := List.mem_filter.1 hc
  exact ⟨this.1, by simpa [Problem.Solved] using this.2⟩

/-- The scalar summary of a set of problems: the number `n` is at most `1 − 1/400` of their multiply-accumulates. -/
def Covers (set : List Problem) (n : ℕ) : Prop :=
  (n : ℚ) ≤ (1 - share) * (set.map fun q => (cellMacs q.tile : ℚ)).sum

theorem covers_solved {n : ℕ} :
    Covers (solved H s passes U τ) n ↔ CreditClaim (fun _ : S => runSalt passes) (runRoot passes) H s passes U τ n := by
  simp [Covers, solved, CreditClaim, List.map_map, Function.comp_def]

end Solved

/-- **The scalar summary, for any set of runs with one ticket.** Fix a prover, the declaration and the salt, and let the sample vary: `runs` are its
accepted runs. With `r₀` any one of them, its fixed operands one each (`OneOperand`), there is a set of problems, fixed
by the values behind the ticket and so before the sample, each a problem of the ticket and solved at those values, such
that over a uniform sample a run publishes a number the set does not cover with probability at most `DELTA` (1/100), or
two of the prover's openings collide (`Rewound`). -/
theorem forced_of_ticketFirst {Q R S : Type} (H : Q → R) (s : S) (first : TicketFirst runs) {r₀ : AcceptedRun B select} (h₀ : runs r₀)
    (one : OneOperand r₀.passes) :
    ∃ set : List Problem,
      (∀ q ∈ set, q ∈ r₀.problems ∧ q.Solved H s r₀.passes (answers runs r₀.passes r₀.statement.draws).workload
        (answers runs r₀.passes r₀.statement.draws).trace) ∧
      (pr (fun c : Sample r₀.passes r₀.statement.draws => ∃ r n, runs r ∧ r.Published c n ∧ ¬ Covers set n) ≤
          (DELTA : ℝ) ∨
        Rewound (answers runs r₀.passes r₀.statement.draws)) := by
  refine ⟨solved H s r₀.passes _ _, fun q hq => ⟨List.mem_map.2 ⟨q.tile, (mem_solved H s _ _ _ hq).1, rfl⟩,
    (mem_solved H s _ _ _ hq).2⟩, ?_⟩
  refine (published_answers (answers runs r₀.passes r₀.statement.draws) H s fun _ _ _ _ _ _ _ => one).imp_left
    (le_trans (_root_.Pouw.pr_mono ?_))
  rintro c ⟨r, n, hr, ⟨hpub, hpicks⟩, hn⟩
  exact ⟨n, r.input, r.opener, ⟨r, hr, rfl, rfl⟩,
    ⟨r.decoded.plan, r.decoded.planned, congrArg Statement.draws (first.statement hr h₀), first.passes hr h₀, hpub, hpicks⟩,
    fun h => hn ((covers_solved H s _ _ _).2 h)⟩

end Verity.Constructions.Pouw
