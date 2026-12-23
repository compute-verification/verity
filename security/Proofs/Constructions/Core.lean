import Mathlib.Data.Nat.Notation
import CoreProtocol.Protocol
import security.Proofs.Protocols.Composition
import verity.protocols.accounting.Attestation

/-!
# A deployed check inside Core's period

The one place that reads Core's rounds. `AcceptedRun` is a run of `Rounds.period` whose verdict is accept. A deployed check
sits in it at one of two positions, and each has one lemma, of which every construction's `sound_of_run` is an instance:

* `AcceptedRun.policy`: the policy's verdict, on the declaration;
* `AcceptedRun.report`: an accounting child that reads one party's report against the declaration (`Rounds.network`, whose
  shape nothing ties to a network).

Both say the same: the run's own history holds the messages the check accepted.

**For Core.** `placed_of_mem` belongs beside `Rounds.Projects`, the two lemmas beside `Rounds.Layout.accepted`, and
`Rounds.network` under a name that says what it is, a report checked against the declaration. `Rounds.Layout.accepted` could
also return `p ≠ v`, which it derives (`AcceptedRun.other`).
-/

set_option autoImplicit false

namespace Verity.Constructions.Core

open Rounds

/-- A compiled check's outcome is accept, as the bit a round of the period sends. -/
def accepted {Public Profile : Type} : _root_.Core.Outcome Public Profile → Bool
  | .accept .. => true
  | _ => false

theorem accepted_iff {Public Profile : Type} {o : _root_.Core.Outcome Public Profile} :
    accepted o = true ↔ ∃ out prof, o = .accept out prof := by
  cases o <;> simp [accepted]

variable {I : Inputs} {p v : Party} {onDeclaration : Message → Bool} {accounting : List (Graph I 1)}

/-- An accepted run of Core's period: the graph `g` lowered from a period with this policy and these accounting children,
and a prover `P` whose run `t` the verifier `v` accepted. -/
structure AcceptedRun (I : Inputs) (p v : Party) (onDeclaration : Message → Bool) (accounting : List (Graph I 1)) where
  {n : ℕ}
  {Op : ℕ → Type}
  {g : Protocol I}
  {decl : Graph I 0}
  {proof : Graph I 1}
  built : (period v decl onDeclaration proof accounting).bind lower = .ok g
  eval : ∀ {k}, Op k → Bits k → Bool
  P : Program Op n
  t : Properties.RunInputs I n
  yes : (Properties.observe eval g p v 0 P t).verdict = some true

namespace AcceptedRun

/-- `m` is the run's history, and `d` the declaration in it that every check of the period received. -/
def Declared (run : AcceptedRun I p v onDeclaration accounting) (m : History) (d : Message) : Prop :=
  Program.play run.g p run.t.input run.t.reply = .ok m ∧
    ∃ l : Layout run.g v run.decl (policyCheck v onDeclaration :: run.proof :: accounting), m[l.d]?.join = some d

/-- `r` is the history's message at round `i`, one of `sender`'s. -/
def SentBy (run : AcceptedRun I p v onDeclaration accounting) (sender : Party) (m : History) (i : ℕ) (r : Message) : Prop :=
  (run.g[i]?).map Round.party = some sender ∧ m[i]?.join = some r

/-- **The policy position.** A check of the declaration, read by `read`, accepted what the run declared. -/
theorem policy {X : Type} {read : Message → Option X} {accepts : X → Bool}
    (run : AcceptedRun I p v (fun d => (read d).any accepts) accounting) :
    ∃ m d x, run.Declared m d ∧ read d = some x ∧ accepts x = true := by
  obtain ⟨l⟩ := period_layout run.built
  obtain ⟨m, d, ran, hd, ok, -⟩ := l.accepted run.eval run.P run.t run.yes
  obtain ⟨x, hx, ok⟩ := (Option.any_eq_true _ _).1 ok
  exact ⟨m, d, x, ⟨ran, l, hd⟩, hx, ok⟩

/-- Only the verifier decides, and a prover is not its own verifier. -/
theorem other (run : AcceptedRun I p v onDeclaration accounting) : v ≠ p := by
  obtain ⟨_, _, selected, -⟩ := Properties.positive run.eval run.P run.t run.yes
  intro same
  simp [Properties.decision, same, guard] at selected
  cases selected

/-- A child of the period has its rounds in the period's schedule, reading only the declaration. -/
theorem placed_of_mem {X : Type} {g : Protocol I} {env : X → ℕ} {ids : List ℕ} {child : Dataflow (Action I) X Unit} :
    ∀ {gs : List (Dataflow (Action I) X Unit)} {rs : List Projection}, Projects g env ids gs rs → child ∈ gs →
      ∃ r ∈ rs, Placed g child env r.positions (fun _ => r.result) []
  | [], _, _, mem => nomatch mem
  | _ :: _, [], h, _ => h.elim
  | _ :: _, r :: _, h, mem => by
    rcases List.mem_cons.mp mem with rfl | mem
    · exact ⟨r, List.mem_cons_self, h.2.1⟩
    · obtain ⟨r', hr, at_⟩ := placed_of_mem h.2.2 mem
      exact ⟨r', List.mem_cons_of_mem _ hr, at_⟩

/-- **The accounting position.** Where a child of the period has `sender` report and tests the report, read by `read`, against
the statement `select` reads in the declaration, the test accepted a declaration and a report of the run's own history, the
report at a round of `sender`'s. -/
theorem report {X S E : Type} {sender : Party} {input : I sender X} {observe : X → Message} {select : Message → Option S}
    {read : Message → Option E} {accepts : S → E → Bool} (run : AcceptedRun I p v onDeclaration accounting)
    (mem : network sender v input observe select (fun s r => (read r).any (accepts s)) ∈ accounting) :
    ∃ m d s i r e, run.Declared m d ∧ select d = some s ∧ run.SentBy sender m i r ∧ read r = some e ∧
      accepts s e = true := by
  obtain ⟨l⟩ := period_layout run.built
  obtain ⟨m, d, ran, hd, -, every⟩ := l.accepted run.eval run.P run.t run.yes
  obtain ⟨q, hq, at_⟩ := placed_of_mem l.projected (List.mem_cons_of_mem _ (List.mem_cons_of_mem _ mem))
  obtain ⟨i, _, _, sent, rest⟩ := Placed.step.mp at_
  obtain ⟨j, _, _, test, done⟩ := Placed.step.mp rest
  obtain rfl : j = q.result := congrFun (Placed.ret.mp done).1 ()
  obtain ⟨_, sent⟩ := Protocol.at_unmark sent
  obtain ⟨_, wire⟩ := Protocol.at_unmark test
  obtain ⟨xs, args, ok⟩ := Properties.answered run.t ran wire run.other (every q hq)
  change [l.d, i].mapM (fun k => m[k]?.join) = some xs at args
  cases here : m[i]?.join with
  | none => simp [List.mapM_cons, hd, here] at args
  | some r =>
    simp only [List.mapM_cons, List.mapM_nil, hd, here, Option.pure_def, Option.bind_eq_bind, Option.bind_some,
      Option.some.injEq] at args
    subst args
    change some [(select d).any fun s => (read r).any (accepts s)] = some [true] at ok
    obtain ⟨s, hs, ok⟩ := (Option.any_eq_true _ _).1 (List.cons.inj (Option.some.inj ok)).1
    obtain ⟨e, he, ok⟩ := (Option.any_eq_true _ _).1 ok
    exact ⟨m, d, s, i, r, e, ⟨ran, l, hd⟩, hs, ⟨by rw [sent]; rfl, here⟩, he, ok⟩

end AcceptedRun

end Verity.Constructions.Core
