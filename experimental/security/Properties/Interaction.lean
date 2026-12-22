import verity.runtime.Runtime

/-! Run Core's rounds against a deviating party. A deviation is another
    protocol: `deviate` replaces one party's rounds and keeps every other
    round, so Core's runtime, with its validity check, is the only
    execution model. A party observes its own view (`known`), never the
    whole history. -/
set_option autoImplicit false
namespace Rounds

/-- A deviating party's behaviour. At its round i it receives, in order,
    every message the other parties have released to it, and it recomputes
    its own earlier messages. A missing message skips the round, as it
    does for honest rounds. Its randomness and data are fixed inside the
    strategy, so an experiment that counts over them indexes strategies. -/
abbrev Strategy := Nat → List Message → Option Message

/-- The answer to every request on one trial: coins, retained data and
    measurements alike. -/
abbrev Answers (I : Inputs) := ∀ {p : Party} {α : Type}, I p α → Option α

/-- A model of computation fixed before the adversary. The adversary
    picks one program. The model, not the adversary, says what that
    program sends at each oracle and what it uses on each trial. -/
structure Model (Oracle Trial Usage : Type) where
  Program : Type
  strategy : Program → Oracle → Strategy
  usage : Program → Trial → Usage

variable {I : Inputs}

namespace Protocol

/-- The other parties' messages released to p by its round i. -/
def received (g : Protocol I) (p : Party) (i : Nat) : List Nat :=
  (g.known p i).filter fun j => g[j]?.all (·.party != p)

/-- Replace p's rounds by the strategy. Indices, output labels and every
    other party's rounds are unchanged. -/
def deviate (g : Protocol I) (p : Party) (A : Strategy) : Protocol I :=
  g.zipIdx.map fun (r,i) =>
    if r.party == p then ⟨p, g.received p i, .none, fun _ xs => A i xs, r.output⟩ else r

/-- One trial with every request answered. A protocol Core rejects has
    no history. -/
def trial (g : Protocol I) (answer : Answers I) : Option History :=
  (g.run (m := Except String) fun r => pure (answer r)).toOption

/-- What q observes in a run: the messages released to it, in order. -/
def view (g : Protocol I) (q : Party) (h : History) : List (Option Message) :=
  (g.known q g.length).map fun i => h[i]?.join

/-- v accepts: it labelled at least one verdict, and each verdict is one. -/
def accepts (g : Protocol I) (v : Party) (h : History) : Prop :=
  let verdicts := g.outputs.filter fun i => g[i]?.any (·.party == v)
  verdicts ≠ [] ∧ ∀ i ∈ verdicts, h[i]?.join = some [true]

/-- p plays A against everyone else's rounds, and v accepts. -/
def Accepted (g : Protocol I) (p v : Party) (A : Strategy) (answer : Answers I) : Prop :=
  ∃ h, (g.deviate p A).trial answer = some h ∧ g.accepts v h

/-- A strategy implements p's rounds on a trial if playing it changes
    nothing in the history. -/
def Implements (g : Protocol I) (p : Party) (A : Strategy) (answer : Answers I) : Prop :=
  (g.deviate p A).trial answer = g.trial answer

/-- In a valid protocol, p knows by round i only messages before i. -/
theorem known_lt {g : Protocol I} (valid : g.valid = true) {p : Party} {i j : Nat}
    (h : j ∈ g.known p i) : j < i := by
  simp only [known, project, List.mem_eraseDups, List.mem_flatMap, List.mem_filter] at h
  obtain ⟨⟨r,k⟩, ⟨mem, _⟩, hj⟩ := h
  have deps : ∀ d ∈ r.dependencies, d < k := by
    simpa [Protocol.valid] using List.all_eq_true.mp valid _ mem
  by_cases lt : k < i
  · simp only [lt, ite_true, List.mem_append, List.mem_singleton] at hj
    rcases hj with hj | rfl
    · exact Nat.lt_trans (deps _ hj) lt
    · exact lt
  · by_cases eq : k = i
    · subst eq; simp at hj; exact deps _ hj
    · simp [lt, eq] at hj

/-- A deviation never makes Core reject the protocol. -/
theorem deviate_valid {g : Protocol I} (valid : g.valid = true) (p : Party) (A : Strategy) :
    (g.deviate p A).valid = true := by
  unfold Protocol.valid
  apply List.all_eq_true.mpr
  rintro ⟨r', i⟩ mem
  rw [List.mem_zipIdx_iff_getElem?] at mem
  simp only [deviate, List.getElem?_map, List.getElem?_zipIdx, Option.map_map] at mem
  cases hr : g[i]? with
  | none => simp [hr] at mem
  | some r =>
    simp only [hr, Option.map_some, Function.comp, Option.some.injEq] at mem
    subst mem
    have deps := List.all_eq_true.mp valid (r,i) (List.mem_zipIdx_iff_getElem?.mpr hr)
    by_cases hp : (r.party == p) = true
    · simp only [hp, ite_true, List.all_eq_true, decide_eq_true_eq, Nat.zero_add]
      intro j hj
      exact known_lt valid (List.mem_filter.mp hj).1
    · simpa [hp] using deps
end Protocol

/-- The program plays p on a trial, and every request is answered from the
    trial and from what the model reports the program used. An attester's
    measurement of the program, such as its clock, is one of these answers,
    so it cannot be chosen apart from the program. -/
def Model.Accepted {Oracle Trial Usage : Type} (M : Model Oracle Trial Usage)
    (g : Oracle → Protocol I) (oracle : Trial → Oracle) (p v : Party)
    (answer : Trial → Usage → Answers I) (prog : M.Program) (t : Trial) : Prop :=
  (g (oracle t)).Accepted p v (M.strategy prog (oracle t)) (answer t (M.usage prog t))

end Rounds
