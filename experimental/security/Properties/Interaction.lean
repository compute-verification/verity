import security.Definitions.Finite
import verity.runtime.Runtime

/-! Run Core's rounds against a deviating party, and state experiments over
    those runs. On a trial a deviation is another protocol: `deviate`
    replaces one party's rounds and keeps every other round, so Core's
    runtime, with its validity check, is the only execution model.

    A statement keeps four things apart: the construction (a protocol at
    each oracle), the `Experiment` (which trials, with which answers), the
    hardware `Model` (what a program sends and uses) and the `Measurement`
    (which requests read that use). -/
set_option autoImplicit false
namespace Rounds
variable {I : Inputs}

/-! ## Answers by occurrence -/

/-- The answers on one trial. `supply r n` answers r when it is the n-th
    request its party reaches, counting from 0, and `none` is an
    unavailable answer. A supply that ignores n reuses its answer. -/
abbrev Supply (I : Inputs) := ∀ {p : Party} {α : Type}, I p α → Nat → Option α

/-- Requests each party has reached so far. -/
abbrev Counts := Party → Nat

def Counts.next (s : Counts) (p : Party) : Counts := fun q => if q = p then s q + 1 else s q

/-- Core's provider for a supply. Parties count separately, so what one
    party asks for never shifts another party's answers. -/
def Supply.provider (supply : Supply I) : Provider I (StateT Counts (Except String)) :=
  fun {p _} r s => .ok (supply r (s p), s.next p)

/-- What r sends on its inputs when its party has reached n requests. -/
def Round.reply (r : Round I) (supply : Supply I) (n : Nat) (xs : List Message) : Option Message :=
  match r with
  | ⟨_,_,.none,f,_⟩ => f () xs
  | ⟨_,_,.ask request,f,_⟩ => (supply request n).bind fun x => f x xs

/-! ## A deviating party -/

/-- A deviating party's behaviour: `A i xs memory` is its message at round
    i. `xs` holds the messages that round requires, in argument order.
    `memory j` is message j if the party holds it by then, and `none` if
    it is absent or not yet released to the party. The party's randomness
    and data are fixed inside the strategy, so an experiment that counts
    over them indexes strategies. -/
abbrev Strategy := Nat → List Message → (Nat → Option Message) → Option Message

namespace Protocol

/-- One trial with every request answered. A protocol Core rejects has
    no history. -/
def trial (g : Protocol I) (supply : Supply I) : Option History :=
  ((g.run supply.provider).run fun _ => 0).toOption.map (·.1)

/-- What p holds at its round i, out of the history so far. -/
def remembered (g : Protocol I) (p : Party) (i : Nat) (h : History) (j : Nat) : Option Message :=
  if j ∈ g.known p i then h[j]?.join else none

/-- One round of the deviation, given the rounds already built. The history
    is Core's run of those rounds. Like an honest round, a deviating one is
    skipped when an input it requires is absent. An absent message it only
    remembers does not stop it. -/
def replace (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I)
    (built : Protocol I) (r : Round I) (i : Nat) : Round I :=
  if r.party = p then
    let h := (built.trial supply).getD #[]
    ⟨p, r.dependencies, .none, fun _ xs => A i xs (g.remembered p i h), r.output⟩
  else r

/-- p plays A on one trial. Indices, dependencies, output labels and every
    other party's rounds are unchanged. One party deviates: replacing a
    second party's rounds the same way would leave p remembering the run
    in which that party was honest. -/
def deviate (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I) : Protocol I :=
  g.zipIdx.foldl (fun built (r,i) => built ++ [g.replace p A supply built r i]) []

/-- The history when p plays A against everyone else's rounds. -/
def played (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I) : Option History :=
  (g.deviate p A supply).trial supply

/-- What q observes in a run: the messages released to it, in order. -/
def view (g : Protocol I) (q : Party) (h : History) : List (Option Message) :=
  (g.known q g.length).map fun i => h[i]?.join

/-- v accepts: it labelled at least one verdict, and each verdict is one. -/
def accepts (g : Protocol I) (v : Party) (h : History) : Prop :=
  let verdicts := g.outputs.filter fun i => g[i]?.any (·.party == v)
  verdicts ≠ [] ∧ ∀ i ∈ verdicts, h[i]?.join = some [true]

instance (g : Protocol I) (v : Party) (h : History) : Decidable (g.accepts v h) :=
  inferInstanceAs (Decidable (_ ∧ _))

/-- p plays A against everyone else's rounds, and v accepts. A run without
    a history, or with an absent verdict, is not accepted. -/
def Accepted (g : Protocol I) (p v : Party) (A : Strategy) (supply : Supply I) : Prop :=
  ∃ h, g.played p A supply = some h ∧ g.accepts v h

instance (g : Protocol I) (p v : Party) (A : Strategy) (supply : Supply I) :
    Decidable (g.Accepted p v A supply) :=
  decidable_of_iff ((g.played p A supply).any fun h => decide (g.accepts v h)) (by
    cases e : g.played p A supply <;> simp [Accepted, e])

/-- A strategy implements p's rounds on a trial if playing it changes
    nothing in the history. -/
def Implements (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I) : Prop :=
  g.played p A supply = g.trial supply

/-- A reads only the inputs each of p's rounds requires, and sends what the
    round sends, whichever of p's requests this is. -/
def Follows (g : Protocol I) (p : Party) (A : Strategy) (supply : Supply I) : Prop :=
  ∀ i r, g[i]? = some r → r.party = p → ∀ n xs memory, A i xs memory = r.reply supply n xs

/-- p's own rounds as a strategy, for a party whose answers are retained data. -/
def honest (g : Protocol I) (supply : Supply I) : Strategy :=
  fun i xs _ => g[i]?.bind fun r => r.reply supply 0 xs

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

end Protocol

/-! ## Experiments -/

/-- A finite probability experiment: every trial exactly once, at least
    one trial, and the answers each trial gives. The answers are fixed
    before the program is chosen. -/
structure Experiment (I : Inputs) (Trial : Type) where
  trials : List Trial
  uniform : Verity.uniform trials
  answer : Trial → Supply I

/-- The event holds with probability at most ε. The denominator is every
    trial, so a run that aborts or fails still counts. -/
def Experiment.atMost {Trial : Type} (E : Experiment I Trial) (ε : Rat)
    (event : Trial → Prop) : Prop :=
  Verity.atMost E.trials ε event

/-- A model of computation fixed before the adversary. The adversary
    picks one program. The model, not the adversary, says what that
    program sends at each oracle and what it uses on each trial. -/
structure Model (Oracle Trial Usage : Type) where
  Program : Type
  strategy : Program → Oracle → Strategy
  usage : Program → Trial → Usage

/-- What attesters measure of the prover p. A `measured` request is
    answered from the model's report of the run being measured. Every other
    request keeps the experiment's answer, so coins never depend on the
    program. Neither p nor the verifier v may hold a measured request. -/
structure Measurement (I : Inputs) (p v : Party) (Trial Usage : Type) where
  measured : ∀ {q : Party} {α : Type}, I q α → Bool
  attested : ∀ {q : Party} {α : Type} (r : I q α), measured r = true → q ≠ p ∧ q ≠ v
  reading : Trial → Usage → Supply I

/-- A protocol that measures nothing. -/
def Measurement.none {p v : Party} {Trial Usage : Type} : Measurement I p v Trial Usage :=
  ⟨fun _ => false, fun _ h => Bool.noConfusion h, fun _ _ _ _ _ _ => .none⟩

section
variable {Oracle Trial Usage : Type} {p v : Party}

/-- Every answer on a trial whose program used u. -/
def Measurement.supply (S : Measurement I p v Trial Usage) (E : Experiment I Trial)
    (t : Trial) (u : Usage) : Supply I :=
  fun r n => if S.measured r then S.reading t u r n else E.answer t r n

variable (M : Model Oracle Trial Usage) (E : Experiment I Trial) (S : Measurement I p v Trial Usage)
  (oracle : Trial → Oracle) (g : Oracle → Protocol I)

/-- ⟨P,V⟩ = 1 when the program plays p on one trial. `oracle` is the part of
    the trial that the construction and the program read directly. -/
def Model.Accepted (prog : M.Program) (t : Trial) : Prop :=
  (g (oracle t)).Accepted p v (M.strategy prog (oracle t)) (S.supply E t (M.usage prog t))

instance (prog : M.Program) (t : Trial) : Decidable (M.Accepted E S oracle g prog t) :=
  inferInstanceAs (Decidable (Protocol.Accepted ..))

/-- The program implements p's rounds on every trial. -/
def Model.Implements (prog : M.Program) : Prop :=
  ∀ t ∈ E.trials, (g (oracle t)).Implements p (M.strategy prog (oracle t))
    (S.supply E t (M.usage prog t))

/-- The verdict tells programs apart: one implements p's rounds and is
    accepted on every trial, and one is rejected on some trial. A valid
    schedule gives neither. -/
def Model.Discriminates : Prop :=
  (∃ prog, M.Implements E S oracle g prog ∧ ∀ t ∈ E.trials, M.Accepted E S oracle g prog t) ∧
  ∃ prog, ∃ t ∈ E.trials, ¬M.Accepted E S oracle g prog t
end

end Rounds
