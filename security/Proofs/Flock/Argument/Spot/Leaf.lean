import Proofs.Flock.Argument.Spot.Argued
import constructions.Spot.Circuit

/-!
# Flock as the base argument of SPOT, for any sequence of stages: the count

`Spot.sound_circuit` (`experimental/constructions/Spot/Circuit.lean`) takes whatever a base argument's extractor
returns (`Spot.Extracted`) and leaves the runs accepted with no witness extracted (`lost`) to the caller. This module
is that caller for Flock. Nothing here names a number of stages.

* `Argued.extractor`: Flock's extractor at one statement, with its bound over that statement's coins and seed.
* `Statements`: how a block selected by a sequence of challenges is a Flock statement.
* `Statements.extracted`: the `Spot.Extracted` of Flock's extractor against the session provers `σ`.
* `Leaves`: ONE execution. An accepted run holds, for each selected block, an accepted run of Flock against that
  block's session prover, and that prover reads none of the block's own coins.
* `leaf_count`: COUNT over the coins and seeds of every statement, at one block of one sequence of challenges.
* `spot_flock_count`: COUNT. `Spot.sound_circuit` with `lost` at most Flock's knowledge count summed over the selected
  blocks of every sequence of challenges.
-/

set_option autoImplicit false

namespace FlockArgument

open Verity Verity.Flock.Argument Verity.Security FlockSoundness FlockSoundness.Model
open Rounds (Message History)

/-- **Flock's extractor at one statement**, of exactly `reruns` reruns. -/
noncomputable def Argued.extractor (I : Argued) (reruns : ℕ) (positive : 1 ≤ reruns) :
    (Fin reruns → Live I.setting) →
      Extractor (Live I.setting) (Except String History) (I.table.statement I.ports).Witness :=
  Classical.choose (I.sound (fun w => (I.table.statement I.ports).Holds Op.eval w) id (fun _ h => h) reruns positive) ()

/-- **Flock's knowledge count at one statement, as a probability.** Over the statement's live coins and the seed, the
run of any prover is accepted while the extractor returns no witness that holds with probability at most Flock's
knowledge error at that prover. -/
theorem Argued.extractor_sound (I : Argued) (reruns : ℕ) (positive : 1 ≤ reruns) (P : Rounds.Reply Ask) :
    Claims.Pr (fun r : Live I.setting × (Fin reruns → Live I.setting) =>
      Accepted I.setting (runAtWith I.ops I.setting I.first P r.1) ∧
        ¬∃ w', (I.extractor reruns positive r.2).extract (fun c => runAtWith I.ops I.setting I.first P c) = some w' ∧
          (I.table.statement I.ports).Holds Op.eval w') ≤ I.bound reruns P :=
  (Classical.choose_spec
    (I.sound (fun w => (I.table.statement I.ports).Holds Op.eval w) id (fun _ h => h) reruns positive)).2 P ()

namespace Spot

variable {Q B C Blind : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'}

/-- **How a selected block is a Flock statement.** After the challenges `cs`, the block `b` is proved by the instance
at `key cs b`; its statement about the circuit has the ports `ports cs b`, a function of the challenges; and a witness
of the instance's table statement that holds gives, where `witness` reads it, one of the block's statement that
holds. `Total` says it is read at every selected block. -/
structure Statements (F : Q → Argued) (K : Constructions.Spot.Blocks D B) (commit : Commitment Blind width)
    (eval : ∀ {n}, Op' n → Bits n → Bool) (C : Type) where
  key : List C → B → Q
  ports : List C → B → Ports D.Gate width
  witness : ∀ cs b, ((F (key cs b)).table.statement (F (key cs b)).ports).Witness →
    Option (⟨K.gates b, ports cs b⟩ : CircuitStatement D commit).Witness
  holds : ∀ cs b w a, ((F (key cs b)).table.statement (F (key cs b)).ports).Holds Op.eval w →
    witness cs b w = some a → CircuitStatement.Holds _ eval a

variable {F : Q → Argued} {K : Constructions.Spot.Blocks D B} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}

open Classical in
/-- **What Flock's extractor returns on each run, for each block**: the witness it extracts from the block's session
prover on the seed of the block's statement, where it holds. The session prover `σ cs b ω` may read the challenges
and the coins of every statement. -/
noncomputable def Statements.extracted (S : Statements F K commit eval C)
    (σ : List C → B → Argued.Coins F → Rounds.Reply Ask) (reruns : ℕ) (positive : 1 ≤ reruns) :
    Constructions.Spot.Extracted (Argued.Coins F × Argued.Seed F reruns) K commit eval C where
  ports := S.ports
  witness u b :=
    (((F (S.key u.1 b)).extractor reruns positive (u.2.2 (S.key u.1 b))).extract fun c =>
      runAtWith (F (S.key u.1 b)).ops (F (S.key u.1 b)).setting (F (S.key u.1 b)).first (σ u.1 b u.2.1) c).bind
      fun w => if ((F (S.key u.1 b)).table.statement (F (S.key u.1 b)).ports).Holds Op.eval w then
        S.witness u.1 b w else none
  holds u b a found := by
    obtain ⟨w, -, hw⟩ := Option.bind_eq_some_iff.mp found
    split at hw
    · next ok => exact S.holds u.1 b w a ok hw
    · cases hw

/-- At every selected block of every sequence of challenges, a witness of the instance's table statement that holds
is read as a witness of the block's statement. -/
def Statements.Total (S : Statements F K commit eval C) (d : Constructions.Spot.Design C B) (coins : List (List C)) :
    Prop :=
  ∀ cs ∈ Constructions.Spot.runs coins, ∀ sel, d.selected cs = some sel → ∀ b ∈ sel, ∀ w,
    ((F (S.key cs b)).table.statement (F (S.key cs b)).ports).Holds Op.eval w → (S.witness cs b w).isSome = true

open Classical in
/-- **ONE execution: what an accepted run holds.** For every sequence of challenges and all coins and seeds, an
accepted run selects blocks, and for each selected block Core's run of Flock at the block's instance, against the
block's session prover and on that instance's coins, is accepted. The session prover of a block reads none of the
coins of the block's own statement: it is fixed by what is drawn before the block's session. -/
structure Leaves (d : Constructions.Spot.Design C B) (S : Statements F K commit eval C) (coins : List (List C))
    (σ : List C → B → Argued.Coins F → Rounds.Reply Ask) {reruns : ℕ}
    (accepted : List C × (Argued.Coins F × Argued.Seed F reruns) → Prop) : Prop where
  blind : ∀ cs ∈ Constructions.Spot.runs coins, ∀ sel, d.selected cs = some sel → ∀ b ∈ sel, ∀ ω r,
    σ cs b (Function.update ω (S.key cs b) r) = σ cs b ω
  run : ∀ cs ∈ Constructions.Spot.runs coins, ∀ t, accepted (cs, t) → ∃ sel, d.selected cs = some sel ∧ ∀ b ∈ sel,
    Accepted (F (S.key cs b)).setting (Argued.run F (σ cs b t.1) t.1 (S.key cs b))

/-- At the block `b` after the challenges `cs`, on the coins and seeds `t`: Flock accepts the block's session
prover and no witness is extracted. -/
def Statements.Fails (S : Statements F K commit eval C) (σ : List C → B → Argued.Coins F → Rounds.Reply Ask)
    (reruns : ℕ) (positive : 1 ≤ reruns) (cs : List C) (b : B) (t : Argued.Coins F × Argued.Seed F reruns) : Prop :=
  Accepted (F (S.key cs b)).setting (Argued.run F (σ cs b t.1) t.1 (S.key cs b)) ∧
    (S.extracted σ reruns positive).witness (cs, t) b = none

open Classical in
/-- **Flock's knowledge count at one block of one sequence of challenges.** COUNT over the coins and seeds of every
statement, each point once. If the block's session prover reads none of the coins of the block's statement, and `e`
bounds Flock's knowledge error there over every such prover, the points at which Flock accepts and no witness is
extracted are at most `⌊e · |Ω|⌋`. -/
theorem leaf_count [Fintype Q] (S : Statements F K commit eval C)
    (σ : List C → B → Argued.Coins F → Rounds.Reply Ask) (reruns : ℕ) (positive : 1 ≤ reruns) (cs : List C) (b : B)
    (blind : ∀ ω r, σ cs b (Function.update ω (S.key cs b) r) = σ cs b ω)
    (total : ∀ w, ((F (S.key cs b)).table.statement (F (S.key cs b)).ports).Holds Op.eval w →
      (S.witness cs b w).isSome = true) (e : ℝ)
    (knows : ∀ ω, (F (S.key cs b)).bound reruns (σ cs b ω) ≤ e) :
    hits (trials (id : Argued.Coins F × Argued.Seed F reruns → _)) (S.Fails σ reruns positive cs b) ≤
      ⌊e * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊ := by
  refine hits_le_of_pr id _ (Pr_le_of_update (Co := fun q => Live (F q).setting)
    (Sd := fun q => Fin reruns → Live (F q).setting) (S.key cs b) _ fun c₀ s₀ => ?_)
  refine le_trans (le_of_eq ?_) (le_trans ((F (S.key cs b)).extractor_sound reruns positive (σ cs b c₀)) (knows c₀))
  congr 1
  funext r
  simp only [id, Statements.Fails, Statements.extracted, Argued.run, blind, Function.update_self]
  refine propext (and_congr Iff.rfl ?_)
  constructor
  · intro gone ⟨w, found, ok⟩
    rw [found] at gone
    have unread : S.witness cs b w = none := by simpa [ok] using gone
    have read := total w ok
    rw [unread] at read
    cases read
  · intro none
    cases found : ((F (S.key cs b)).extractor reruns positive r.2).extract fun c =>
        runAtWith (F (S.key cs b)).ops (F (S.key cs b)).setting (F (S.key cs b)).first (σ cs b c₀) c with
    | none => rfl
    | some w =>
      by_cases ok : ((F (S.key cs b)).table.statement (F (S.key cs b)).ports).Holds Op.eval w
      · exact absurd ⟨w, found, ok⟩ none
      · simp [ok]

variable {d : Constructions.Spot.Design C B} {coins : List (List C)}

open Classical in
/-- **The runs accepted with no witness extracted.** COUNT over every sequence of challenges under the coins and the
extractor's seed of every statement, each point once. If `accepted` has `Leaves` and `e cs b` bounds Flock's
knowledge error at the block's instance over every session prover, the runs accepted with no witness extracted are
at most `⌊e · |Ω|⌋` summed over the selected blocks of every sequence of challenges. -/
theorem lost_count [Fintype Q] (S : Statements F K commit eval C)
    (σ : List C → B → Argued.Coins F → Rounds.Reply Ask) (reruns : ℕ) (positive : 1 ≤ reruns)
    (accepted : List C × (Argued.Coins F × Argued.Seed F reruns) → Prop)
    (leaves : Leaves d S coins σ accepted) (total : S.Total d coins)
    (e : List C → B → ℝ) (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns (σ cs b ω) ≤ e cs b) :
    hits (Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _)))
        (fun u => accepted u ∧ (S.extracted σ reruns positive).lost d u) ≤
      ((Constructions.Spot.runs coins).map fun cs => (((d.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum := by
  have rows := hits.rows (Constructions.Spot.runs coins) (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    (fun u => accepted u ∧ (S.extracted σ reruns positive).lost d u)
  refine Nat.le_trans (Nat.le_of_eq rows) (sum_le _ fun cs mem => ?_)
  cases sel : d.selected cs with
  | none =>
    refine Nat.le_trans (Nat.le_of_eq (hits.zero _ fun t _ yes => ?_)) (Nat.zero_le _)
    obtain ⟨s, found, -⟩ := leaves.run cs mem t yes.1
    rw [sel] at found
    cases found
  | some s =>
    have each : ∀ b ∈ s, hits (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
        (S.Fails σ reruns positive cs b) ≤ ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊ :=
      fun b hb => leaf_count S σ reruns positive cs b (leaves.blind cs mem s sel b hb) (total cs mem s sel b hb) (e cs b)
        (knows cs b)
    refine Nat.le_trans (hits.mono_mem _ fun t _ yes => ?_) (hits.union _ s _ _ each)
    obtain ⟨s', found, runs'⟩ := leaves.run cs mem t yes.1
    obtain rfl : s = s' := Option.some.inj (sel.symm.trans found)
    obtain ⟨b, hb, none⟩ := yes.2 s sel
    exact ⟨b, hb, runs' b hb, none⟩

variable {harmful : (B → Prop) → Prop} {n : ℕ} {table : List C → List (Entry D.Gate width)}
  {ref : List C → List (List C) → Entry D.Gate width → Option (List Bool)}

open Classical in
/-- **SPOT over Flock for any sequence of stages: the COUNT, from what an accepted run holds.** The experiment is
every sequence of challenges under the coins and the extractor's seed of every statement, each point once. `accepted`
is any event with `Leaves`: an accepted run holds an accepted run of Flock for each selected block, against a session
prover fixed before that block's coins. `e cs b` bounds Flock's knowledge error at the block's instance over every
such session prover. Then the three conclusions of `Spot.sound_circuit` hold of what Flock's extractor returns, and
the runs accepted with no witness extracted (`lost`) are at most `⌊e · |Ω|⌋` summed over the selected blocks of every
sequence of challenges. No binding of a commitment is assumed, and the prover is whatever `accepted` and `σ` read. -/
theorem spot_flock_count [Fintype Q] (coverage : Constructions.Spot.Coverage d K.kid coins harmful n)
    (refined : Constructions.Spot.Refined d K coins.length) (S : Statements F K commit eval C)
    (σ : List C → B → Argued.Coins F → Rounds.Reply Ask) (reruns : ℕ) (positive : 1 ≤ reruns)
    (T : Constructions.Spot.Tables d K (S.extracted σ reruns positive) table coins)
    (ported : Constructions.Spot.Ported d K (S.extracted σ reruns positive) coins)
    (few : Constructions.Spot.Few table ((S.extracted σ reruns positive).value d) (trials id) ref coins)
    (accepted : List C × (Argued.Coins F × Argued.Seed F reruns) → Prop)
    (leaves : Leaves d S coins σ accepted) (total : S.Total d coins)
    (e : List C → B → ℝ) (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns (σ cs b ω) ≤ e cs b) :
    let x := S.extracted σ reruns positive
    let runs := Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let β := hits runs (Constructions.Spot.Strays table (x.value d) ref coins [])
    let lost := hits runs fun u => accepted u ∧ x.lost d u
    let twofold := hits runs (x.twofold d table)
    β * β ≤ (Constructions.Spot.slots table coins []).length *
        ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value d) (trials id))).sum ∧
      hits runs (fun u => accepted u ∧ Constructions.Spot.Unexplained d K x table ref coins u.1) ≤ lost + twofold + β ∧
      (¬harmful (Constructions.Spot.bad table ref coins K eval []) ∨
        hits runs accepted ≤ n * (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length +
          lost + twofold + β) ∧
      lost ≤ ((Constructions.Spot.runs coins).map fun cs => (((d.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  have sound := Constructions.Spot.sound_circuit coverage refined T ported (trials id) few accepted
  ⟨sound.1, sound.2.1, sound.2.2, lost_count S σ reruns positive accepted leaves total e knows⟩

end Spot

end FlockArgument
