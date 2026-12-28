import Proofs.Flock.Argument.Spot.Leaf
import Proofs.Flock.Argument.Spot.Session
import Proofs.Flock.Argument.Spot.Accepted
import Proofs.Flock.Argument.Spot.Written
import constructions.Spot.Calls

/-!
# Flock as the base argument of SPOT, for any sequence of stages

`spot_flock` is the one theorem. Its statement names no number of stages.

## What is fixed before each stage's challenge

The graph is the one Core compiles from `Spot.spot witness ss select n (fun _ => moves widths turns check)`
(`experimental/constructions/Spot/Protocol.lean`): any list of stages `ss`, any `select`, Flock's session for each of
`n` requests. The declaration is fixed before the first challenge. The prover is any `Rounds.Execution.Strategy` of
that graph, a function of everything delivered to its turns. Each of its replies is fixed by the challenges before it
(`read_run`, from `reply_same`): the head's replies are `headReply`, and the session of the `j`-th request is played
by `sessionOf`, the prover replayed on the head's challenges, the coins of the requests before `j` and the session's
own earlier coins. So after each challenge the prover still chooses its later replies and its sessions.

## What acceptance establishes

A COUNT over every sequence of challenges, one from each stage's set, under the live coins and the extractor's seed
of every statement, each point once. A run is accepted when Core's `play` of the graph returns the verdict one
(`wins`). With `β` the runs that depart from a reference, `lost` the runs accepted with no witness extracted, and
`twofold` the runs whose own witnesses read one committed entry two ways:

* `β²` is at most the entries times the ordered pairs of runs that share an entry and exhibit two values for it;
* the runs accepted with a selected block unexplained are at most `lost + twofold + β`;
* either the blocks incorrect at the declaration's reference trace are not harmful, or the accepted runs are at most
  `m` for each trial and `lost + twofold + β`, `m` the design's `Spot.Coverage`;
* `lost` is at most `⌊e cs b · |Ω|⌋` summed over the selected blocks `b` of every sequence of challenges `cs`.

The error is one minus the coverage, Flock's knowledge count and the collisions, each once for all the stages.

## Hypotheses, by kind

* None on the prover, and no binding of a commitment: collisions are returned as runs (`twofold`, `β`).
* An idealized primitive or a restriction on the prover's computation: none in this statement. They enter only
  through `e`, a bound on Flock's knowledge error at a block's instance over every session prover (`knows`).
* Props left to whoever instantiates the stages: `Requests` (the requests `select` reads off the head's messages
  are one for each selected block, two selected blocks have two statements, and each request is read as its
  instance's setting, `Reads`); the `Statements` with `Total` (each selected block's instance, ports and witness
  map); `Spot.Coverage`, `Spot.Refined`, `Spot.Tables` and `Spot.Ported` of the design; `Spot.Few`, which
  `Spot.reference_few` gives at the library's reference; and `knows`.
* `spot_flock_table` (`CoreStages.lean`) discharges `Refined`, `Tables`, `Ported`, `Requests`, `Total` and `Few`
  together at Core's stages from Core's checks of a table, and `spot_flock_registered` (`Sixteen.lean`) at a
  registered table of sixteen blocks of two, at the rate 31 of 32. There the conclusion is stated in this form and
  not as Core's `Extracted.Bounded`: `Statements.extracted` is not identified with `Spot.coreExtracted` of a Core
  `Extracted`. What stays a Prop there: `Reads`, the decoders (`fixed`, `read₁`, `read₂`), and `knows`.

## The parts

* `leaves`: ONE execution. An accepted run is, for each selected block in order, an accepted run of Flock against
  that block's session prover (`Leaves`), from `session_run`, `project_spot` and `Spot.stage_calls`.
* `spot_flock_count` (`Leaf.lean`): the COUNT from `Leaves`, Flock's extractor and `Spot.sound_circuit`.

## For Core to adopt

`checkStatements` after any number of messages (`Spot.check`); `spot` taking the stages and `select`; `Design`,
`Forced` and `Coverage` for the two-level design; `mapped`, `plugged`, `wired`, `computed` and `returned` of
`SPOTExecution.lean` public, and `invoked` for `check`; `foldM_plug` and `foldM_rewire` for a monad in any universe;
beside `normalize`, the slots of a list of stages and of `check` (`reserves_stages`, `reserves_check`) and one
accepted run read turn by turn (`read_run`), which name no Flock; `Calls` as "copy `j` consumes its slice"; and an
`Extracted` built from a witness map on the selected blocks alone.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security
open Rounds.Normalize (replay Transcript Calls)

/-! ## The transcript of an accepted run -/

section Transcript

variable {I : Inputs} {p v : Party} {Wit : Type}

/-- The verifier's transcript of the stages is their turns with the head's messages. -/
theorem transcript_zip : ∀ (ss : List (Constructions.Spot.Stage I v Wit)) (ms : List Message),
    ms.length = (stageKinds ss).length → Constructions.Spot.transcript ss ms = some ((stageKinds ss).zip ms)
  | [], [], _ => rfl
  | [], _ :: _, len => absurd len (by simp [stageKinds])
  | ⟨c, none⟩ :: ss, [], len => absurd len (by simp [stageKinds])
  | ⟨c, none⟩ :: ss, x :: ms, len => by
    rw [Constructions.Spot.transcript, transcript_zip ss ms (by simpa [stageKinds] using len)]
    rfl
  | ⟨c, some r⟩ :: ss, [], len => absurd len (by simp [stageKinds])
  | ⟨c, some r⟩ :: ss, [x], len => absurd len (by simp [stageKinds])
  | ⟨c, some r⟩ :: ss, x :: t :: ms, len => by
    rw [Constructions.Spot.transcript, transcript_zip ss ms (by simpa [stageKinds] using len)]
    rfl

/-- The projection of a canonical padded transcript starts with the head's messages. -/
theorem project_head (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : Nat → Nat) (turns : List Turn)
    (check : List Message → Bool) (n : Nat) {d : Message} {xs : List Message}
    (canonical : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).canonical
      (d :: xs) = true) :
    ∃ tail, (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).project
      (d :: xs) = (stageKinds ss).zip (xs.take (stageKinds ss).length) ++ tail := by
  have len := length_spot witness ss select widths turns check n canonical
  rw [project_of_views _ (views_spot witness ss select widths turns check n), projectViews_append, List.length_map,
    projectViews_on _ _ 1 (by simp only [List.length_cons]; omega)]
  exact ⟨_, rfl⟩

theorem entries_length_of : ∀ (i : Nat) (turns : List Turn) (ms : List Message), ms.length = turns.length →
    (entries i turns ms).length = turns.length
  | _, [], [], _ => rfl
  | _, [], _ :: _, len => absurd len (by simp)
  | _, _ :: _, [], len => absurd len (by simp)
  | i, .reply :: ts, m :: ms, len => by
    rw [entries, List.length_cons, entries_length_of (i + 1) ts ms (by simpa using len), List.length_cons]
  | i, .coins _ :: ts, m :: ms, len => by
    rw [entries, List.length_cons, entries_length_of (i + 1) ts ms (by simpa using len), List.length_cons]

/-- One call of Flock's session on the entries of the copies' messages: the first copy's messages fit and pass
`check` with the request, and the rest is the remaining copies' entries. -/
theorem call_entries (widths : Nat → Nat) (turns : List Turn) (check : List Message → Bool) (ys : List Message)
    (start m : Nat) (q : Message) (rest : Transcript Ask "verifier")
    (long : ((ys.drop start).take turns.length).length = turns.length)
    (ran : (replay (moves widths turns check) (fun _ => q)).run (leafEntries turns ys start (m + 1)) =
      some (fun _ => [true], rest)) :
    Fits widths 0 turns ((ys.drop start).take turns.length) ∧
      check (q :: (ys.drop start).take turns.length) = true ∧
      rest = leafEntries turns ys (start + turns.length) m := by
  obtain ⟨ms, fits, eq, ok⟩ := (replay_moves widths turns check q _ rest).mp ran
  have split := List.append_inj (show entries 0 turns ((ys.drop start).take turns.length) ++
      leafEntries turns ys (start + turns.length) m = entries 0 turns ms ++ rest from eq)
    (by rw [entries_length_of 0 turns _ long, entries_length fits])
  have same : (ys.drop start).take turns.length = ms :=
    entries_inj (rest := []) fits long (by rw [List.append_nil]; exact split.1)
  rw [same]
  exact ⟨fits, ok, split.2.symm⟩

/-- **The calls of Flock's session on the entries of the copies' messages.** If the base argument's calls on the
requests `qs` consume the entries of the first `qs.length` copies' messages, each copy's messages fit Flock's turns
and pass `check` with that copy's request. -/
theorem calls_leaves (widths : Nat → Nat) (turns : List Turn) (check : List Message → Bool) {n : Nat}
    (ys : List Message) (start : Nat) (qs : List Message)
    (long : ∀ j, j < qs.length → ((ys.drop (start + j * turns.length)).take turns.length).length = turns.length)
    (calls : Calls (fun _ : Fin n => moves widths turns check) qs (leafEntries turns ys start qs.length))
    (j : Nat) (q : Message) (at_ : qs[j]? = some q) :
    Fits widths 0 turns ((ys.drop (start + j * turns.length)).take turns.length) ∧
      check (q :: (ys.drop (start + j * turns.length)).take turns.length) = true := by
  obtain ⟨le, t, first, -, steps⟩ := calls
  have step : ∀ (i : Nat) (hi : i < qs.length),
      t ⟨i, by omega⟩ = leafEntries turns ys (start + i * turns.length) (qs.length - i) →
      Fits widths 0 turns ((ys.drop (start + i * turns.length)).take turns.length) ∧
        check (qs[i] :: (ys.drop (start + i * turns.length)).take turns.length) = true ∧
        t ⟨i + 1, by omega⟩ = leafEntries turns ys (start + (i + 1) * turns.length) (qs.length - (i + 1)) := by
    intro i hi here
    have ran := steps ⟨i, by omega⟩
    simp only [List.getElem?_eq_getElem hi] at ran
    have at_i : t (Fin.castSucc ⟨i, by omega⟩) = leafEntries turns ys (start + i * turns.length)
        (qs.length - (i + 1) + 1) := by
      rw [show qs.length - (i + 1) + 1 = qs.length - i by omega]; exact here
    rw [at_i] at ran
    obtain ⟨fits, ok, rest⟩ := call_entries widths turns check ys _ _ _ _ (long i hi) ran
    refine ⟨fits, ok, ?_⟩
    rw [Nat.succ_mul, ← Nat.add_assoc]
    exact rest
  have all : ∀ (i : Nat) (hi : i ≤ qs.length),
      t ⟨i, by omega⟩ = leafEntries turns ys (start + i * turns.length) (qs.length - i) := by
    intro i
    induction i with
    | zero =>
      intro _
      exact first.trans (by simp)
    | succ i ih => exact fun hi => (step i (by omega) (ih (by omega))).2.2
  have lt : j < qs.length := (List.getElem?_eq_some_iff.mp at_).1
  obtain ⟨fits, ok, -⟩ := step j lt (all j (Nat.le_of_lt lt))
  obtain rfl : qs[j] = q := Option.some.inj ((List.getElem?_eq_getElem lt).symm.trans at_)
  exact ⟨fits, ok⟩

end Transcript

/-! ## What an accepted run holds -/

variable {Q B C Blind Wit : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'}
  {F : Q → Argued} {K : Constructions.Spot.Blocks D B} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}

/-- The coins of copy `j` of Flock's session after the challenges `cs`: the live coins of the statement of the
`j`-th selected block, by position. -/
noncomputable def leafCoins (S : Statements F K commit eval C) (dz : Constructions.Spot.Design C B) (cs : List C)
    (ω : Argued.Coins F) (j i : ℕ) : Option Message :=
  match ((dz.selected cs).getD [])[j]? with
  | some b => coinAt (F (S.key cs b)).setting (F (S.key cs b)).first (ω (S.key cs b)) i
  | none => none

/-- ONE run of the composed graph `g` against `τ` returns the verdict one, on the declaration `d`, the head's
challenge messages `heads` and each copy's coins `coin`. -/
def wins (g : Graph Ask 1) (d : Message) (τ : Strategy) (turns : List Turn) (heads : List Message)
    (coin : ℕ → ℕ → Option Message) : Prop :=
  ((play (τ.answers "prover" (tapeOf heads (coinTurns turns) coin) g fun _ => some d) g fun _ => some d).run
    []).1 () = some [true]

open Classical in
/-- **The session prover of a selected block**: the numbered reply the session prover (`sessionOf`) of the block's
copy is, on the coins the earlier copies hold. -/
noncomputable def leafProver (g : Graph Ask 1) (d : Message) (τ : Strategy)
    (ss : List (Constructions.Spot.Stage Ask "verifier" Wit)) (turns : List Turn) (msg : C → Message)
    (S : Statements F K commit eval C) (dz : Constructions.Spot.Design C B) (cs : List C) (b : B) (ω : Argued.Coins F) :
    Rounds.Reply Ask :=
  numbered (remembered turns (sessionOf g d τ (cs.map msg) (coinTurns turns)
    ((stageKinds ss).countP Option.isNone +
      ((dz.selected cs).getD []).findIdx (fun b' => decide (b' = b)) * replyTurns turns)
    (leafCoins S dz cs ω) (((dz.selected cs).getD []).findIdx fun b' => decide (b' = b))))

/-- **What ties the requests to the design and to Flock**, for every sequence of challenges `cs` with the head's
messages `head cs`: the requests `select` reads are one for each selected block, in order; two selected blocks have
two statements; and each request is read as the setting of its block's instance (`Reads`). -/
structure Requests (dz : Constructions.Spot.Design C B) (S : Statements F K commit eval C) (coins : List (List C))
    (select : List Message → Option (List Message)) (d : Message) (head : List C → List Message)
    (turns : List Turn) (check : List Message → Bool) : Prop where
  listed : ∀ cs ∈ Constructions.Spot.runs coins, ∀ qs, select (d :: head cs) = some qs →
    ∃ sel, dz.selected cs = some sel ∧ qs.length = sel.length
  apart : ∀ cs ∈ Constructions.Spot.runs coins, ∀ sel, dz.selected cs = some sel → ∀ (j j' : ℕ) (b b' : B),
    sel[j]? = some b → sel[j']? = some b' → S.key cs b = S.key cs b' → j = j'
  reads : ∀ cs ∈ Constructions.Spot.runs coins, ∀ qs sel, select (d :: head cs) = some qs → dz.selected cs = some sel →
    ∀ (j : ℕ) (q : Message) (b : B), qs[j]? = some q → sel[j]? = some b →
      Reads (F (S.key cs b)).ops (F (S.key cs b)).setting turns check q

open Classical in
theorem findIdx_at {sel : List B} {j : ℕ} {b : B} (at_ : sel[j]? = some b)
    (apart : ∀ j' b', sel[j']? = some b' → b' = b → j' = j) :
    sel.findIdx (fun b' => decide (b' = b)) = j := by
  have lt := (List.getElem?_eq_some_iff.mp at_).1
  have found : sel.findIdx (fun b' => decide (b' = b)) < sel.length :=
    List.findIdx_lt_length_of_exists ⟨b, List.mem_of_getElem? at_, by simp⟩
  have is_ := List.findIdx_getElem (w := found)
  exact apart _ _ (List.getElem?_eq_getElem found) (of_decide_eq_true is_)

open Classical in
/-- **ONE execution: what an accepted run of SPOT over Flock holds, for any prover of the composed graph and any
sequence of stages.** `τ` is any prover of the graph Core compiles from `Spot.spot` with `moves` for each of `n`
requests. With `Requests`, the event that Core's run of that graph against `τ` returns the verdict one has `Leaves`:
it selects blocks, for each of them Core's run of Flock at the block's instance against the block's session prover
(`leafProver`) is accepted, and that session prover reads none of the coins of the block's statement. -/
theorem leaves (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : C → Message) {dz : Constructions.Spot.Design C B} {coins : List (List C)}
    (full : coins.length = ss.length) (S : Statements F K commit eval C)
    (requests : Requests dz S coins select d (fun cs => headMessages (stageKinds ss)
      (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg)) 0 0) turns check) (reruns : ℕ) :
    Leaves dz S coins (leafProver g d τ ss turns msg S dz) (reruns := reruns)
      fun u => wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1) := by
  constructor
  · intro cs mem sel selected b hb ω r
    obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem hb
    have at_ : sel[j]? = some sel[j] := List.getElem?_eq_getElem lt
    unfold leafProver
    rw [selected, Option.getD_some, findIdx_at at_ fun j' b' at' same =>
      requests.apart cs mem sel selected j' j b' sel[j] at' at_ (by rw [same])]
    refine congrArg (fun σ => numbered (remembered turns σ)) (sessionOf_congr _ _ _ _ _ _ j fun j' i less => ?_)
    unfold leafCoins
    rw [selected, Option.getD_some]
    cases at' : sel[j']? with
    | none => rfl
    | some b' =>
      have ne : S.key cs b' ≠ S.key cs sel[j] := fun same =>
        Nat.lt_irrefl j (requests.apart cs mem sel selected j' j b' sel[j] at' at_ same ▸ less)
      show coinAt _ _ (Function.update ω (S.key cs sel[j]) r (S.key cs b')) i = _
      rw [Function.update_of_ne ne]
  · intro cs mem t yes
    obtain ⟨xs, canonical, decided, head, leaf⟩ := session_run witness ss select widths turns check n prepared τ d
      (cs.map msg) (by rw [List.length_map, Constructions.Spot.length_of_runs mem, full]) (leafCoins S dz cs t.1) yes
    have done := Normalize.erase _ _ canonical decided
    rw [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
      funext i; rw [Subsingleton.elim i 0]; rfl] at done
    have len := length_spot witness ss select widths turns check n canonical
    obtain ⟨tail, shape⟩ := project_head witness ss select widths turns check n canonical
    rw [shape] at done
    obtain ⟨qs, asked, calls⟩ := Constructions.Spot.stage_calls witness ss select
      (fun _ : Fin n => moves widths turns check) d (xs.take (stageKinds ss).length) _ tail
      (transcript_zip ss _ (by rw [List.length_take, len]; omega)) done
    have fits : qs.length ≤ n := calls.1
    have tail_eq : tail = leafEntries turns (d :: xs) (1 + (stageKinds ss).length) qs.length :=
      List.append_cancel_left (shape.symm.trans
        (project_spot witness ss select widths turns check n canonical asked fits))
    rw [tail_eq] at calls
    rw [head] at asked
    obtain ⟨sel, selected, same⟩ := requests.listed cs mem qs asked
    refine ⟨sel, selected, fun b hb => ?_⟩
    obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem hb
    have at_ : sel[j]? = some sel[j] := List.getElem?_eq_getElem lt
    have ltq : j < qs.length := by omega
    have slice : ∀ j', ((d :: xs).drop (1 + (stageKinds ss).length + j' * turns.length)).take turns.length =
        (xs.drop ((stageKinds ss).length + j' * turns.length)).take turns.length := fun j' => by
      rw [Nat.add_assoc, Nat.add_comm 1, List.drop_succ_cons]
    obtain ⟨fitsj, okj⟩ := calls_leaves widths turns check (d :: xs) _ qs
      (fun j' hj' => by rw [slice]; exact (leaf j' (by omega)).1) calls j qs[j] (List.getElem?_eq_getElem ltq)
    rw [slice] at fitsj okj
    obtain ⟨turns_eq, decides⟩ := requests.reads cs mem qs sel asked selected j qs[j] sel[j]
      (List.getElem?_eq_getElem ltq) at_
    obtain ⟨mlen, each⟩ := leaf j (by omega)
    have coin : leafCoins S dz cs t.1 j = coinAt (F (S.key cs sel[j])).setting (F (S.key cs sel[j])).first
        (t.1 (S.key cs sel[j])) := by
      funext i
      unfold leafCoins
      rw [selected, Option.getD_some, at_]
    rw [coin] at each
    show Accepted _ (runAtWith _ _ _ (leafProver g d τ ss turns msg S dz cs sel[j] t.1) _)
    unfold leafProver
    rw [selected, Option.getD_some, findIdx_at at_ fun j' b' at' same =>
      requests.apart cs mem sel selected j' j b' sel[j] at' at_ (by rw [same])]
    subst turns_eq
    have heard_eq := session_heard (F (S.key cs sel[j])).ops (F (S.key cs sel[j])).setting
      (F (S.key cs sel[j])).first _ (t.1 (S.key cs sel[j])) _ mlen each
    exact accepted_of_replay _ _ widths check _ _ _ qs[j] decides (rest := [])
      (by rw [heard_eq]; exact (replay_moves widths _ check qs[j] _ []).mpr ⟨_, fitsj, by simp, okj⟩)

/-! ## The count -/

variable {dz : Constructions.Spot.Design C B} {coins : List (List C)} {harmful : (B → Prop) → Prop} {m : ℕ}
  {table : List C → List (Verity.Security.Entry D.Gate width)}
  {ref : List C → List (List C) → Verity.Security.Entry D.Gate width → Option (List Bool)}

open Classical in
/-- **SPOT over Flock, for any sequence of stages: a COUNT against any prover of the composed graph.**

The graph is the one Core compiles from `Spot.spot witness ss select n (fun _ => moves widths turns check)`: any
stages `ss`, any `select`, Flock's session for each of `n` requests. The prover `τ` is any function of everything
delivered to its turns of the whole composed run. The experiment is every sequence of challenges, one from each
stage's set, under the live coins and the extractor's seed of every statement, each point once. A run is accepted
when Core's run of the graph against `τ` returns the verdict one, on the challenges written as the messages `msg` and
each copy's session reading the coins of its block's statement.

Given a design with `Spot.Coverage` `m` whose selected blocks refine (`Spot.Refined`), `Requests` and `Total`, the three
conclusions of `Spot.sound_circuit` hold of what Flock's extractor returns: with `β` the runs that depart from a
reference, `β²` is at most the entries times the pairs of runs that share an entry and exhibit two values for it;
the runs accepted with a selected block unexplained are at most `lost + twofold + β`; and either the blocks incorrect
at the declaration's reference trace are not harmful, or the accepted runs are at most `m` for each trial and
`lost + twofold + β`. And `lost`, the runs accepted with no witness extracted, is at most `⌊e cs b · |Ω|⌋` summed
over the selected blocks `b` of every sequence of challenges `cs`, where `e cs b` bounds Flock's knowledge error at
the block's instance over every session prover `τ` can be there: `τ` replayed on the head's challenges, the coins of
the earlier copies and the session's own earlier coins.

Error terms, each once for all the stages: `m` per trial (one minus the design's coverage), Flock's knowledge count
(`lost`), and the collisions (`twofold` and `β`), which the theorem returns as runs. No binding of a commitment is
assumed. -/
theorem spot_flock [Fintype Q] (coverage : Constructions.Spot.Coverage dz K.kid coins harmful m)
    (refined : Constructions.Spot.Refined dz K coins.length)
    (witness : Ask "prover" Wit) (ss : List (Constructions.Spot.Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : C → Message) (full : coins.length = ss.length)
    (S : Statements F K commit eval C) (total : S.Total dz coins)
    (requests : Requests dz S coins select d (fun cs => headMessages (stageKinds ss)
      (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg)) 0 0) turns check)
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (T : Constructions.Spot.Tables dz K (S.extracted (leafProver g d τ ss turns msg S dz) reruns positive) table coins)
    (ported : Constructions.Spot.Ported dz K (S.extracted (leafProver g d τ ss turns msg S dz) reruns positive) coins)
    (few : Constructions.Spot.Few table ((S.extracted (leafProver g d τ ss turns msg S dz) reruns positive).value dz)
      (trials id) ref coins)
    (e : List C → B → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns (leafProver g d τ ss turns msg S dz cs b ω) ≤ e cs b) :
    let x := S.extracted (leafProver g d τ ss turns msg S dz) reruns positive
    let accepted := fun u : List C × (Argued.Coins F × Argued.Seed F reruns) =>
      wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1)
    let runs := Constructions.Spot.joint coins (trials (id : Argued.Coins F × Argued.Seed F reruns → _))
    let β := hits runs (Constructions.Spot.Strays table (x.value dz) ref coins [])
    let lost := hits runs fun u => accepted u ∧ x.lost dz u
    let twofold := hits runs (x.twofold dz table)
    β * β ≤ (Constructions.Spot.slots table coins []).length *
        ((Constructions.Spot.slots table coins []).map (Constructions.Spot.colliding (x.value dz) (trials id))).sum ∧
      hits runs (fun u => accepted u ∧ Constructions.Spot.Unexplained dz K x table ref coins u.1) ≤ lost + twofold + β ∧
      (¬harmful (Constructions.Spot.bad table ref coins K eval []) ∨
        hits runs accepted ≤ m * (trials (id : Argued.Coins F × Argued.Seed F reruns → _)).length +
          lost + twofold + β) ∧
      lost ≤ ((Constructions.Spot.runs coins).map fun cs => (((dz.selected cs).getD []).map fun b =>
        ⌊e cs b * Fintype.card (Argued.Coins F × Argued.Seed F reruns)⌋₊).sum).sum :=
  spot_flock_count coverage refined S _ reruns positive T ported few _
    (leaves witness ss select widths turns check n prepared τ d msg full S requests reruns) total e knows

end FlockArgument.Spot
