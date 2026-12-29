import Proofs.Flock.Argument.Spot.Leaf
import Proofs.Flock.Argument.Spot.Session
import Proofs.Flock.Argument.Spot.Written
import constructions.Spot.Calls

/-!
# Flock as the base argument of SPOT, for any sequence of stages

`spot_flock` is the one theorem; its statement names no number of stages. Its parts: `leaves` (ONE), `lost_count`
(`Leaf.lean`, COUNT, from `Leaves` and Flock's extractor) and `Constructions.Spot.headline`.

## What is fixed before each challenge

The graph is the one Core compiles from `Constructions.Spot.spot witness ss select n (fun _ => moves widths turns
check)` (`experimental/constructions/Spot/Protocol.lean`): any stages `ss`, any `select`, Flock's session for each of
`n` requests. The declaration is fixed before the first challenge. The prover is any `Rounds.Execution.Strategy` of
that graph, a function of everything delivered to its turns, and each reply is fixed by the challenges before it
(`read_run`, from `reply_same`): the head's replies are `headReply`, and the `j`-th request's session is played by
`sessionOf`, the prover replayed on the head's challenges, the coins of the requests before `j` and the session's own
earlier coins. After each challenge the prover still chooses its later replies and its sessions.

## What acceptance establishes

Over every sequence of challenges `cs`, one from each stage's set, under the live coins and the extractor's seed of
every statement, each point once; a run is accepted when Core's `play` returns the verdict one (`wins`). With `β` the
runs that depart from a reference, `lost` the runs accepted with no witness extracted and `twofold` the runs whose
witnesses read one committed entry two ways:

* ONE (`leaves`): an accepted run is, for each selected block, an accepted run of Flock against that block's session
  prover (`leafProver`), which reads none of the coins of the block's statement.
* COUNT: `β²` is at most the entries times the ordered pairs of runs that share an entry and exhibit two values for it.
* COUNT: the runs accepted with a selected block unexplained are at most `lost + twofold + β`.
* COUNT: either the blocks incorrect at the declaration's reference trace are not harmful, or the accepted runs are at
  most `m` for each trial plus `lost + twofold + β`, `m` the design's `Coverage`.
* COUNT: `lost` is at most `⌊e cs b · |Ω|⌋` summed over the selected blocks `b` of every `cs`.

The error is one minus the coverage, Flock's knowledge count and the collisions, each once for all the stages.
Hypotheses: none on the prover and no binding of a commitment (collisions are returned as runs, `twofold` and `β`);
no idealized primitive or restriction on computation, which enter only through `e`, a bound on Flock's knowledge
error at the session provers the prover gives (`knows`); Props: `Requests` (one request per selected block, two
blocks two statements, each request read as its instance's setting, `Reads`), the `Statements` with `Total`, the
design's `Coverage`, `Refined`, `Tables` and `Ported`, `Few` (`reference_few` at the library's reference), and `knows`.

## How Verity would use it

* `spot_flock_table` (`CoreStages.lean`) discharges `Refined`, `Tables`, `Ported`, `Requests`, `Total` and `Few` at
  Core's stages from Core's checks of a table, and `spot_flock_registered` (`Rate.lean`) holds at a registered
  table of sixteen blocks of two at the rate 31 of 32, with `knows` taken only at the session provers the prover
  gives. Left: `Reads`, the decoders (`fixed`, `read₁`, `read₂`) and `knows`. The conclusion is not Core's
  `Extracted.Bounded`: `Statements.extracted` is not identified with `coreExtracted` of a Core `Extracted`.
* `rate_registered_25` (`Rate.lean`): there, the share of accepted runs at `m = 25` is at most
  `31/32 + knowledge25 κ b + β/runs`, with `twofold` zero, under `finders` (a restriction on the prover's
  computation): the finders built from each session prover find a SHA-512 collision with probability at most `κ`.
* `spot_flock_pair` (`Tree.lean`): three stages, two leaves a run, `Coverage` at 7 of 8, with `Refined`, `Tables`,
  `Ported` and `Few` discharged; left: `Requests`, the `Statements` with `Total` and laid ports, and `knows`.
* The first missing hypothesis is a proof, at the deployed table, of the registration and request Props
  `rate_registered_25` takes (`registered`, `same`, `fixed`, `read₁`, `read₂`, `reads` and `At25` of each instance).
* For Core to adopt: `checkStatements` after any number of messages (`Constructions.Spot.check`); `spot` taking the
  stages and `select`; `Design`, `Forced` and `Coverage` for the two-level design; `mapped`, `plugged`, `wired`,
  `computed` and `returned` of `SPOTExecution.lean` public, and `invoked` for `check`; `foldM_plug` and `foldM_rewire`
  for a monad in any universe; beside `normalize`, the slots of stages and of `Move.map` (`reserves_stages`,
  `reserves_map`) and one accepted run read turn by turn (`read_run`); `Calls` as "copy `j` consumes its slice";
  and an `Extracted` built from a witness map on the selected blocks alone.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution Verity.Flock.Argument Verity.Security
open Rounds.Normalize (replay Transcript Calls)
open Constructions.Spot (Blocks Design Stage Few Refined Tables Ported)
open Constructions.Common (vectors)

/-! ## The transcript of an accepted run -/

section Transcript

variable {I : Inputs} {p v : Party} {Wit : Type}

/-- The verifier's transcript of the stages is their turns with the head's messages. -/
theorem transcript_zip : ∀ (ss : List (Stage I v Wit)) (ms : List Message),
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

/-- One call of Flock's session on the entries of the copies' messages: the first copy's messages pass `check` with the
request, and the rest is the remaining copies' entries. -/
theorem call_entries {widths : Nat → Nat} {turns : List Turn} {check : List Message → Bool} {ys : List Message}
    {start m : Nat} {q : Message} {rest : Transcript Ask "verifier"}
    (long : ((ys.drop start).take turns.length).length = turns.length)
    (ran : (replay (moves widths turns check) (fun _ => q)).run (leafEntries turns ys start (m + 1)) =
      some (fun _ => [true], rest)) :
    check (q :: (ys.drop start).take turns.length) = true ∧ rest = leafEntries turns ys (start + turns.length) m := by
  obtain ⟨ms, len, eq, ok⟩ := replay_moves ran
  have split := List.append_inj (show entries 0 turns ((ys.drop start).take turns.length) ++
    leafEntries turns ys (start + turns.length) m = entries 0 turns ms ++ rest from eq)
    (by rw [entries_length long, entries_length len])
  rw [entries_inj (rest := []) len long (by rw [List.append_nil]; exact split.1)]
  exact ⟨ok, split.2.symm⟩

/-- **The calls of Flock's session on the copies' entries.** If the base argument's calls on `qs` consume the first
`qs.length` copies' entries, each copy's messages pass `check` with its request. -/
theorem calls_leaves {widths : Nat → Nat} {turns : List Turn} {check : List Message → Bool} {n : Nat}
    {ys : List Message} {start : Nat} {qs : List Message}
    (long : ∀ j, j < qs.length → ((ys.drop (start + j * turns.length)).take turns.length).length = turns.length)
    (calls : Calls (fun _ : Fin n => moves widths turns check) qs (leafEntries turns ys start qs.length))
    {j : Nat} (lt : j < qs.length) :
    check (qs[j] :: (ys.drop (start + j * turns.length)).take turns.length) = true := by
  obtain ⟨le, t, first, -, steps⟩ := calls
  have step : ∀ (i : Nat) (hi : i < qs.length),
      t ⟨i, by omega⟩ = leafEntries turns ys (start + i * turns.length) (qs.length - i) →
      check (qs[i] :: (ys.drop (start + i * turns.length)).take turns.length) = true ∧
        t ⟨i + 1, by omega⟩ = leafEntries turns ys (start + (i + 1) * turns.length) (qs.length - (i + 1)) := by
    intro i hi here
    have ran := steps ⟨i, by omega⟩
    rw [show t (Fin.castSucc ⟨i, by omega⟩) = _ from here, show qs.length - i = qs.length - (i + 1) + 1 by omega] at ran
    simp only [List.getElem?_eq_getElem hi] at ran
    rw [Nat.succ_mul, ← Nat.add_assoc]
    exact call_entries (long i hi) ran
  have all : ∀ (i : Nat) (hi : i ≤ qs.length),
      t ⟨i, by omega⟩ = leafEntries turns ys (start + i * turns.length) (qs.length - i) := by
    intro i
    induction i with
    | zero => exact fun _ => first.trans (by simp)
    | succ i ih => exact fun hi => (step i (by omega) (ih (by omega))).2
  exact (step j lt (all j (Nat.le_of_lt lt))).1

end Transcript

/-! ## What an accepted run holds -/

variable {Q B C Blind Wit : Type} {Op' : ℕ → Type} {width : ℕ} {D : CircuitDescription Op'}
  {F : Q → Argued} {K : Blocks D B} {commit : Commitment Blind width}
  {eval : ∀ {n}, Op' n → Bits n → Bool}

/-- The coins of copy `j` of Flock's session after the challenges `cs`: the live coins of the statement of the
`j`-th selected block, by position. -/
noncomputable def leafCoins (S : Statements F K commit eval C) (dz : Design C B) (cs : List C)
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
    (ss : List (Stage Ask "verifier" Wit)) (turns : List Turn) (msg : C → Message)
    (S : Statements F K commit eval C) (dz : Design C B) (cs : List C) (b : B) (ω : Argued.Coins F) :
    Rounds.Reply Ask :=
  numbered (remembered turns (sessionOf g d τ (cs.map msg) (coinTurns turns)
    ((stageKinds ss).countP Option.isNone +
      ((dz.selected cs).getD []).findIdx (fun b' => decide (b' = b)) * replyTurns turns)
    (leafCoins S dz cs ω) (((dz.selected cs).getD []).findIdx fun b' => decide (b' = b))))

/-- What ties Core's request `q` to a Flock setting: the setting has the turns every request has, and `check` on `q`
decides as the profile's decision for the setting does. -/
structure Reads (o : Verity.Flock.Argument.Ops) (s : Setting) (turns : List Turn) (check : List Message → Bool)
    (q : Message) : Prop where
  turns_eq : s.schedule.turns = turns
  decides : ∀ ms, check (q :: ms) = true → (decisionWith o s ms).isOk = true

/-- **What ties the requests to the design and to Flock** after every `cs`: the requests `select` reads are one per
selected block in order, two blocks have two statements, and each is read as its instance's setting (`Reads`). -/
structure Requests (dz : Design C B) (S : Statements F K commit eval C) (coins : List (List C))
    (select : List Message → Option (List Message)) (d : Message) (head : List C → List Message)
    (turns : List Turn) (check : List Message → Bool) : Prop where
  listed : ∀ cs ∈ vectors coins, ∀ qs, select (d :: head cs) = some qs →
    ∃ sel, dz.selected cs = some sel ∧ qs.length = sel.length
  apart : ∀ cs ∈ vectors coins, ∀ sel, dz.selected cs = some sel → ∀ (j j' : ℕ) (b b' : B),
    sel[j]? = some b → sel[j']? = some b' → S.key cs b = S.key cs b' → j = j'
  reads : ∀ cs ∈ vectors coins, ∀ qs sel, select (d :: head cs) = some qs → dz.selected cs = some sel →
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
/-- **ONE execution: an accepted run of SPOT over Flock, for any prover `τ` and any stages.** With `Requests` it has
`Leaves`: for each selected block, Flock's run against `leafProver` accepts, and it reads none of the block's coins. -/
theorem leaves (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : C → Message) {dz : Design C B} {coins : List (List C)}
    (full : coins.length = ss.length) (S : Statements F K commit eval C)
    (requests : Requests dz S coins select d (fun cs => headMessages (stageKinds ss)
      (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg))) turns check) (reruns : ℕ) :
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
      (cs.map msg) (by rw [List.length_map, Constructions.Common.length_of_mem_vectors mem, full]) (leafCoins S dz cs t.1) yes
    have done := Normalize.erase _ _ canonical decided
    rw [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
      funext i; rw [Subsingleton.elim i 0]; rfl] at done
    have len := length_spot witness ss select widths turns check n canonical
    obtain ⟨tail, shape, copies⟩ := project_spot witness ss select widths turns check n canonical
    rw [shape] at done
    obtain ⟨qs, asked, calls⟩ := Constructions.Spot.stage_calls witness ss select
      (fun _ : Fin n => moves widths turns check) d (xs.take (stageKinds ss).length) _ tail
      (transcript_zip ss _ (by rw [List.length_take, len]; omega)) done
    have fits : qs.length ≤ n := calls.1
    rw [copies qs asked fits] at calls
    rw [head] at asked
    obtain ⟨sel, selected, same⟩ := requests.listed cs mem qs asked
    refine ⟨sel, selected, fun b hb => ?_⟩
    obtain ⟨j, lt, rfl⟩ := List.getElem_of_mem hb
    have at_ : sel[j]? = some sel[j] := List.getElem?_eq_getElem lt
    have ltq : j < qs.length := by omega
    have slice : ∀ j', ((d :: xs).drop (1 + (stageKinds ss).length + j' * turns.length)).take turns.length =
        (xs.drop ((stageKinds ss).length + j' * turns.length)).take turns.length := fun j' => by
      rw [Nat.add_assoc, Nat.add_comm 1, List.drop_succ_cons]
    have okj := calls_leaves (fun j' hj' => by rw [slice]; exact (leaf j' (by omega)).1) calls ltq
    rw [slice] at okj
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
    exact session_accepts _ _ _ _ _ _ mlen each (decides _ okj)

/-! ## The count -/

variable {dz : Design C B} {coins : List (List C)} {harmful : (B → Prop) → Prop} {m : ℕ}
  {table : List C → List (Verity.Security.Entry D.Gate width)}
  {ref : List C → List (List C) → Verity.Security.Entry D.Gate width → Option (List Bool)}

open Classical in
/-- **SPOT over Flock, for any stages: a COUNT against any prover `τ` of the composed graph.** Given `Coverage` `m`,
`Refined`, `Requests`, `Total` and `knows`, the four COUNT lines of this file's entry (`Counted`) hold. -/
theorem spot_flock [Fintype Q] (coverage : Constructions.Spot.Coverage dz K.kid coins harmful m)
    (refined : Refined dz K coins.length) (witness : Ask "prover" Wit) (ss : List (Stage Ask "verifier" Wit))
    (select : List Message → Option (List Message)) (widths : ℕ → ℕ) (turns : List Turn)
    (check : List Message → Bool) (n : ℕ) {g : Graph Ask 1}
    (prepared : (normalize (Constructions.Spot.spot witness ss select n fun _ => moves widths turns check)).graph = .ok g)
    (τ : Strategy) (d : Message) (msg : C → Message) (full : coins.length = ss.length)
    (S : Statements F K commit eval C) (total : S.Total dz coins)
    (requests : Requests dz S coins select d (fun cs => headMessages (stageKinds ss)
      (fun k => (cs.map msg)[k]?.getD []) (headReply g d τ (cs.map msg))) turns check)
    (reruns : ℕ) (positive : 1 ≤ reruns)
    (T : Tables dz K (S.extracted (leafProver g d τ ss turns msg S dz) reruns positive) table coins)
    (ported : Ported dz K (S.extracted (leafProver g d τ ss turns msg S dz) reruns positive) coins)
    (few : Few table ((S.extracted (leafProver g d τ ss turns msg S dz) reruns positive).value dz)
      (trials id) ref coins)
    (e : List C → B → ℝ)
    (knows : ∀ cs b ω, (F (S.key cs b)).bound reruns (leafProver g d τ ss turns msg S dz cs b ω) ≤ e cs b) :
    Counted dz (S.extracted (leafProver g d τ ss turns msg S dz) reruns positive) table ref coins harmful m
      (fun u => wins g d τ turns (u.1.map msg) (leafCoins S dz u.1 u.2.1)) e :=
  have sound := Constructions.Spot.headline coverage refined T ported (trials id) few _
  ⟨by rw [Constructions.Spot.Extracted.colliding_pairs]; exact sound.1, sound.2.1, sound.2.2,
    lost_count S _ reruns positive _ (leaves witness ss select widths turns check n prepared τ d msg full S requests reruns)
      total e knows⟩

end FlockArgument.Spot
