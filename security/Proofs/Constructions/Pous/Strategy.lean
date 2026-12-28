import Proofs.Constructions.Pous.Runs
import security.Proofs.Protocols.Strategy

/-!
# PoUS, one prover across the addresses

A prover is one Core `Strategy` (`security.Proofs.Protocols.Strategy`): its reply at a reached turn is a function of the
arguments delivered to its reached turns so far, this turn's last, fixed before any coin. In `graph` the prover's turn in
probe `j` is delivered `[address j]` alone, and its relay `[header, record]`: the declaration reaches none of its turns,
so a strategy depends on the declaration only by being chosen after it. Against it Core's `play` numbers the prover's
turns in order (`play_indexed`), so its turn in probe `j` is its `j`-th and its reply there is
`σ [[address 0], …, [address j]]` (`Strategy.answers_reply`).

`strategy_answers`: on an accepted run, every probe's reply is `σ` of the addresses delivered up to it, and it is the
encoded memory's block at that address, on time, or the run's data holds a break. `strategy_one_memory`: two accepted runs
of one strategy on one declaration, against any two attesters, open one encoded memory, or a collision.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Rounds Rounds.Execution
open PousVerifier MemoryAttester MemoryAttester.Properties
open _root_.Pous.EndToEnd (flat)

variable {I : Inputs}

/-- In an indexed log, a turn's index is its party's count of reached turns before it. -/
theorem Indexed.at_ {h pre post : Log} {i : ℕ} {p : Party} {xs : List Message} {y : Option Message}
    (ok : Indexed h) (e : h = pre ++ .turn i p (some xs) y :: post) : i = nextTurn pre p := by
  have := ok pre.length i p (some xs) y (by simp [e])
  simpa [e] using this

theorem flatten_split {α : Type} : ∀ {k : ℕ} (f : Fin k → List α) (j : Fin k),
    ∃ post, (List.ofFn f).flatten = (List.ofFn fun i : Fin j.val => f ⟨i.val, by omega⟩).flatten ++ f j ++ post
  | 0, _, j => j.elim0
  | k + 1, f, j => by
    refine Fin.cases ?_ (fun j => ?_) j
    · exact ⟨(List.ofFn fun i => f i.succ).flatten, by simp [List.ofFn_succ]⟩
    · obtain ⟨post, e⟩ := flatten_split (fun i => f i.succ) j
      exact ⟨post, by simp [List.ofFn_succ, e]⟩

/-- A probe that passed reached all its turns. -/
theorem Probe.From.reached {Y : Type} {q : Probe Y} {a : Answers I} {w : Party} {address : I w Message × ℕ}
    {clock : I w Y} {timely : Y → List Message → Bool} {d : Message} {n : Fin 3 → ℕ}
    (h : q.From a address clock timely d n) (yes : q.passed = some [true]) :
    ∃ m r, q.address = some m ∧ q.reply = some r := by
  rw [h.passed] at yes
  obtain ⟨y, -, yes⟩ := Option.bind_eq_some_iff.1 yes
  obtain ⟨xs, hxs, -⟩ := Option.map_eq_some_iff.1 yes
  cases hm : q.address <;> cases hr : q.reply <;> simp_all

theorem nextTurn_append (l l' : Log) (p : Party) : nextTurn (l ++ l') p = nextTurn l p + nextTurn l' p :=
  List.countP_append ..

/-- The prover's reached turns among the first `j` probes are `j`. -/
theorem nextTurn_probes {Y : Type} {p w : Party} (hw : w ≠ p) {d : Message} {k : ℕ} {q : Fin k → Probe Y}
    {n : Fin k → Fin 3 → ℕ} (hq : ∀ j, (q j).address.isSome) (j : ℕ) (hj : j ≤ k) :
    nextTurn (List.ofFn fun i : Fin j => (q ⟨i.val, by omega⟩).log p w d (n ⟨i.val, by omega⟩)).flatten p = j := by
  have hwb : (w == p) = false := beq_eq_false_iff_ne.mpr hw
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [List.ofFn_succ_last, List.flatten_append, nextTurn_append]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih (by omega)]
    obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 (hq ⟨j, by omega⟩)
    rcases hr : (q ⟨j, by omega⟩).reply with _ | r <;> simp [nextTurn, Probe.log, hm, hwb, hr]

theorem delivered_cons_other {e : Delivery} {p : Party} {l : Log} (h : ∀ i q xs y, e = .turn i q (some xs) y → q ≠ p) :
    delivered p (e :: l) = delivered p l := by
  rcases e with ⟨i, q, _ | xs, y⟩ | ⟨ps, b⟩
  · rfl
  · simp [delivered, h i q xs y rfl]
  · rfl

/-- What the prover was delivered in the first `j` probes: each probe's address, alone. -/
theorem delivered_probes {Y : Type} {p w : Party} (hw : w ≠ p) {d : Message} {k : ℕ} {q : Fin k → Probe Y}
    {n : Fin k → Fin 3 → ℕ} (hq : ∀ j, (q j).address.isSome) (j : ℕ) (hj : j ≤ k) :
    delivered p (List.ofFn fun i : Fin j => (q ⟨i.val, by omega⟩).log p w d (n ⟨i.val, by omega⟩)).flatten =
      List.ofFn fun i : Fin j => ((q ⟨i.val, by omega⟩).address).toList := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [List.ofFn_succ_last, List.flatten_append, Strategy.delivered_append, List.ofFn_succ_last]
    simp only [Fin.val_castSucc, Fin.val_last]
    rw [ih (by omega)]
    obtain ⟨m, hm⟩ := Option.isSome_iff_exists.1 (hq ⟨j, by omega⟩)
    rcases hr : (q ⟨j, by omega⟩).reply with _ | r <;> simp [delivered, Probe.log, hm, hr, hw]

variable {X : Type}

/-- `played`, its log and output named. -/
theorem played_run {Y : Type} (a : Answers I) (g : Verity.Dataflow (Action I) WireFn X Y) (x : X → Option Message) :
    Played a g x ((play a g x).run []).2 ((play a g x).run []).1 :=
  played a g x

/-- The addresses the prover was delivered in probes `0` to `j`, each as its turn's arguments. -/
def upTo {k : ℕ} (t : Transcript k) (j : Fin k) : List (List Message) :=
  List.ofFn fun i : Fin (j.val + 1) => ((t.probes ⟨i.val, by omega⟩).address).toList

/-- **One strategy's accepted run.** For every strategy `σ` of the prover, declaration `d` and attester (`input`): if
Core's `play` of the graph against `σ`'s reply table accepts, then each probe's reply is `σ` of the addresses delivered to
the prover up to that probe; and, given the auditor's device signs no other session under the audit's id, setup holds and
each reply is the encoded memory's block at its address, on time on the attester's clock, or the run's data holds a
SHA-512 collision or an LMS forgery. -/
theorem strategy_answers {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X} {header record : I w Message}
    {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)} {read : X → Message → Option Message}
    {relay : X → Message → Message → Option Message} (hw : w ≠ p) (hv : v ≠ p) (σ : Strategy)
    (input : ℕ → Provider I Id) (d : Message) (dev : Challengers)
    (yes : ((play (σ.answers p input (graph B k p w v witness header record address clock read relay) (fun _ => some d))
      (graph B k p w v witness header record address clock read relay) (fun _ => some d)).run []).1 () = some [true]) :
    ∃ (t : Transcript k) (D : Declaration) (e : RunProtocol.Evidence), t.declaration = d ∧ t.Checked B D e ∧
      (∀ j, (t.probes j).address.isSome ∧ (t.probes j).reply = σ (upTo t j)) ∧
      (t.OnlySession B D dev →
        Setup D.params.point D.params.trusted.toList e.setup.commitment e.setup.store D.setup e.session
            D.params.sessionId ∧
          ((k = D.params.point.k ∧ ∀ j, (t.probes j).Answered B D.params.point.limitNs e.setup.store) ∨
            Break D.params.point D.params.trusted.toList D.setup e.digests e.session dev e.setup.store)) := by
  generalize hg : graph B k p w v witness header record address clock read relay = g at yes
  generalize ha : σ.answers p input g (fun _ => some d) = a
  have pl := played_run a g (fun _ => some d)
  have ix := play_indexed a g (fun _ => some d)
  have tab := fun j => Strategy.answers_reply σ p input g (fun _ => some d) j
  rw [ha, ← Strategy.play_answers σ p input g (fun _ => some d), ha] at tab
  rw [ha] at yes
  generalize ((play a g (fun _ => some d)).run []) = run at pl ix yes tab
  obtain ⟨out, h⟩ := run
  subst hg
  have hap : a.prover = p := by rw [← ha]; rfl
  obtain ⟨t, n, i, rfl, rfl, -, hq, -, -, hpass, D, e, ok⟩ := pous_accepted hap.symm (hap ▸ hw) (hap ▸ hv) pl yes
  refine ⟨t, D, e, rfl, ok, fun j => ?_, answered_or_break ok fun j hr => ((hq j).reply _ (Option.get_mem hr)).1⟩
  have reach := fun j => (hq j).reached (hpass j)
  obtain ⟨m, r, hm, hr⟩ := reach j
  have hsome : ∀ j, (t.probes j).address.isSome := fun j => by
    obtain ⟨m, -, hm, -⟩ := reach j; simp [hm]
  obtain ⟨post, ef⟩ := flatten_split (fun j => (t.probes j).log p w t.declaration (n j)) j
  let pre : Log := .turn (i 0) w (some []) (some t.header) ::
    ((List.ofFn fun l : Fin j.val => (t.probes ⟨l.val, by omega⟩).log p w t.declaration (n ⟨l.val, by omega⟩)).flatten
      ++ [.turn (n j 0) w (some [t.declaration]) (t.probes j).address])
  let rest : Log := .turn (n j 2) w ([some t.declaration, (t.probes j).address, (t.probes j).reply].mapM id)
      (t.probes j).passed :: post ++ [.turn (i 1) w ((List.ofFn fun j => (t.probes j).passed).mapM id) (some [true]),
        .turn (i 2) v ([some [true]].mapM id) (some [true]), .turn (i 3) w (some [t.header]) (some t.record),
        .turn (i 4) p (some [t.header, t.record]) (some t.evidence),
        .turn (i 5) v (some [t.declaration, [true], t.evidence]) (some [true])]
  have e : t.log p w v n i (some [true]) = pre ++ .turn (n j 1) p (some [m]) (t.probes j).reply :: rest := by
    rw [Transcript.log, ef]
    simp [pre, rest, Probe.log, hm]
  have hpre : delivered p pre = List.ofFn fun l : Fin j.val => ((t.probes ⟨l.val, by omega⟩).address).toList := by
    simp only [pre]
    rw [delivered_cons_other (by rintro _ _ _ _ ⟨⟩; exact hw), Strategy.delivered_append,
      delivered_probes hw hsome j.val (by omega)]
    simp [delivered, hw]
  have hidx : n j 1 = j := by
    rw [Indexed.at_ ix e, ← length_delivered, hpre, List.length_ofFn]
  have hdel : (delivered p (t.log p w v n i (some [true]))).take (j.val + 1) = upTo t j := by
    have split : delivered p (t.log p w v n i (some [true])) =
        (List.ofFn fun l : Fin j.val => ((t.probes ⟨l.val, by omega⟩).address).toList) ++ [m] :: delivered p rest := by
      rw [e, Strategy.delivered_append, hpre]
      simp [delivered]
    rw [split, List.take_append, upTo, List.ofFn_succ_last]
    simp [hm]
  refine ⟨hsome j, ?_⟩
  have := ((hq j).reply r hr).2
  rw [hidx, tab j] at this
  have hl : ((delivered p (t.log p w v n i (some [true]))).take (j.val + 1)).length = j.val + 1 := by
    rw [hdel]; simp [upTo]
  simp only [hl, ↓reduceIte] at this
  rw [hdel] at this
  rw [hr, ← this]

/-- **One memory for every attester.** Two accepted runs of one strategy on one declaration, against any two attesters,
decode one declaration and open one encoded memory, or the two memories hold a collision. -/
theorem strategy_one_memory {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X} {header record : I w Message}
    {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)} {read : X → Message → Option Message}
    {relay : X → Message → Message → Option Message} (hw : w ≠ p) (hv : v ≠ p) (σ : Strategy)
    (input input' : ℕ → Provider I Id) (d : Message)
    (yes : ((play (σ.answers p input (graph B k p w v witness header record address clock read relay) (fun _ => some d))
      (graph B k p w v witness header record address clock read relay) (fun _ => some d)).run []).1 () = some [true])
    (yes' : ((play (σ.answers p input' (graph B k p w v witness header record address clock read relay)
      (fun _ => some d)) (graph B k p w v witness header record address clock read relay)
      (fun _ => some d)).run []).1 () = some [true]) :
    ∃ (D : Declaration) (e e' : RunProtocol.Evidence), B.declaration d = some D ∧
      RunProtocol.check SCHEMES D.params D.setup e = .accept (RunProtocol.certify D.params.point) D.params.point ∧
      RunProtocol.check SCHEMES D.params D.setup e' = .accept (RunProtocol.certify D.params.point) D.params.point ∧
      ((∀ i < D.params.point.params.blocks, (flat e.setup.store)[i]? = (flat e'.setup.store)[i]?) ∨
        MemoryCollision D.params.point.params D.setup.salt e.setup.store e'.setup.store) := by
  obtain ⟨t, D, e, rfl, ok, -⟩ := strategy_answers hw hv σ input _ ⟨fun _ => []⟩ yes
  obtain ⟨t', D', e', ht, ok', -⟩ := strategy_answers hw hv σ input' _ ⟨fun _ => []⟩ yes'
  have hD : D' = D := Option.some.inj (ok'.declaration.symm.trans (ht ▸ ok.declaration))
  subst hD
  exact ⟨D', e, e', ok.declaration, ok.accept, ok'.accept, one_memory ok ok'⟩

end Verity.Constructions.Pous
