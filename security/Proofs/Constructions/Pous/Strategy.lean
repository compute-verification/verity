import Proofs.Constructions.Pous.Runs
import security.Proofs.Protocols.Indexed

/-!
# PoUS, one prover across the addresses

A prover is one `Strategy`, fixed before any coin: its reply to a probe is a function of the declaration and the
addresses sent so far, this probe's last, and its relay a function of those, the header and the record. Against it Core's
`play` numbers the prover's turns in order (`play_indexed`), so its turn in probe `j` is its `j`-th and its reply there
is `σ.reply d (α 0, …, α j)`.

`strategy_answers`: on an accepted run of the strategy against the attester's addresses `α`, every probe's reply is
`σ.reply d (α 0, …, α j)`, and it is the encoded memory's block at `α j`, on time, or the run's data holds a break.
With `one_memory`, the encoded memory is one for every `α`.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Rounds Rounds.Execution
open PousVerifier MemoryAttester MemoryAttester.Properties
open _root_.Pous.EndToEnd (flat)

/-- **One prover.** `reply d as` is its reply on the declaration `d` once the addresses `as` were sent, the current one
last; `relay d as header record` its last message. -/
structure Strategy where
  reply : Message → List Message → Option Message
  relay : Message → List Message → Message → Message → Option Message

/-- The first `j + 1` addresses. -/
def upTo {k : ℕ} (α : Fin k → Message) (j : Fin k) : List Message := List.ofFn fun i : Fin (j.val + 1) => α ⟨i.val, by omega⟩

variable {I : Inputs}

/-- The replies Core's interpreter reads from the strategy, against the attester's addresses `α`, header and record:
its `t`-th turn is probe `t`'s for `t < k`, and its relay after. -/
def Strategy.answers (σ : Strategy) (prover : Party) (input : ℕ → Provider I Id) {k : ℕ} (d : Message)
    (α : Fin k → Message) (header record : Message) : Answers I :=
  ⟨prover, input, fun t => if h : t < k then σ.reply d (upTo α ⟨t, h⟩) else σ.relay d (List.ofFn α) header record⟩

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

variable {X : Type}

/-- `played`, its log and output named. -/
theorem played_run {Y : Type} (a : Answers I) (g : Verity.Dataflow (Action I) WireFn X Y) (x : X → Option Message) :
    Played a g x ((play a g x).run []).2 ((play a g x).run []).1 :=
  played a g x

/-- **One strategy's accepted run.** For every strategy `σ`, declaration `d` and attester whose addresses are `α`: if
Core's `play` of the graph against `σ`'s answers accepts, then each probe sent `α j` and the prover replied
`σ.reply d (α 0, …, α j)`; and, given the auditor's device signs no other session under the audit's id, setup holds and
each such reply is the encoded memory's block at `α j`, on time on the attester's clock, or the run's data holds a
SHA-512 collision or an LMS forgery. -/
theorem strategy_answers {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X} {header record : I w Message}
    {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)} {read : X → Message → Option Message}
    {relay : X → Message → Message → Option Message} (hw : w ≠ p) (hv : v ≠ p) (σ : Strategy)
    (input : ℕ → Provider I Id) (d : Message) (α : Fin k → Message) (hdr rec : Message)
    (hα : ∀ t j, input t (address j).1 = some (α j)) (dev : Challengers)
    (yes : ((play (σ.answers p input d α hdr rec) (graph B k p w v witness header record address clock read relay)
      (fun _ => some d)).run []).1 () = some [true]) :
    ∃ (t : Transcript k) (D : Declaration) (e : RunProtocol.Evidence), t.declaration = d ∧ t.Checked B D e ∧
      (∀ j, (t.probes j).address = some (α j) ∧ (t.probes j).reply = σ.reply d (upTo α j)) ∧
      (t.OnlySession B D dev →
        Setup D.params.point D.params.trusted.toList e.setup.commitment e.setup.store D.setup e.session
            D.params.sessionId ∧
          ((k = D.params.point.k ∧ ∀ j, (t.probes j).Answered B D.params.point.limitNs e.setup.store) ∨
            Break D.params.point D.params.trusted.toList D.setup e.digests e.session dev e.setup.store)) := by
  have pl := played_run (σ.answers p input d α hdr rec)
    (graph B k p w v witness header record address clock read relay) (fun _ => some d)
  have ix := play_indexed (σ.answers p input d α hdr rec)
    (graph B k p w v witness header record address clock read relay) (fun _ => some d)
  generalize ((play (σ.answers p input d α hdr rec) (graph B k p w v witness header record address clock read relay)
    (fun _ => some d)).run []) = run at pl ix yes
  obtain ⟨out, h⟩ := run
  obtain ⟨t, n, i, rfl, rfl, -, hq, -, -, hpass, D, e, ok⟩ := pous_accepted (a := σ.answers p input d α hdr rec) rfl hw hv pl yes
  refine ⟨t, D, e, rfl, ok, fun j => ?_, answered_or_break ok fun j hr => ((hq j).reply _ (Option.get_mem hr)).1⟩
  have reach := fun j => (hq j).reached (hpass j)
  obtain ⟨m, r, hm, hr⟩ := reach j
  have hsome : ∀ j, (t.probes j).address.isSome := fun j => by
    obtain ⟨m, -, hm, -⟩ := reach j; simp [hm]
  have hidx : n j 1 = j := by
    obtain ⟨post, ef⟩ := flatten_split (fun j => (t.probes j).log p w t.declaration (n j)) j
    have e : t.log p w v n i (some [true]) =
        (.turn (i 0) w (some []) (some t.header) ::
          ((List.ofFn fun l : Fin j.val => (t.probes ⟨l.val, by omega⟩).log p w t.declaration (n ⟨l.val, by omega⟩)).flatten
            ++ [.turn (n j 0) w (some [t.declaration]) (t.probes j).address])) ++
        .turn (n j 1) p (some [m]) (t.probes j).reply ::
          (.turn (n j 2) w ([some t.declaration, (t.probes j).address, (t.probes j).reply].mapM id) (t.probes j).passed ::
            post ++ [.turn (i 1) w ((List.ofFn fun j => (t.probes j).passed).mapM id) (some [true]),
              .turn (i 2) v ([some [true]].mapM id) (some [true]), .turn (i 3) w (some [t.header]) (some t.record),
              .turn (i 4) p (some [t.header, t.record]) (some t.evidence),
              .turn (i 5) v (some [t.declaration, [true], t.evidence]) (some [true])]) := by
      rw [Transcript.log, ef]
      simp [Probe.log, hm]
    rw [Indexed.at_ ix e, show ∀ l, nextTurn (Delivery.turn (i 0) w (some []) (some t.header) :: l) p =
        nextTurn l p from fun l => by simp [nextTurn, beq_eq_false_iff_ne.mpr hw], nextTurn_append,
      nextTurn_probes hw hsome j.val (by omega)]
    simp [nextTurn, beq_eq_false_iff_ne.mpr hw]
  refine ⟨?_, ?_⟩
  · have := ((hq j).address m hm).1
    change input (n j 0) (address j).1 = some m at this
    rw [hα] at this
    rw [hm, ← this]
  · have := ((hq j).reply r hr).2
    rw [hidx] at this
    rw [hr, ← this]
    simp [Strategy.answers]

/-- **One memory for every address sequence.** Two accepted runs of one strategy on one declaration, against any two
address sequences, decode one declaration and open one encoded memory, or the two memories hold a collision. -/
theorem strategy_one_memory {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X} {header record : I w Message}
    {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)} {read : X → Message → Option Message}
    {relay : X → Message → Message → Option Message} (hw : w ≠ p) (hv : v ≠ p) (σ : Strategy)
    (input input' : ℕ → Provider I Id) (d : Message) (α α' : Fin k → Message) (hdr rec hdr' rec' : Message)
    (hα : ∀ t j, input t (address j).1 = some (α j)) (hα' : ∀ t j, input' t (address j).1 = some (α' j))
    (yes : ((play (σ.answers p input d α hdr rec) (graph B k p w v witness header record address clock read relay)
      (fun _ => some d)).run []).1 () = some [true])
    (yes' : ((play (σ.answers p input' d α' hdr' rec') (graph B k p w v witness header record address clock read relay)
      (fun _ => some d)).run []).1 () = some [true]) :
    ∃ (D : Declaration) (e e' : RunProtocol.Evidence), B.declaration d = some D ∧
      RunProtocol.check SCHEMES D.params D.setup e = .accept (RunProtocol.certify D.params.point) D.params.point ∧
      RunProtocol.check SCHEMES D.params D.setup e' = .accept (RunProtocol.certify D.params.point) D.params.point ∧
      ((∀ i < D.params.point.params.blocks, (flat e.setup.store)[i]? = (flat e'.setup.store)[i]?) ∨
        MemoryCollision D.params.point.params D.setup.salt e.setup.store e'.setup.store) := by
  obtain ⟨t, D, e, rfl, ok, -⟩ := strategy_answers hw hv σ input _ α hdr rec hα ⟨fun _ => []⟩ yes
  obtain ⟨t', D', e', ht, ok', -⟩ := strategy_answers hw hv σ input' _ α' hdr' rec' hα' ⟨fun _ => []⟩ yes'
  have hD : D' = D := Option.some.inj (ok'.declaration.symm.trans (ht ▸ ok.declaration))
  subst hD
  exact ⟨D', e, e', ok.declaration, ok.accept, ok'.accept, one_memory ok ok'⟩

end Verity.Constructions.Pous
