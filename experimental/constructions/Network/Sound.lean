import constructions.Network.Protocol
import security.Proofs.Protocols.Strategy

/-! What an accepted run establishes, for any prover: ONE execution, with the attester's device
    named and each failure of a primitive returned as a break. -/
set_option autoImplicit false
namespace Constructions.Network
open Rounds Rounds.Execution

variable {S : Scheme} {I : Inputs} {X Y : Type}

/-! ## The run -/

/-- A numbered step's turn reads its arguments in the scope, and the rest runs with its reply
    appended. -/
private theorem played_step {a : Execution.Answers I} {i n : Nat} {O : Type} {op : Action I n} {args : Vector (Fin i) n}
    {rest : Verity.Dataflow (Action I) WireFn (Fin (i + 1)) O} {x : Fin i → Option Message} {h : Log}
    {y : O → Option Message} (ran : Played a (Verity.Dataflow.step op args rest) x h y) :
    ∃ j tail, h = .turn j op.party ((List.ofFn (x ∘ args.get)).mapM id)
        (Execution.answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) :: tail ∧
      Played a rest (fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else Execution.answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) tail y := by
  obtain ⟨j, tail, rfl, r⟩ := Played.step.mp ran
  refine ⟨j, tail, rfl, ?_⟩
  have r := Played.rewire.mp r
  have e : ((Sum.elim x fun _ => Execution.answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) ∘
      fun k : Fin (i + 1) => if lt : k.val < i then Sum.inl ⟨k.val, lt⟩ else Sum.inr ()) =
      fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else Execution.answer a j op ((List.ofFn (x ∘ args.get)).mapM id) := by
    funext k
    simp only [Function.comp]
    split <;> rfl
  exact e ▸ r

/-- The deliveries of an accepted run, in order: the report, sent having read no message; the
    declaration, which read the report; the coins, flipped after the declaration; the answers; and
    the verdict on the report, the declaration and the answers. -/
def deliveries (attester prover v : Party) (report decl coins ans : Message) (i j k l m : Nat) : Log :=
  [.turn i attester (some []) (some report), .turn j prover (some [report]) (some decl),
    .turn k v (some [decl]) (some coins), .turn l prover (some [report, decl, coins]) (some ans),
    .turn m v (some [report, decl, ans]) (some [true])]

/-- **An accepted run is the check accepting the run's own three messages**, against any prover that
    is not the verifier: the answers of `a.prover` are any table. ONE execution, no assumption. -/
theorem accepted_run {K : Wire S} {p : Params S} {attester prover v : Party} {seen : I attester X}
    {observe : X → Message} {work : I prover Y} {declare : Y → Message → Option Message}
    {coin : I v Message × Nat} {answer : Y → List Message → Option Message} {a : Execution.Answers I}
    (hv : v ≠ a.prover) {h : Log} {out : Unit → Option Message}
    (ran : Played a (graph K p attester prover v seen observe work declare coin answer) (fun i => i.elim0) h out)
    (yes : out () = some [true]) :
    ∃ report decl coins ans i j k l m, h = deliveries attester prover v report decl coins ans i j k l m ∧
      ∃ r d x, K.report report = some r ∧ K.declaration decl = some d ∧ K.answers ans = some x ∧
        accepts p d r x = true := by
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold graph at ran
  obtain ⟨i, t0, rfl, r0⟩ := played_step ran
  generalize h0 : Execution.answer a i _ _ = m0 at r0
  obtain ⟨j, t1, rfl, r1⟩ := played_step r0
  generalize h1 : Execution.answer a j _ _ = m1 at r1
  obtain ⟨k, t2, rfl, r2⟩ := played_step r1
  generalize h2 : Execution.answer a k _ _ = m2 at r2
  obtain ⟨l, t3, rfl, r3⟩ := played_step r2
  generalize h3 : Execution.answer a l _ _ = m3 at r3
  obtain ⟨m, t4, rfl, r4⟩ := played_step r3
  generalize h4 : Execution.answer a m _ _ = m4 at r4
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r4
  clear ran r0 r1 r2 r3 r4
  simp +decide [List.ofFn_succ, Vector.get] at h0 h1 h2 h3 h4 yes
  subst yes
  rcases m0 with _ | report
  · simp [Execution.answer] at h4
  rcases m1 with _ | decl
  · simp [Execution.answer] at h4
  rcases m3 with _ | ans
  · simp [Execution.answer] at h4
  rcases m2 with _ | coins
  · simp [Execution.answer] at h3
  simp [Execution.answer, hvb, Action.test, Action.respond, PrivateInput.respond, pure] at h4
  refine ⟨report, decl, coins, ans, i, j, k, l, m, ?_, ?_⟩
  · simp +decide [deliveries, List.ofFn_succ, Vector.get, Action.source, Action.reply, Action.challenge,
      Action.ofFn, Action.test]
  · cases hr : K.report report <;> cases hd : K.declaration decl <;> cases hx : K.answers ans <;>
      simp [verdict, hr, hd, hx] at h4
    exact ⟨_, _, _, rfl, rfl, rfl, h4⟩

/-- **Any prover.** A prover is any function from what it has been delivered to its next message,
    playing any party but the verifier, the attester included. If its run is accepted, the run is
    the five deliveries in order and the check accepts its report, declaration and answers. -/
theorem accepted_strategy {K : Wire S} {p : Params S} {attester prover v : Party} {seen : I attester X}
    {observe : X → Message} {work : I prover Y} {declare : Y → Message → Option Message}
    {coin : I v Message × Nat} {answer : Y → List Message → Option Message} (σ : Strategy) {q : Party}
    (hv : v ≠ q) (input : Nat → Provider I Id)
    (yes : ((σ.play q input (graph K p attester prover v seen observe work declare coin answer)
      (fun i => i.elim0)).run []).1 () = some [true]) :
    ∃ report decl coins ans i j k l m,
      ((σ.play q input (graph K p attester prover v seen observe work declare coin answer)
        (fun i => i.elim0)).run []).2 = deliveries attester prover v report decl coins ans i j k l m ∧
      ∃ r d x, K.report report = some r ∧ K.declaration decl = some d ∧ K.answers ans = some x ∧
        accepts p d r x = true := by
  rw [← Strategy.play_answers σ q input] at yes ⊢
  exact accepted_run (a := σ.answers q input _ _) hv (played _ _ _) yes

/-! ## The attester's device -/

/-- What the attester signs: the rows it committed for a stamp, with the wiring digest, or the
    digest of a record. -/
inductive Issue (S : Scheme) where
  | rows (st : Stamp S.Word) (wiring : S.Word) (rows : List (List Bool))
  | record (st : Stamp S.Word) (digest : S.Word)

def Issue.stamp : Issue S → Stamp S.Word
  | .rows st _ _ => st
  | .record st _ => st

/-- The digest the signature is over: the head of the rows' commitment, or the record's digest. -/
def Issue.digest (schedule : S.Word) : Issue S → S.Word
  | .rows st wiring rs => S.head st schedule wiring (S.commit rs)
  | .record _ digest => digest

/-- The attester's device: what it signed under each key, and the rows it saw at each stamp. -/
structure Device (S : Scheme) where
  issued : S.Key → Issue S → Prop
  seen : Stamp S.Word → List (List Bool)

/-- **A break**, exhibited: a signature that verifies under a listed key on a digest the attester did
    not sign under that stamp; a record's digest the attester signed that is a rows head; or two
    heads of one stamp with one digest. -/
inductive Break (D : Device S) (p : Params S) : Prop where
  | forged (e : Entry S) (st : Stamp S.Word) (dg : S.Word) (sig : S.Sig) (listed : e ∈ p.entries)
      (verifies : S.verify e.key st dg sig = true)
      (unsigned : ¬∃ x, D.issued e.key x ∧ x.stamp = st ∧ x.digest p.schedule = dg)
  | crossed (e : Entry S) (st : Stamp S.Word) (wiring root : S.Word) (listed : e ∈ p.entries)
      (signed : D.issued e.key (.record st (S.head st p.schedule wiring root)))
  | collided (st : Stamp S.Word) (w r w' r' : S.Word)
      (same : S.head st p.schedule w r = S.head st p.schedule w' r') (differ : ¬(w = w' ∧ r = r'))

/-- The attester signed rows of this direction and window whose commitment is the root the
    registration names under that window's domain. -/
def Attested (D : Device S) (p : Params S) (e : Entry S) (w : Nat) (reg : S.Reg) (d : End) (ρ : Rows S) : Prop :=
  ∃ rows, D.issued e.key (.rows (e.stamp d w) ρ.wiring rows) ∧ S.commit rows = ρ.root ∧
    S.names reg ρ.root (S.domain (e.stamp d w) p.schedule) = true

/-- **The rows clause is the attester's signature of rows the registration names**, or a break. -/
theorem held_attested (D : Device S) {p : Params S} {e : Entry S} (listed : e ∈ p.entries) {w : Nat} {reg : S.Reg}
    {d : End} {ρ : Rows S} (ok : held p e w reg d ρ = true) : Break D p ∨ Attested D p e w reg d ρ := by
  simp only [held, Bool.and_eq_true] at ok
  refine Classical.byCases (fun signed : ∃ x, D.issued e.key x ∧ x.stamp = e.stamp d w ∧
      x.digest p.schedule = S.head (e.stamp d w) p.schedule ρ.wiring ρ.root => ?_)
    fun unsigned => .inl (.forged e _ _ _ listed ok.1 unsigned)
  obtain ⟨x, issued, st, dg⟩ := signed
  cases x with
  | rows st' wiring rows =>
    obtain rfl : st' = e.stamp d w := st
    refine Classical.byCases (fun same : wiring = ρ.wiring ∧ S.commit rows = ρ.root => ?_)
      fun differ => .inl (.collided (e.stamp d w) wiring (S.commit rows) ρ.wiring ρ.root dg differ)
    exact .inr ⟨rows, same.1 ▸ issued, same.2, ok.2⟩
  | record st' digest =>
    obtain rfl : st' = e.stamp d w := st
    obtain rfl : digest = S.head (e.stamp d w) p.schedule ρ.wiring ρ.root := dg
    exact .inl (.crossed e _ _ _ listed issued)

theorem entryAt_mem {p : Params S} {w : Nat} {e : Entry S} (at_ : entryAt p w = some e) : e ∈ p.entries :=
  (List.mem_filter.mp (List.mem_of_getLast? at_)).1

theorem windowsFrom_at {p : Params S} (regs : List S.Reg) : ∀ (w : Nat) (xs : List (Phase S)) (as : List (Answer S)),
    windowsFrom p w regs xs as = true → ∀ (i : Nat) (reg : S.Reg), regs[i]? = some reg →
      ∃ x a, xs[i]? = some x ∧ as[i]? = some a ∧ window p (w + i) reg x a = true := by
  induction regs with
  | nil => intro _ _ _ _ i reg at_; simp at at_
  | cons r regs ih =>
    intro w xs as ok i reg at_
    rcases xs with _ | ⟨x, xs⟩
    · simp [windowsFrom] at ok
    rcases as with _ | ⟨a, as⟩
    · simp [windowsFrom] at ok
    simp only [windowsFrom, Bool.and_eq_true] at ok
    cases i with
    | zero =>
      obtain rfl : r = reg := by simpa using at_
      exact ⟨x, a, rfl, rfl, ok.1⟩
    | succ i =>
      obtain ⟨x', a', hx, ha, hw⟩ := ih (w + 1) xs as ok.2 i reg (by simpa using at_)
      exact ⟨x', a', by simpa using hx, by simpa using ha, by rw [show w + (i + 1) = w + 1 + i by omega]; exact hw⟩

/-- **What an accepted period holds of each window's traffic.** For the window's registration: the
    window picks a listed entry, the report has rows for ingress and for egress, and for each the
    attester signed, under that entry's key and session and that window, rows whose commitment the
    registration names under the window's domain; or a break. ONE execution; error 0. -/
theorem attested (D : Device S) {p : Params S} {d : Declaration S} {r : List (Phase S)} {a : Answers S}
    (ok : accepts p d r a = true) {i : Nat} {reg : S.Reg} (at_ : d.windows[i]? = some reg) :
    ∃ e x ri ro, entryAt p (p.first + i) = some e ∧ r[i]? = some x ∧ x.rows = [ri, ro] ∧
      (Break D p ∨ Attested D p e (p.first + i) reg .ingress ri) ∧
      (Break D p ∨ Attested D p e (p.first + i) reg .egress ro) := by
  simp only [accepts, Bool.and_eq_true] at ok
  obtain ⟨x, _, hx, _, win⟩ := windowsFrom_at _ _ _ _ ok.1.2 i reg at_
  simp only [window, Option.any_eq_true, Bool.and_eq_true] at win
  obtain ⟨e, he, ⟨_, rows⟩, _⟩ := win
  split at rows
  · rename_i ri ro eq
    simp only [Bool.and_eq_true] at rows
    exact ⟨e, x, ri, ro, he, hx, eq, held_attested D (entryAt_mem he) rows.1, held_attested D (entryAt_mem he) rows.2⟩
  · cases rows

end Constructions.Network
