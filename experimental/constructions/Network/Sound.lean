import constructions.Network.Protocol
import security.Proofs.Protocols.Strategy

/-! What an accepted run establishes, for any prover: ONE execution, with the attester's device
    named and each failure of a primitive returned as a break computed from the run. -/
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
theorem accepted_run {K : Reader S} {p : Params S} {attester prover v : Party} {seen : I attester X}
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
      simp [test, hr, hd, hx] at h4
    exact ⟨_, _, _, rfl, rfl, rfl, h4⟩

/-- **Any prover.** A prover is any function from what it has been delivered to its next message,
    playing any party but the verifier, the attester included. If its run is accepted, the run is
    the five deliveries in order and the check accepts its report, declaration and answers. -/
theorem accepted {K : Reader S} {p : Params S} {attester prover v : Party} {seen : I attester X}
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

/-- The attester's device: the transcript of what it signed under each key, and the rows it saw at each stamp. -/
structure Attester (S : Scheme) where
  issued : S.Key → List (Issue S)
  seen : Stamp S.Word → List (List Bool)

/-- It is over this digest under this stamp. -/
def Issue.over (schedule : S.Word) (st : Stamp S.Word) (digest : S.Word) (x : Issue S) : Bool :=
  x.stamp == st && x.digest schedule == digest

/-- It is rows of this stamp with the wiring and the root of `ρ`. -/
def Issue.commits (st : Stamp S.Word) (ρ : Rows S) : Issue S → Bool
  | .rows st' wiring rs => st' == st && wiring == ρ.wiring && S.commit rs == ρ.root
  | .record .. => false

/-- **A break, as data**: a signature under a key on a digest; a rows head signed as a record's digest;
    or two rows heads of one stamp. -/
inductive Break (S : Scheme) where
  | forged (key : S.Key) (st : Stamp S.Word) (digest : S.Word) (sig : S.Sig)
  | crossed (key : S.Key) (st : Stamp S.Word) (wiring root : S.Word)
  | collided (st : Stamp S.Word) (wiring root wiring' root' : S.Word)

/-- The test that the data is a break: the signature verifies and its digest is not in the device's
    transcript; the transcript has the record; the two heads differ and have one digest. -/
def Break.holds (D : Attester S) (p : Params S) : Break S → Bool
  | .forged key st digest sig => S.verify key st digest sig && !(D.issued key).any (·.over p.schedule st digest)
  | .crossed key st wiring root => (D.issued key).any fun
    | .record st' digest => st' == st && digest == S.head st p.schedule wiring root
    | .rows .. => false
  | .collided st w r w' r' => S.head st p.schedule w r == S.head st p.schedule w' r' && !(w == w' && r == r')

/-- **The break of these rows of the report**, computed from them and the device's transcript: none where
    the device signed rows with their wiring and root; else what it signed on their head, beside them; else
    their own signature. -/
def Attester.broken (D : Attester S) (p : Params S) (e : Entry S) (w : Nat) (d : End) (ρ : Rows S) : Option (Break S) :=
  let st := e.stamp d w
  let digest := S.head st p.schedule ρ.wiring ρ.root
  if (D.issued e.key).any (·.commits st ρ) then none else
  match (D.issued e.key).find? (·.over p.schedule st digest) with
  | none => some (.forged e.key st digest ρ.signature)
  | some (.record ..) => some (.crossed e.key st ρ.wiring ρ.root)
  | some (.rows _ wiring rows) => some (.collided st wiring (S.commit rows) ρ.wiring ρ.root)

/-- These rows of the report give a break, and it holds. -/
def Attester.Broken (D : Attester S) (p : Params S) (e : Entry S) (w : Nat) (d : End) (ρ : Rows S) : Prop :=
  ∃ b, D.broken p e w d ρ = some b ∧ b.holds D p = true

/-- The attester signed rows of this direction and window whose commitment is the root the
    registration names under that window's domain. -/
def Attested (D : Attester S) (p : Params S) (e : Entry S) (w : Nat) (reg : S.Reg) (d : End) (ρ : Rows S) : Prop :=
  ∃ rows, .rows (e.stamp d w) ρ.wiring rows ∈ D.issued e.key ∧ S.commit rows = ρ.root ∧
    S.names reg ρ.root (S.domain (e.stamp d w) p.schedule) = true

/-- **The rows clause is the attester's signature of rows the registration names**, or the break these
    rows give. -/
theorem held_attested (D : Attester S) {p : Params S} {e : Entry S} {w : Nat} {reg : S.Reg} {d : End} {ρ : Rows S}
    (ok : held p e w reg d ρ = true) : D.Broken p e w d ρ ∨ Attested D p e w reg d ρ := by
  simp only [held, Bool.and_eq_true] at ok
  unfold Attester.Broken Attester.broken
  by_cases signed : (D.issued e.key).any (·.commits (e.stamp d w) ρ) = true
  · obtain ⟨x, mem, is⟩ := List.any_eq_true.mp signed
    cases x with
    | record => cases is
    | rows st wiring rows =>
      simp only [Issue.commits, Bool.and_eq_true, beq_iff_eq] at is
      obtain ⟨⟨rfl, rfl⟩, root⟩ := is
      exact .inr ⟨rows, mem, root, ok.2⟩
  · simp only [signed, Bool.false_eq_true, ↓reduceIte]
    left
    split
    · next none =>
      refine ⟨_, rfl, ?_⟩
      simp only [Break.holds, ok.1, Bool.true_and, Bool.not_eq_true', List.any_eq_false]
      exact List.find?_eq_none.mp none
    · next st digest found =>
      have is := List.find?_some found
      simp only [Issue.over, Issue.stamp, Issue.digest, Bool.and_eq_true, beq_iff_eq] at is
      refine ⟨_, rfl, List.any_eq_true.mpr ⟨_, List.mem_of_find?_eq_some found, ?_⟩⟩
      simp [is.1, is.2]
    · next st wiring rows found =>
      have is := List.find?_some found
      simp only [Issue.over, Issue.stamp, Issue.digest, Bool.and_eq_true, beq_iff_eq] at is
      obtain ⟨rfl, same⟩ := is
      refine ⟨_, rfl, ?_⟩
      simp only [Break.holds, same, beq_self_eq_true, Bool.true_and, Bool.not_eq_true']
      refine Bool.eq_false_iff.mpr fun eq => signed (List.any_eq_true.mpr ⟨_, List.mem_of_find?_eq_some found, ?_⟩)
      simpa [Issue.commits] using eq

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
    window picks an entry, the report has rows for ingress and for egress, and for each the attester
    signed, under that entry's key and session and that window, rows whose commitment the registration
    names under the window's domain; or the report's rows give a break. ONE execution; error 0. -/
theorem attested (D : Attester S) {p : Params S} {d : Declaration S} {r : List (Phase S)} {a : Answers S}
    (ok : accepts p d r a = true) {i : Nat} {reg : S.Reg} (at_ : d.windows[i]? = some reg) :
    ∃ e x ri ro, entryAt p (p.first + i) = some e ∧ r[i]? = some x ∧ x.rows = [ri, ro] ∧
      (D.Broken p e (p.first + i) .ingress ri ∨ Attested D p e (p.first + i) reg .ingress ri) ∧
      (D.Broken p e (p.first + i) .egress ro ∨ Attested D p e (p.first + i) reg .egress ro) := by
  simp only [accepts, Bool.and_eq_true] at ok
  obtain ⟨x, _, hx, _, win⟩ := windowsFrom_at _ _ _ _ ok.1.2 i reg at_
  simp only [window, Option.any_eq_true, Bool.and_eq_true] at win
  obtain ⟨e, he, ⟨_, rows⟩, _⟩ := win
  split at rows
  · rename_i ri ro eq
    simp only [Bool.and_eq_true] at rows
    exact ⟨e, x, ri, ro, he, hx, eq, held_attested D rows.1, held_attested D rows.2⟩
  · cases rows

end Constructions.Network
