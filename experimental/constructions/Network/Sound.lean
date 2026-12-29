import constructions.Network.Protocol
import constructions.Common.Break
import security.Proofs.Protocols.Strategy

/-! What an accepted run establishes, for any prover: ONE execution, with the attester's device
    named and each failure of a primitive returned as a break computed from the run. -/
set_option autoImplicit false
namespace Constructions.Network
open Rounds Rounds.Execution Common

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

/-- It is the record of this stamp with this digest. -/
def Issue.recorded (st : Stamp S.Word) (digest : S.Word) : Issue S → Bool
  | .record st' digest' => st' == st && digest' == digest
  | .rows .. => false

/-- The rows head of a stamp, as a hash of the wiring and the root. -/
def headOf (S : Scheme) (schedule : S.Word) (st : Stamp S.Word) (x : S.Word × S.Word) : S.Word :=
  S.head st schedule x.1 x.2

/-- The key signed this digest under this stamp. -/
def Attester.Signed (D : Attester S) (schedule : S.Word) (key : S.Key) (m : Stamp S.Word × S.Word) : Prop :=
  (D.issued key).any (·.over schedule m.1 m.2) = true

instance (D : Attester S) (schedule : S.Word) (key : S.Key) (m : Stamp S.Word × S.Word) :
    Decidable (D.Signed schedule key m) := inferInstanceAs (Decidable (_ = true))

/-- **A break of the attester's signatures**: a forgery, on a digest its device did not sign; a rows head
    its device signed as a record's digest, which is neither a forgery nor a collision; or a collision of
    the rows head at one stamp. -/
inductive Break (D : Attester S) (schedule : S.Word) where
  | forged (b : Forgery (fun key (m : Stamp S.Word × S.Word) sig => S.verify key m.1 m.2 sig = true) (D.Signed schedule))
  | crossed (key : S.Key) (st : Stamp S.Word) (wiring root : S.Word)
      (recorded : (D.issued key).any (·.recorded st (S.head st schedule wiring root)) = true)
  | collided (st : Stamp S.Word) (c : HashCollision (headOf S schedule st))

/-- These rows' head and another of the device's of one stamp, where they are a collision. -/
def Issue.collision (schedule : S.Word) (st : Stamp S.Word) (ρ : Rows S) : Issue S → Option (HashCollision (headOf S schedule st))
  | .rows st' wiring rs =>
    if st' = st then HashCollision.find (headOf S schedule st) [(wiring, S.commit rs)] [(ρ.wiring, ρ.root)] else none
  | .record .. => none

/-- **The finder of the attester's break**, on these rows of the report and the device's transcript: none
    where the device signed rows with their wiring and root; else what it signed on their head, beside
    them; else their own signature, if it verifies. -/
def Attester.broken (D : Attester S) (p : Params S) (e : Entry S) (w : Nat) (d : End) (ρ : Rows S) :
    Option (Break D p.schedule) :=
  let st := e.stamp d w
  let digest := S.head st p.schedule ρ.wiring ρ.root
  if (D.issued e.key).any (·.commits st ρ) then none else
  if h : (D.issued e.key).any (·.recorded st digest) = true then some (.crossed e.key st ρ.wiring ρ.root h) else
  match (D.issued e.key).findSome? (·.collision p.schedule st ρ) with
  | some c => some (.collided st c)
  | none =>
    if h : S.verify e.key st digest ρ.signature = true ∧ ¬D.Signed p.schedule e.key (st, digest) then
      some (.forged ⟨e.key, (st, digest), ρ.signature, h.1, h.2⟩) else none

/-- Rows whose signature verifies, and which the device did not sign, make the finder return a break. -/
theorem Attester.broken_isSome (D : Attester S) {p : Params S} {e : Entry S} {w : Nat} {d : End} {ρ : Rows S}
    (verifies : S.verify e.key (e.stamp d w) (S.head (e.stamp d w) p.schedule ρ.wiring ρ.root) ρ.signature = true)
    (unsigned : ¬(D.issued e.key).any (·.commits (e.stamp d w) ρ) = true) : (D.broken p e w d ρ).isSome = true := by
  unfold Attester.broken
  simp only [unsigned, Bool.false_eq_true, ↓reduceIte]
  split
  · rfl
  rename_i record
  split
  · rfl
  rename_i collision
  refine Option.isSome_dite.mpr ⟨verifies, fun signed => ?_⟩
  obtain ⟨x, mem, is⟩ := List.any_eq_true.mp signed
  simp only [Issue.over, Bool.and_eq_true, beq_iff_eq] at is
  cases x with
  | record st digest =>
    exact record (List.any_eq_true.mpr ⟨_, mem, by simpa [Issue.recorded, Issue.stamp, Issue.digest] using is⟩)
  | rows st wiring rows =>
    obtain ⟨rfl, same⟩ := is
    have none := List.findSome?_eq_none_iff.mp collision _ mem
    simp only [Issue.collision, ↓reduceIte] at none
    refine Option.isSome_iff_ne_none.mp (HashCollision.find_isSome (x := (wiring, S.commit rows))
      (List.mem_singleton.mpr rfl) (List.mem_singleton.mpr rfl) (fun eq => ?_) same) none
    exact unsigned (List.any_eq_true.mpr ⟨_, mem, by simpa [Issue.commits] using eq⟩)

/-- The break is of these rows, under this key and stamp: their own head and signature; or their head as
    a record the device signed; or their head beside that of rows the device signed. -/
def Break.Of {D : Attester S} {schedule : S.Word} (key : S.Key) (st : Stamp S.Word) (ρ : Rows S) : Break D schedule → Prop
  | .forged b => b.key = key ∧ b.message = (st, S.head st schedule ρ.wiring ρ.root) ∧ b.signature = ρ.signature
  | .crossed key' st' wiring root _ => key' = key ∧ st' = st ∧ wiring = ρ.wiring ∧ root = ρ.root
  | .collided st' c => st' = st ∧ c.right = (ρ.wiring, ρ.root) ∧
      ∃ rows, .rows st c.left.1 rows ∈ D.issued key ∧ S.commit rows = c.left.2

/-- What the finder returns is a break of the report's rows. -/
theorem Attester.broken_mem (D : Attester S) {p : Params S} {e : Entry S} {w : Nat} {d : End} {ρ : Rows S}
    {b : Break D p.schedule} (found : D.broken p e w d ρ = some b) : b.Of e.key (e.stamp d w) ρ := by
  unfold Attester.broken at found
  dsimp only at found
  split at found
  · cases found
  split at found
  · cases found; exact ⟨rfl, rfl, rfl, rfl⟩
  split at found
  · rename_i c is
    cases found
    obtain ⟨x, mem, is⟩ := List.exists_of_findSome?_eq_some is
    cases x with
    | record => cases is
    | rows st wiring rows =>
      simp only [Issue.collision] at is
      split at is
      · rename_i at_
        subst at_
        obtain ⟨left, right⟩ := (HashCollision.find_mem is).imp List.mem_singleton.mp List.mem_singleton.mp
        exact ⟨rfl, right, rows, by rw [left]; exact mem, by rw [left]⟩
      · cases is
  · split at found
    · cases found; exact ⟨rfl, rfl, rfl⟩
    · cases found

/-- The attester signed rows of this direction and window whose commitment is the root the
    registration names under that window's domain. -/
def Attested (D : Attester S) (p : Params S) (e : Entry S) (w : Nat) (reg : S.Reg) (d : End) (ρ : Rows S) : Prop :=
  ∃ rows, .rows (e.stamp d w) ρ.wiring rows ∈ D.issued e.key ∧ S.commit rows = ρ.root ∧
    S.names reg ρ.root (S.domain (e.stamp d w) p.schedule) = true

/-- **The rows clause is the attester's signature of rows the registration names**, or the finder returns
    the break these rows give. -/
theorem held_attested (D : Attester S) {p : Params S} {e : Entry S} {w : Nat} {reg : S.Reg} {d : End} {ρ : Rows S}
    (ok : held p e w reg d ρ = true) : (D.broken p e w d ρ).isSome = true ∨ Attested D p e w reg d ρ := by
  simp only [held, Bool.and_eq_true] at ok
  by_cases signed : (D.issued e.key).any (·.commits (e.stamp d w) ρ) = true
  · obtain ⟨x, mem, is⟩ := List.any_eq_true.mp signed
    cases x with
    | record => cases is
    | rows st wiring rows =>
      simp only [Issue.commits, Bool.and_eq_true, beq_iff_eq] at is
      obtain ⟨⟨rfl, rfl⟩, root⟩ := is
      exact .inr ⟨rows, mem, root, ok.2⟩
  · exact .inl (D.broken_isSome ok.1 signed)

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
    names under the window's domain; or the finder returns the break the report's rows give. ONE execution; error 0. -/
theorem attested (D : Attester S) {p : Params S} {d : Declaration S} {r : List (Phase S)} {a : Answers S}
    (ok : accepts p d r a = true) {i : Nat} {reg : S.Reg} (at_ : d.windows[i]? = some reg) :
    ∃ e x ri ro, entryAt p (p.first + i) = some e ∧ r[i]? = some x ∧ x.rows = [ri, ro] ∧
      ((D.broken p e (p.first + i) .ingress ri).isSome = true ∨ Attested D p e (p.first + i) reg .ingress ri) ∧
      ((D.broken p e (p.first + i) .egress ro).isSome = true ∨ Attested D p e (p.first + i) reg .egress ro) := by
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
