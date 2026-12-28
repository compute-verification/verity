import verity.protocols.accounting.memory.PoUS
import security.Proofs.Protocols.Execution
import verity.protocols.Encoding
import Proofs.Constructions.Pous.Verifier

/-!
# PoUS, the algorithm: Core's timed probes, then the deployed check

`Rounds.pous` is the timed part, unchanged. The deployed verifier takes no part in it: it reads the attester's signed
record of the session, which the prover relays. So the graph is Core's probes followed by the relay, and the verifier's
test is the deployed `RunProtocol.check`:

    header   = attester.commit()                        -- the coin tree's root over all addresses, kept by the attester
    for i:     address i = attester.challenge()         -- Rounds.pous
               reply i   = prover.answer(address i)
               attester reads its clock
    record   = attester.sign()                          -- the session it recorded, and the coins' openings
    evidence = prover.relay(header, record)
    verifier.check(declaration, evidence)

`Boundary` is how each message is a value the deployed code reads. `pous_accepted` gives an accepted run's messages, in
order, with the deployed check accepting the declaration and the evidence they decode to.
-/

set_option autoImplicit false

namespace Verity.Constructions.Pous

open Rounds Rounds.Execution
open PousVerifier MemoryAttester

/-- What is declared before the session: the check's parameters (the point, the session id, the trusted keys) and
setup's public outputs, the root of the encoded memory among them. -/
structure Declaration where
  params : RunProtocol.Params
  setup : SetupProtocol.Public

/-- Each message of the graph as the deployed code's value. -/
structure Boundary where
  declaration : Message → Option Declaration
  header : Message → Option ChallengePhaseCommitment
  address : Message → Option ℕ
  block : Message → Option ByteArray
  evidence : Message → Option RunProtocol.Evidence

/-- An outcome's bit. -/
def accepted {P Q : Type} : Core.Outcome P Q → Bool
  | .accept .. => true
  | _ => false

theorem accepted_iff {P Q : Type} {o : Core.Outcome P Q} : accepted o = true ↔ ∃ x y, o = .accept x y := by
  cases o <;> simp [accepted]

/-- The attester's own test of a probe, on its two clock readings: the reply has a block's size and came by the
declared limit. It holds no encoded memory, so it compares the reply with nothing. -/
def Boundary.timely (B : Boundary) (clock : ℕ × ℕ) : List Message → Bool
  | [d, _, r] => (B.declaration d).any fun D => (B.block r).any fun b =>
      b.size == D.params.point.params.blockBytes && decide (clock.1 ≤ clock.2) &&
        decide (clock.2 ≤ clock.1 + D.params.point.limitNs)
  | _ => false

/-- The verifier's test: Core's conjunction of the attester's bits is true, and the deployed check accepts the decoded
declaration and evidence. -/
def Boundary.accepts (B : Boundary) : List Message → Bool
  | [d, b, e] => b == [true] && (B.declaration d).any fun D => (B.evidence e).any fun e => accepted (verify D.params D.setup e)
  | _ => false

variable {I : Inputs} {X : Type}

/-- **PoUS**: Core's timed probes between the attester's commitment to its addresses and the relay of its record. The
verifier's last test reads the declaration, Core's verdict on the probes and the evidence. -/
def graph (B : Boundary) (k : ℕ) (p w v : Party) (witness : I p X) (header record : I w Message)
    (address : Fin k → I w Message × ℕ) (clock : Fin k → I w (ℕ × ℕ)) (read : X → Message → Option Message)
    (relay : X → Message → Message → Option Message) : Graph I 1 :=
  .step (.source w header id) #v[] <|
  ((Rounds.pous p w v k witness address clock read fun _ => B.timely).rewire fun _ => (0 : Fin 2)).plug <|
  Dataflow.rewire (f := fun i : Fin 3 => if h : i.val < 2 then Sum.inl ⟨i.val, h⟩ else Sum.inr ()) <|
  .step ⟨w, .ask record, fun r _ => some r⟩ #v[1] <|
  .step (.reply₂ p witness relay) #v[1, 3] <|
  .step (.test v B.accepts) #v[0, 2, 4] (.ret fun _ => 5)

/-! ## One probe -/

/-- What one probe delivered, and the attester's reading of its clock. An absent message is a refusal, or a turn that
was not reached because an earlier message of the probe is absent. -/
structure Probe (Y : Type) where
  address : Option Message
  reply : Option Message
  clock : Option Y
  passed : Option Message

/-- A probe's three turns: the attester's address, the prover's reply on that address alone, the attester's test. -/
def Probe.log {Y : Type} (q : Probe Y) (p w : Party) (d : Message) (n : Fin 3 → ℕ) : Log :=
  [.turn (n 0) w (some [d]) q.address,
   .turn (n 1) p ([q.address].mapM id) q.reply,
   .turn (n 2) w ([some d, q.address, q.reply].mapM id) q.passed]

/-- Where a probe's values come from: the address is the attester's own input at its width, the reply the prover's, made
once the address is there, and the clock the attester's own reading, made once the reply is there. -/
structure Probe.From {Y : Type} (q : Probe Y) (a : Answers I) {w : Party} (address : I w Message × ℕ)
    (clock : I w Y) (timely : Y → List Message → Bool) (d : Message) (n : Fin 3 → ℕ) : Prop where
  address : ∀ m, q.address = some m → a.input (n 0) address.1 = some m ∧ m.length = address.2
  reply : ∀ r, q.reply = some r → q.address.isSome ∧ a.reply (n 1) = some r
  clock : ∀ y, q.clock = some y → q.reply.isSome ∧ a.input (n 2) clock = some y
  passed : q.passed = q.clock.bind fun y => ([some d, q.address, q.reply].mapM id).map fun xs => [timely y xs]

/-- A numbered step's turn: it reads its arguments in the scope, and the rest runs in the scope with its reply appended. -/
theorem played_step {a : Answers I} {i n : ℕ} {O : Type} {op : Action I n} {args : Vector (Fin i) n}
    {rest : Dataflow (Action I) WireFn (Fin (i + 1)) O} {x : Fin i → Option Message} {h : Log}
    {y : O → Option Message} (ran : Played a (Dataflow.step op args rest) x h y) :
    ∃ j tail, h = .turn j op.party ((List.ofFn (x ∘ args.get)).mapM id)
        (answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) :: tail ∧
      Played a rest (fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) tail y := by
  obtain ⟨j, tail, rfl, r⟩ := Played.step.mp ran
  refine ⟨j, tail, rfl, ?_⟩
  have r := Played.rewire.mp r
  have e : ((Sum.elim x fun _ => answer a j op ((List.ofFn (x ∘ args.get)).mapM id)) ∘ fun k : Fin (i + 1) =>
      if lt : k.val < i then Sum.inl ⟨k.val, lt⟩ else Sum.inr ()) = fun k => if lt : k.val < i then x ⟨k.val, lt⟩
        else answer a j op ((List.ofFn (x ∘ args.get)).mapM id) := by
    funext k
    simp only [Function.comp]
    split <;> rfl
  exact e ▸ r

/-- Bodies that carry nothing run one after another, each on its own item, each with a log of its own. -/
theorem played_bodies {a : Answers I} {X Y : Type} : ∀ {n : ℕ}
    {body : Fin n → Dataflow (Action I) WireFn (Empty ⊕ X) (Empty ⊕ Y)}
    {x : Dataflow.Batch Empty n X → Option Message} {h : Log} {y : Dataflow.Batch Empty n Y → Option Message},
    Played a (Dataflow.unrollLoop body) x h y → ∃ l : Fin n → Log, h = (List.ofFn l).flatten ∧
      ∀ i, Played a (body i) (Sum.elim Empty.elim fun b => x (.inr (i, b))) (l i)
        (Sum.elim Empty.elim fun b => y (.inr (i, b)))
  | 0, _, _, _, _, ran => by
    obtain ⟨-, rfl⟩ := Played.ret.mp ran
    exact ⟨Fin.elim0, rfl, fun i => i.elim0⟩
  | n + 1, body, x, h, y, ran => by
    obtain ⟨l0, t0, z0, rfl, r0, ran⟩ := Played.plug ran
    obtain ⟨l1, t1, z1, rfl, r1, ran⟩ := Played.plug ran
    obtain ⟨hy, rfl⟩ := Played.ret.mp ran
    obtain ⟨l, rfl, hl⟩ := played_bodies (Played.rewire.mp r1)
    have r0 := Played.rewire.mp r0
    refine ⟨fun i => Fin.cases l0 l i, by simp [List.ofFn_succ], fun i => ?_⟩
    refine Fin.cases ?_ (fun i => ?_) i
    · have ex : (x ∘ Sum.map id fun b => (0, b)) = Sum.elim Empty.elim fun b => x (.inr (0, b)) := by
        funext b; rcases b with b | b
        · exact b.elim
        · rfl
      have ey : z0 = Sum.elim Empty.elim fun b => y (.inr (0, b)) := by
        funext b; rcases b with b | b
        · exact b.elim
        · exact congrFun hy (.inr (0, b))
      exact ex ▸ ey ▸ r0
    · have ey : (fun b => z1 (.inr (i, b))) = fun b => y (.inr (i.succ, b)) :=
        funext fun b => congrFun hy (.inr (i.succ, b))
      exact ey ▸ hl i

/-- **A run of `Rounds.pous` is its probes in order**, against any prover: an address goes out only once the turns of
every earlier probe are over, and the two conjunctions follow the last. -/
theorem pous_played {Y : Type} {p w v : Party} {k : ℕ} {witness : I p X} {address : Fin k → I w Message × ℕ}
    {clock : Fin k → I w Y} {read : X → Message → Option Message} {timely : Fin k → Y → List Message → Bool}
    {a : Answers I} (hp : p = a.prover) (hw : w ≠ a.prover) (hv : v ≠ a.prover) {d : Message} {h : Log}
    {out : Unit → Option Message}
    (ran : Played a (Rounds.pous p w v k witness address clock read timely) (fun _ => some d) h out) :
    ∃ (q : Fin k → Probe Y) (n : Fin k → Fin 3 → ℕ) (i j : ℕ) (all : Option Message),
      h = (List.ofFn fun i => (q i).log p w d (n i)).flatten ++
        [.turn i w ((List.ofFn fun i => (q i).passed).mapM id) all, .turn j v ([all].mapM id) (out ())] ∧
      (∀ i, (q i).From a (address i) (clock i) (timely i) d (n i)) ∧
      all = ((List.ofFn fun i => (q i).passed).mapM id).bind andBits ∧ out () = all.bind fun x => andBits [x] := by
  subst hp
  have hwb : (w == a.prover) = false := beq_eq_false_iff_ne.mpr hw
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold Rounds.pous at ran
  obtain ⟨l, t, z, rfl, body, last⟩ := Played.plug ran
  clear ran
  obtain ⟨i, t1, rfl, last1⟩ := Played.step.mp last
  obtain ⟨j, t2, rfl, last2⟩ := Played.step.mp last1
  obtain ⟨rfl, rfl⟩ := Played.ret.mp last2
  clear last last1 last2
  obtain ⟨l0, _, z', rfl, body1, last⟩ := Played.plug (Played.unroll.mpr (Played.rewire.mp body))
  obtain ⟨hz, rfl⟩ := Played.ret.mp last
  obtain ⟨l, rfl, hl⟩ := played_bodies (Played.rewire.mp body1)
  have one : ∀ i, ∃ (q : Probe Y) (n : Fin 3 → ℕ), l i = q.log a.prover w d n ∧ z (i, ()) = q.passed ∧
      q.From a (address i) (clock i) (timely i) d n := by
    intro i
    obtain ⟨l0, _, z0, e, r, last⟩ := Played.plug (Played.unroll.mp (hl i))
    obtain ⟨hz0, rfl⟩ := Played.ret.mp last
    obtain ⟨i0, t0, rfl, r0⟩ := played_step (Played.rewire.mp r)
    generalize h0 : answer a i0 _ _ = m0 at r0 e
    obtain ⟨i1, t1, rfl, r1⟩ := played_step r0
    generalize h1 : answer a i1 _ _ = m1 at r1 e
    obtain ⟨i2, t2, rfl, r2⟩ := played_step r1
    generalize h2 : answer a i2 _ _ = m2 at r2 e
    obtain ⟨hz1, rfl⟩ := Played.ret.mp r2
    clear r r0 r1 r2
    refine ⟨⟨m0, m1, ([some d, m0, m1].mapM id).bind fun _ => a.input i2 (clock i), m2⟩,
      fun | 0 => i0 | 1 => i1 | 2 => i2, ?_, ?_, ?_⟩
    · simpa [Probe.log, List.ofFn_succ, Vector.get, Action.challenge, Action.reply, Action.ofFn] using e
    · exact ((congrFun hz (i, ())).symm.trans (congrFun hz0 (.inr ())).symm).trans (congrFun hz1 ()).symm
    · clear hl last body body1 e hz0 hz1 hz
      simp +decide [List.ofFn_succ, Vector.get] at h0 h1 h2
      subst h2
      cases m0 <;> cases m1 <;>
        simp [answer, hwb, Action.challenge, Action.reply, Action.ofFn, Action.respond, PrivateInput.respond] at h0 h1 ⊢
      · exact ⟨fun _ hm => (nomatch hm), fun _ hr => (nomatch hr), fun _ hy => (nomatch hy), rfl⟩
      all_goals
        change Option.bind (a.input i0 (address i).1) _ = _ at h0
        obtain ⟨s, e0, h0⟩ := Option.bind_eq_some_iff.mp h0
        split at h0 <;> cases h0
      · exact ⟨fun _ hm => by cases hm; exact ⟨e0, ‹_›⟩, fun _ hr => (nomatch hr), fun _ hy => (nomatch hy), rfl⟩
      · exact ⟨fun _ hm => by cases hm; exact ⟨e0, ‹_›⟩, fun _ hr => by cases hr; exact ⟨rfl, h1⟩,
          fun _ hy => ⟨rfl, hy⟩, rfl⟩
  have hs := fun i => (one i).choose_spec.choose_spec
  have e1 : List.ofFn l = List.ofFn fun i => (one i).choose.log a.prover w d (one i).choose_spec.choose :=
    congrArg _ (funext fun i => (hs i).1)
  have e2 : List.ofFn ((Sum.elim (fun _ => some d) z : Fin 1 ⊕ (Fin k × Unit) → Option Message) ∘
      fun i => Sum.inr (i, ())) = List.ofFn fun i => (one i).choose.passed :=
    congrArg _ (funext fun i => (hs i).2.1)
  refine ⟨fun i => (one i).choose, fun i => (one i).choose_spec.choose, i, j, answer a i (Action.all w (n := k))
    ((List.ofFn fun i => (one i).choose.passed).mapM id), ?_, fun i => (hs i).2.2, ?_, ?_⟩
  · rw [List.append_nil, e1, ← e2]
    rfl
  · simp [answer, hwb, Action.all, Action.respond, PrivateInput.respond]
    rfl
  · simp [answer, hwb, hvb, Action.all, Action.respond, PrivateInput.respond, e2]
    generalize (List.ofFn fun i => (one i).choose.passed).mapM (m := Option) id = M
    cases M with
    | none => rfl
    | some xs =>
      show ((andBits xs).bind fun d => some [d]).bind andBits = (andBits xs).bind fun x => andBits [x]
      cases andBits xs <;> rfl

/-! ## The whole run -/

/-- The messages of a run, in the order sent. -/
structure Transcript (k : ℕ) where
  declaration : Message
  header : Message
  probes : Fin k → Probe (ℕ × ℕ)
  record : Message
  evidence : Message

/-- The run's deliveries, `n` and `i` its turn numbers. The prover's turn in probe `j` reads address `j`; the header,
which commits to the later addresses, reaches it only at its last turn. -/
def Transcript.log {k : ℕ} (t : Transcript k) (p w v : Party) (n : Fin k → Fin 3 → ℕ) (i : Fin 6 → ℕ)
    (all : Option Message) : Log :=
  .turn (i 0) w (some []) (some t.header) ::
    ((List.ofFn fun j => (t.probes j).log p w t.declaration (n j)).flatten ++
      [.turn (i 1) w ((List.ofFn fun j => (t.probes j).passed).mapM id) all, .turn (i 2) v ([all].mapM id) (some [true]),
       .turn (i 3) w (some [t.header]) (some t.record),
       .turn (i 4) p (some [t.header, t.record]) (some t.evidence),
       .turn (i 5) v (some [t.declaration, [true], t.evidence]) (some [true])])

/-- The deployed check accepted the run's declaration and evidence, as `D` and `e`. -/
structure Transcript.Checked {k : ℕ} (t : Transcript k) (B : Boundary) (D : Declaration) (e : RunProtocol.Evidence) :
    Prop where
  declaration : B.declaration t.declaration = some D
  evidence : B.evidence t.evidence = some e
  accept : verify D.params D.setup e = .accept (RunProtocol.certify D.params.point) D.params.point

theorem Boundary.checked {B : Boundary} {k : ℕ} {t : Transcript k} {b : Message}
    (h : B.accepts [t.declaration, b, t.evidence] = true) : b = [true] ∧ ∃ D e, t.Checked B D e := by
  obtain ⟨hb, h⟩ := Bool.and_eq_true_iff.1 h
  refine ⟨beq_iff_eq.1 hb, ?_⟩
  obtain ⟨D, hD, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨e, he, h⟩ := (Option.any_eq_true _ _).1 h
  obtain ⟨out, prof, h⟩ := accepted_iff.1 h
  obtain ⟨-, rfl, rfl⟩ := (verify_iff _ _ _ _ _).1 h
  exact ⟨D, e, hD, he, h⟩

theorem mapM_some {α : Type} : ∀ {l : List (Option α)} {xs : List α}, l.mapM id = some xs → l = xs.map some
  | [], xs, h => by cases h; rfl
  | x :: l, xs, h => by
    cases x with
    | none => simp at h
    | some x =>
      obtain ⟨ys, hy, rfl⟩ : ∃ ys, l.mapM id = some ys ∧ xs = x :: ys := by
        simp only [List.mapM_cons, id] at h
        cases hl : l.mapM id <;> simp_all
      simp [mapM_some hy]

/-- Core's conjunction is true only when every probe passed. -/
theorem passed_of_andBits {k : ℕ} {q : Fin k → Option Message}
    (h : (((List.ofFn q).mapM id).bind andBits).bind (fun x => andBits [x]) = some [true]) :
    (∀ j, q j = some [true]) ∧ ((List.ofFn q).mapM id).bind andBits = some [true] := by
  have and1 : ∀ {xs : List Message}, andBits xs = some [true] → ∀ x ∈ xs, x = [true] := by
    intro xs hx x hm
    unfold andBits at hx
    split at hx
    · simp only [Option.some.injEq, List.cons.injEq, and_true, Bool.and_eq_true, Bool.not_eq_true',
        List.isEmpty_eq_false_iff, List.all_eq_true, beq_iff_eq] at hx
      exact hx.2 x hm
    · cases hx
  cases hb : ((List.ofFn q).mapM id).bind andBits with
  | none => rw [hb] at h; cases h
  | some b =>
    rw [hb] at h
    have hb1 : b = [true] := and1 h b (by simp)
    subst hb1
    obtain ⟨xs, hxs, hand⟩ := Option.bind_eq_some_iff.1 hb
    have e := mapM_some hxs
    refine ⟨fun j => ?_, rfl⟩
    have hj : (List.ofFn q)[j.val]? = some (q j) := by simp
    rw [e, List.getElem?_map] at hj
    obtain ⟨x, hx, hqx⟩ := Option.map_eq_some_iff.1 hj
    rw [← hqx, and1 hand x (List.mem_of_getElem? hx)]

/-- **An accepted run of the graph is an accepted run of PoUS**, against any prover: its messages went out in the order
of `Transcript.log`, the attester's are its own inputs and the others the prover's replies, and the deployed check
accepted the declaration and the evidence. -/
theorem pous_accepted {B : Boundary} {k : ℕ} {p w v : Party} {witness : I p X} {header record : I w Message}
    {address : Fin k → I w Message × ℕ} {clock : Fin k → I w (ℕ × ℕ)} {read : X → Message → Option Message}
    {relay : X → Message → Message → Option Message} {a : Answers I} (hp : p = a.prover) (hw : w ≠ a.prover)
    (hv : v ≠ a.prover) {d : Message} {h : Log} {out : Unit → Option Message}
    (ran : Played a (graph B k p w v witness header record address clock read relay) (fun _ => some d) h out)
    (yes : out () = some [true]) :
    ∃ (t : Transcript k) (n : Fin k → Fin 3 → ℕ) (i : Fin 6 → ℕ),
      t.declaration = d ∧ h = t.log p w v n i (some [true]) ∧ a.input (i 0) header = some t.header ∧
      (∀ j, (t.probes j).From a (address j) (clock j) B.timely d (n j)) ∧ a.input (i 3) record = some t.record ∧
      a.reply (i 4) = some t.evidence ∧ (∀ j, (t.probes j).passed = some [true]) ∧ ∃ D e, t.Checked B D e := by
  subst hp
  have hwb : (w == a.prover) = false := beq_eq_false_iff_ne.mpr hw
  have hvb : (v == a.prover) = false := beq_eq_false_iff_ne.mpr hv
  unfold graph at ran
  obtain ⟨i0, t0, rfl, r0⟩ := played_step ran
  generalize h0 : answer a i0 _ _ = m0 at r0
  obtain ⟨l, t1, z, rfl, probes, rest⟩ := Played.plug r0
  have probes : Played a (Rounds.pous a.prover w v k witness address clock read fun _ => B.timely) (fun _ => some d) l z :=
    Played.rewire.mp probes
  obtain ⟨q, n, i1, i2, all, rfl, hq, hall, hout⟩ := pous_played rfl hw hv probes
  obtain ⟨i3, t3, rfl, r3⟩ := played_step (Played.rewire.mp rest)
  generalize hb : z () = b at r3
  generalize h3 : answer a i3 _ _ = m3 at r3
  obtain ⟨i4, t4, rfl, r4⟩ := played_step r3
  generalize h4 : answer a i4 _ _ = m4 at r4
  obtain ⟨i5, t5, rfl, r5⟩ := played_step r4
  generalize h5 : answer a i5 _ _ = m5 at r5
  obtain ⟨rfl, rfl⟩ := Played.ret.mp r5
  clear ran r0 probes rest r3 r4 r5
  simp +decide [List.ofFn_succ, Vector.get] at h0 h3 h4 h5 yes ⊢
  subst yes
  cases m0 <;> cases m3 <;> cases m4 <;>
    simp [answer, hvb, hwb, Action.test, Action.source, Action.reply₂, Action.ofFn, Action.respond,
      PrivateInput.respond] at h0 h3 h4 h5
  rename_i hd rc ev
  cases b with
  | none => rw [hb] at h5; cases h5
  | some bm =>
  rw [hb] at h5
  change some [_] = some [true] at h5
  obtain ⟨rfl, ok⟩ := Boundary.checked (t := ⟨d, hd, q, rc, ev⟩) (by simpa using h5)
  have hz : (((List.ofFn fun i => (q i).passed).mapM id).bind andBits).bind (fun x => andBits [x]) = some [true] := by
    rw [← hall, ← hout, hb]
  have hp := passed_of_andBits hz
  refine ⟨⟨d, hd, q, rc, ev⟩, rfl, n, fun | 0 => i0 | 1 => i1 | 2 => i2 | 3 => i3 | 4 => i4 | 5 => i5, ?_, h0, hq, h3,
    h4, hp.1, ok⟩
  rw [hall, hp.2, hb]
  rfl

end Verity.Constructions.Pous
