module

public import security.Proofs.Protocols.Normalize
public import security.Proofs.Protocols.Strategy
public import security.Proofs.Dataflow
public import evidence.Proofs.Reference.Handler
public import Batteries.Tactic.OpenPrivate
public import Mathlib.Data.List.OfFn

/-!
# What Core's normalized graph delivers, turn by turn

ONE execution of the graph Core compiles from a source interaction (`Normalized.graph`), against any reply table: a
straight line of the source's replies and challenges, then the verdict. `Turns` says what each turn returns;
`graph_turns` is the whole run in that form.
-/

@[expose] public section

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution
open private compile copies padded localWork from verity.protocols.proof.Recursion

variable {I : Inputs} {p v : Party}

/-- A turn of the compiled graph: a challenge with its request and width, or a reply. -/
abbrev Kind (I : Inputs) (v : Party) := Option (I v Message × Nat)

/-- The turns of the graph compiled from `g`, in order. -/
def kinds {A B : Type} (g : Interaction I p v A B) : List (Kind I v) :=
  g.actions.filterMap fun op => match op.2 with
    | .reply .. => some none
    | .challenge slot => some (some slot)
    | .compute _ => none

/-- Whose turn it is. -/
abbrev Kind.party (p : Party) : Kind I v → Party
  | none => p
  | some _ => v

/-- What a turn returns once its arguments arrived: the prover's reply, or the verifier's coins at their width. -/
abbrev Kind.value (a : Answers I) (p : Party) (h : Log) : Kind I v → Option Message
  | none => a.reply (nextTurn h p)
  | some slot => (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2)

/-- The log entry of one turn, played from the log `h`: its value where all its arguments arrived. -/
def Entry (a : Answers I) (p : Party) (h : Log) (e : Delivery) (kind : Kind I v) : Prop :=
  ∃ args, e = .turn (nextTurn h (kind.party p)) (kind.party p) args (args.bind fun _ => kind.value a p h)

/-- **The turns `ks` played from the log `h`** append `seg`: one entry for each, from the log before it. -/
def Turns (a : Answers I) (p : Party) : List (Kind I v) → Log → Log → Prop
  | [], _, seg => seg = []
  | kind :: ks, h, seg => ∃ e rest, seg = e :: rest ∧ Entry a p h e kind ∧ Turns a p ks (h ++ [e]) rest

theorem Turns.append {a : Answers I} : ∀ {ks ks' : List (Kind I v)} {h seg seg' : Log},
    Turns a p ks h seg → Turns a p ks' (h ++ seg) seg' → Turns a p (ks ++ ks') h (seg ++ seg')
  | [], _, _, _, _, one, two => by cases one; simpa using two
  | _ :: _, _, _, _, seg', ⟨e, rest, eq, entry, tail⟩, two => by
    subst eq
    exact ⟨e, rest ++ seg', rfl, entry, tail.append (by simpa using two)⟩

theorem Turns.results_length {a : Answers I} : ∀ {ks : List (Kind I v)} {h seg : Log}, Turns a p ks h seg →
    (results seg).length = ks.length
  | [], _, _, one => by cases one; rfl
  | _ :: _, _, _, ⟨_, _, eq, ⟨_, entry⟩, tail⟩ => by
    subst eq entry
    exact congrArg (· + 1) tail.results_length

/-! ## One step of Core's run -/

theorem play_action (a : Answers I) {X Y : Type} {n : Nat} (op : Action I n) (args : Fin n → X)
    (rest : Dataflow (Instruction (Action I) WireFn) (X ⊕ Unit) Y) (x : X → Option Message) (h : Log) :
    (play a (.letOp (.action op) args rest) x).run h =
      (play a rest (Sum.elim x fun _ => answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))).run
        (h ++ [.turn (nextTurn h op.party) op.party ((List.ofFn (x ∘ args)).mapM id)
          (answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))]) := rfl

theorem play_compute (a : Answers I) {X Y K : Type} {n : Nat} (f : WireFn n K) (args : Fin n → X)
    (rest : Dataflow (Instruction (Action I) WireFn) (X ⊕ K) Y) (x : X → Option Message) (h : Log) :
    ∃ vals : K → Option Message, (play a (.letOp (.compute f) args rest) x).run h = (play a rest (Sum.elim x vals)).run h := by
  unfold play interactFlow
  simp only [Dataflow.foldActions_compute, localResults]
  split <;> exact ⟨_, rfl⟩

theorem play_comp_withInput (a : Answers I) {X Y Z : Type} (g : Dataflow (Instruction (Action I) WireFn) X Y)
    (k : Dataflow (Instruction (Action I) WireFn) (X ⊕ Y) Z) (x : X → Option Message) (h : Log) :
    (play a (k.comp g.withInput) x).run h =
      (play a k (Sum.elim x ((play a g x).run h).1)).run ((play a g x).run h).2 := by
  unfold play interactFlow
  rw [Dataflow.foldActions_comp_withInput]
  rfl

theorem bind_ok {α β : Type 1} {x : Except String α} {f : α → Except String β} {b : β}
    (h : x >>= f = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

/-! ## The compiler, piece by piece -/

/-- **A piece of the compiler emits the turns `ks`**: for any continuation `done`, what it builds runs `ks` on the
transcript so far, then `done`'s build, with earlier wires kept and the transcript grown by the results. -/
def Emits (a : Answers I) (p : Party) (R : Type) {A B : Type}
    (e : ∀ {X : Type}, (A → X) → X → List X →
      (∀ {Z : Type}, (X → Z) → (B → Z) → List Z → Except String (Dataflow (Instruction (Action I) WireFn) Z R)) →
      Except String (Dataflow (Instruction (Action I) WireFn) X R))
    (ks : List (Kind I v)) : Prop :=
  ∀ (X : Type) (env : A → X) (act : X) (history : List X)
    (done : ∀ {Z : Type}, (X → Z) → (B → Z) → List Z → Except String (Dataflow (Instruction (Action I) WireFn) Z R))
    (body : Dataflow (Instruction (Action I) WireFn) X R), e env act history done = .ok body →
    ∀ (x : X → Option Message) (h : Log),
      ∃ (Z : Type) (lift : X → Z) (refs : B → Z) (history' : List Z) (body' : Dataflow (Instruction (Action I) WireFn) Z R)
        (x' : Z → Option Message) (seg : Log),
        done lift refs history' = .ok body' ∧ (play a body x).run h = (play a body' x').run (h ++ seg) ∧
          x' ∘ lift = x ∧ history'.map x' = history.map x ++ results seg ∧ Turns a p ks h seg

theorem kinds_flatMap {A B : Type} {m : Nat} (body : Fin m → Interaction I p v A B) (l : List (Fin m)) :
    (l.flatMap fun i => (body i).actions).filterMap (fun op : (Σ n, Move I p v Nat n) => match op.2 with
      | .reply .. => some (none : Kind I v)
      | .challenge slot => some (some slot)
      | .compute _ => none) = l.flatMap fun i => kinds (body i) := by
  induction l with
  | nil => rfl
  | cons i l ih => simp [List.flatMap_cons, List.filterMap_append, ih, kinds]

theorem emits_copies (a : Answers I) {S A B R : Type} : ∀ {m : Nat}
    (e : Fin m → ∀ {X : Type}, (S ⊕ A → X) → X → List X →
      (∀ {Z : Type}, (X → Z) → (S ⊕ B → Z) → List Z → Except String (Dataflow (Instruction (Action I) WireFn) Z R)) →
      Except String (Dataflow (Instruction (Action I) WireFn) X R))
    (ks : Fin m → List (Kind I v)), (∀ i, Emits a p R (e i) (ks i)) →
    Emits a p R (copies (I := I) e) ((List.finRange m).flatMap ks)
  | 0, e, ks, _ => by
    intro X env act history done body eq x h
    simp only [copies] at eq
    exact ⟨X, id, _, history, body, x, [], eq, by simp, rfl, by simp [results], rfl⟩
  | m + 1, e, ks, each => by
    intro X env act history done body eq x h
    simp only [copies] at eq
    obtain ⟨Z₁, left, first, hist₁, body₁, x₁, seg₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      each 0 X _ act history _ body eq x h
    obtain ⟨Z₂, right, tail, hist₂, body₂, x₂, seg₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      emits_copies a (fun i => e i.succ) (fun i => ks i.succ) (fun i => each i.succ) Z₁ _ (left act) hist₁ _ body₁ eq₁ x₁
        (h ++ seg₁)
    refine ⟨Z₂, right ∘ left, _, hist₂, body₂, x₂, seg₁ ++ seg₂, eq₂, ?_, ?_, ?_, ?_⟩
    · rw [run₁, run₂, List.append_assoc]
    · rw [← keep₁, ← keep₂]; rfl
    · rw [grown₂, grown₁, List.append_assoc]; simp [results]
    · rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map]
      exact turns₁.append turns₂

section Compile

variable (a : Answers I) (prover : a.prover = p) (other : v ≠ p)

include prover other

theorem emits_compile {A B : Type} (g : Interaction I p v A B) :
    ∀ R : Type, Emits a p R (fun env act history done => compile g env act history done) (kinds g) := by
  induction g with
  | ret refs =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    exact ⟨X, id, _, history, body, x, [], eq, by simp, rfl, by simp [results], rfl⟩
  | letOp inst args rest ih =>
    cases inst with
    | action op =>
      intro R X env act history done body eq x h
      simp only [compile] at eq
      cases op with
      | compute f =>
        obtain ⟨next, made, same⟩ := bind_ok eq
        cases same
        obtain ⟨local_, step⟩ := play_compute a (localWork (Normalize.single f)) (Fin.cases act (env ∘ args)) next x h
        obtain ⟨Z, lift, refs, hist, body', x', seg, eq', run, keep, grown, turns⟩ :=
          ih R _ _ _ _ _ next made (Sum.elim x local_) h
        refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', seg, eq', step.trans run, ?_, ?_, ?_⟩
        · rw [← Function.comp_assoc, keep]; rfl
        · simpa [Function.comp_def, results] using grown
        · exact turns
      | reply w req f =>
        obtain ⟨next, made, same⟩ := bind_ok eq
        cases same
        obtain ⟨given, hgiven⟩ : ∃ given, given = (List.ofFn (x ∘ fun i =>
            Fin.addCases (fun i => Fin.cases act (env ∘ args) i) history.get i)).mapM id := ⟨_, rfl⟩
        obtain ⟨y, hy⟩ : ∃ y, y = answer a (nextTurn h p) (padded w req f history.length) given := ⟨_, rfl⟩
        obtain ⟨Z, lift, refs, hist, body', x', seg, eq', run, keep, grown, turns⟩ :=
          ih R _ _ _ _ _ next made (Sum.elim x fun _ => y) (h ++ [.turn (nextTurn h p) p given y])
        refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', .turn (nextTurn h p) p given y :: seg, eq', ?_, ?_, ?_, ?_⟩
        · rw [play_action, ← hgiven]
          change (play a next (Sum.elim x fun _ => answer a (nextTurn h p) (padded w req f history.length) given)).run
            (h ++ [.turn (nextTurn h p) p given (answer a (nextTurn h p) (padded w req f history.length) given)]) = _
          rw [← hy, run]; simp
        · rw [← Function.comp_assoc, keep]; rfl
        · simpa [Function.comp_def, results] using grown
        · refine ⟨_, seg, rfl, ⟨given, ?_⟩, turns⟩
          rw [hy]
          change _ = Delivery.turn _ _ _ (given.bind fun _ => a.reply (nextTurn h p))
          congr 1
          change (given.bind fun _ => if (p == a.prover) = true then a.reply (nextTurn h p) else _) = _
          simp [prover]
      | challenge slot =>
        obtain ⟨next, made, same⟩ := bind_ok eq
        cases same
        obtain ⟨given, hgiven⟩ : ∃ given, given = (List.ofFn (x ∘ history.get)).mapM id := ⟨_, rfl⟩
        obtain ⟨y, hy⟩ : ∃ y, y = answer a (nextTurn h v)
            (⟨v, .ask slot.1, fun bits _ => Move.sized slot.2 bits⟩ : Action I history.length) given := ⟨_, rfl⟩
        obtain ⟨Z, lift, refs, hist, body', x', seg, eq', run, keep, grown, turns⟩ :=
          ih R _ _ _ _ _ next made (Sum.elim x fun _ => y) (h ++ [.turn (nextTurn h v) v given y])
        refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', .turn (nextTurn h v) v given y :: seg, eq', ?_, ?_, ?_, ?_⟩
        · rw [play_action, ← hgiven]
          change (play a next (Sum.elim x fun _ => answer a (nextTurn h v) _ given)).run
            (h ++ [.turn (nextTurn h v) v given (answer a (nextTurn h v) _ given)]) = _
          rw [← hy, run]; simp
        · rw [← Function.comp_assoc, keep]; rfl
        · simpa [Function.comp_def, results] using grown
        · refine ⟨_, seg, rfl, ⟨given, ?_⟩, turns⟩
          have away : (v == a.prover) = false := by rw [prover]; exact beq_eq_false_iff_ne.mpr other
          rw [hy]
          congr 1
          cases given with
          | none => rfl
          | some xs => simp [answer, away, Action.respond, PrivateInput.respond, Kind.value]; rfl
    | compute f =>
      intro R X env act history done body eq x h
      simp only [compile] at eq
      obtain ⟨next, made, same⟩ := bind_ok eq
      cases same
      obtain ⟨local_, step⟩ := play_compute a (localWork f) (Fin.cases act (env ∘ args)) next x h
      obtain ⟨Z, lift, refs, hist, body', x', seg, eq', run, keep, grown, turns⟩ :=
        ih R _ _ _ _ _ next made (Sum.elim x local_) h
      refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', seg, eq', step.trans run, ?_, ?_, ?_⟩
      · rw [← Function.comp_assoc, keep]; rfl
      · simpa [Function.comp_def] using grown
      · exact turns
  | cond b yes no rest ht he ih =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    obtain ⟨next, made, same⟩ := bind_ok eq
    obtain ⟨flags, step⟩ : ∃ vals, (play a body x).run h = (play a next (Sum.elim x vals)).run h := by
      cases same; exact play_compute a _ _ next x h
    obtain ⟨Z₁, left, t, taken, body₁, x₁, seg₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      ht R _ _ _ _ _ next made (Sum.elim x flags) h
    obtain ⟨Z₂, right, f, both, body₂, x₂, seg₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      he R _ _ _ _ _ body₁ eq₁ x₁ (h ++ seg₁)
    obtain ⟨suffix, made₃, same₃⟩ := bind_ok eq₂
    obtain ⟨chosen, step₃⟩ : ∃ vals, (play a body₂ x₂).run (h ++ seg₁ ++ seg₂) =
        (play a suffix (Sum.elim x₂ vals)).run (h ++ seg₁ ++ seg₂) := by
      cases same₃; exact play_compute a _ _ suffix x₂ _
    obtain ⟨Z₃, lift, refs, hist, body₃, x₃, seg₃, eq₃, run₃, keep₃, grown₃, turns₃⟩ :=
      ih R _ _ _ _ _ suffix made₃ (Sum.elim x₂ chosen) (h ++ seg₁ ++ seg₂)
    refine ⟨Z₃, _, refs, hist, body₃, x₃, seg₁ ++ seg₂ ++ seg₃, eq₃, ?_, ?_, ?_, ?_⟩
    · rw [step, run₁, run₂, step₃, run₃]; simp [List.append_assoc]
    · funext z
      have a₃ := congrFun keep₃ (Sum.inl (right (left (Sum.inl z))))
      have a₂ := congrFun keep₂ (left (Sum.inl z))
      have a₁ := congrFun keep₁ (Sum.inl z)
      simp only [Function.comp_apply, Sum.elim_inl] at a₁ a₂ a₃ ⊢
      rw [a₃, a₂, a₁]
    · simp only [List.map_map, Function.comp_def, Sum.elim_inl] at grown₁ grown₃
      rw [grown₃, grown₂, grown₁]; simp [results]
    · have split : kinds (Dataflow.cond b yes no rest) = kinds yes ++ kinds no ++ kinds rest := by
        simp [kinds, Dataflow.actions_cond, List.filterMap_append]
      rw [split]
      exact (turns₁.append turns₂).append (by rwa [← List.append_assoc])
  | loop body args rest it ih =>
    intro R X env act history done body' eq x h
    simp only [compile] at eq
    obtain ⟨Z₁, lift₁, refs₁, hist₁, body₁, x₁, seg₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      emits_copies a (fun i {X} env act history done => compile (body i) env act history done)
        (fun i => kinds (body i)) (fun i => it i R) X _ act history _ body' eq x h
    obtain ⟨Z₂, lift₂, refs₂, hist₂, body₂, x₂, seg₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      ih R _ _ _ _ _ body₁ eq₁ x₁ (h ++ seg₁)
    refine ⟨Z₂, lift₂ ∘ lift₁, refs₂, hist₂, body₂, x₂, seg₁ ++ seg₂, eq₂, ?_, ?_, ?_, ?_⟩
    · rw [run₁, run₂, List.append_assoc]
    · rw [← keep₁, ← keep₂]; rfl
    · rw [grown₂, grown₁, List.append_assoc]; simp [results]
    · have split : kinds (Dataflow.loop body args rest) =
          ((List.finRange _).flatMap fun i => kinds (body i)) ++ kinds rest := by
        simp only [kinds, Dataflow.actions_loop, List.filterMap_append]
        rw [kinds_flatMap]; rfl
      rw [split]
      exact turns₁.append turns₂

/-- **ONE run of a normalized graph, turn by turn**: Core's run of `N.graph` against `a` on `x` is the turns of
`N.source` in order, one result per slot, then the verdict on the inputs followed by those results. -/
theorem graph_turns {n : Nat} (N : Normalized I p v n) {g : Protocol I n} (prepared : N.graph = .ok g)
    (x : Fin n → Option Message) :
    ∃ seg : Log,
      Turns a p (kinds N.source) [] seg ∧
        (play a g x).run [] =
          (fun _ => ((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs],
            seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ results seg).mapM id)
              (((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs])]) := by
  obtain ⟨T, madeT, same⟩ := bind_ok (show N.transcript >>= _ = Except.ok g from prepared)
  cases same
  obtain ⟨body, made, same⟩ := bind_ok (show _ >>= _ = Except.ok T from madeT)
  cases same
  obtain ⟨start, step⟩ := play_compute a (n := 0) (fun _ => Thunk.pure fun _ : Unit => [true]) Fin.elim0 body x []
  obtain ⟨Z, lift, refs, hist, body', x', seg, eq', run, keep, grown, turns⟩ :=
    emits_compile a prover other N.source _ _ _ _ _ _ body made (Sum.elim x start) []
  have inputs : List.map (Sum.elim x start) ((List.finRange n).map Sum.inl) = List.ofFn x := by
    apply List.ext_getElem <;> simp
  rw [inputs] at grown
  have len : (List.ofFn x).length = n := by simp
  have dropped : (hist.drop n).map x' = results seg := by
    rw [List.map_drop, grown, List.drop_left' len]
  split at eq'
  · rename_i fits
    cases eq'
    refine ⟨seg, turns, ?_⟩
    have yv : List.ofFn (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) = results seg := by
      rw [← dropped]
      apply List.ext_getElem
      · simpa using fits
      · simp
    have args : List.ofFn (Sum.elim x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) ∘
        fun i => Fin.addCases Sum.inl Sum.inr i) = List.ofFn x ++ results seg := by
      have : (Sum.elim x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) ∘
          fun i => Fin.addCases Sum.inl Sum.inr i) =
          Fin.append x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) := by
        funext i
        refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp [Fin.append]
      rw [this, List.ofFn_fin_append, yv]
    have away : (v == a.prover) = false := by rw [prover]; exact beq_eq_false_iff_ne.mpr other
    have verdict : answer a (nextTurn seg v) (Action.test v N.decide : Action I (n + N.slots.length))
        ((List.ofFn x ++ results seg).mapM id) = ((List.ofFn x ++ results seg).mapM id).map fun xs => [N.decide xs] := by
      cases (List.ofFn x ++ results seg).mapM id with
      | none => rfl
      | some xs => simp [answer, Action.test, away, Action.respond, PrivateInput.respond]; rfl
    rw [play_comp_withInput, step, run]
    rw [show (play a (Dataflow.ret ((List.drop n hist).get ∘ Fin.cast fits)) x').run ([] ++ seg) =
      (x' ∘ (List.drop n hist).get ∘ Fin.cast fits, seg) from rfl]
    rw [play_action, args]
    show ((play a (Dataflow.ret Sum.inr) (Sum.elim (Sum.elim x _) fun _ =>
      answer a (nextTurn seg v) (Action.test v N.decide) ((List.ofFn x ++ results seg).mapM id))).run
        (seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ results seg).mapM id)
          (answer a (nextTurn seg v) (Action.test v N.decide) ((List.ofFn x ++ results seg).mapM id))])) = _
    rw [verdict]
    rfl
  · cases eq'

end Compile

end FlockArgument.Spot
