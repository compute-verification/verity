import security.Proofs.Protocols.Normalize
import security.Proofs.Protocols.Strategy
import security.Proofs.Dataflow
import Batteries.Tactic.OpenPrivate
import Mathlib.Data.List.OfFn

/-!
# What Core's normalized graph delivers, turn by turn

Statements about ONE execution of the graph Core compiles from a source interaction (`Normalized.graph`), against any
reply table. Nothing here is about Flock or SPOT.

The compiled graph is a straight line: one turn for each reply and each challenge of the source, in the source's
order, both arms of a choice and every copy of a loop included, then the verifier's verdict. `Turns` says what each
turn is: a challenge is the verifier's, is delivered every earlier message of the transcript and returns its coins at
their width; a reply is the prover's and is delivered some wires followed by every earlier message of the transcript.
`graph_turns` is the run of the whole graph in that form.
-/

set_option autoImplicit false

namespace FlockArgument.Spot

open Verity Rounds Rounds.Execution
open private compile copies padded localWork from verity.protocols.proof.Recursion

variable {I : Inputs} {p v : Party}

/-- A turn of the compiled graph: a challenge with its request and width, or a reply. -/
abbrev Kind (I : Inputs) (v : Party) := Option (I v Message × Nat)

/-- The turns of the graph compiled from `g`, in order. -/
def kinds {A B : Type} (g : Interaction I p v A B) : List (Kind I v) :=
  g.operations.filterMap fun op => match op.2 with
    | .reply .. => some none
    | .challenge slot => some (some slot)
    | .compute _ => none

/-- **The turns `ks`, played from the log `h` on the transcript `pre`.** `seg` is what they append to the log and
`vals` their results in order. A challenge is the verifier's turn on every message so far and returns its coins at
their width; a reply is the prover's turn on some wires followed by every message so far and returns the table's
reply at its index. A turn with a missing argument is skipped and returns nothing. -/
def Turns (a : Answers I) (p v : Party) :
    List (Kind I v) → List (Option Message) → Log → Log → List (Option Message) → Prop
  | [], _, _, seg, vals => seg = [] ∧ vals = []
  | none :: ks, pre, h, seg, vals => ∃ (extra : List (Option Message)) (rest : Log) (more : List (Option Message)),
      seg = .turn (nextTurn h p) p ((extra ++ pre).mapM id)
          (((extra ++ pre).mapM id).bind fun _ => a.reply (nextTurn h p)) :: rest ∧
        vals = (((extra ++ pre).mapM id).bind fun _ => a.reply (nextTurn h p)) :: more ∧
        Turns a p v ks (pre ++ [((extra ++ pre).mapM id).bind fun _ => a.reply (nextTurn h p)])
          (h ++ [.turn (nextTurn h p) p ((extra ++ pre).mapM id)
            (((extra ++ pre).mapM id).bind fun _ => a.reply (nextTurn h p))]) rest more
  | some slot :: ks, pre, h, seg, vals => ∃ (rest : Log) (more : List (Option Message)),
      seg = .turn (nextTurn h v) v (pre.mapM id)
          ((pre.mapM id).bind fun _ => (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2)) ::
            rest ∧
        vals = ((pre.mapM id).bind fun _ =>
          (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2)) :: more ∧
        Turns a p v ks
          (pre ++ [(pre.mapM id).bind fun _ => (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2)])
          (h ++ [.turn (nextTurn h v) v (pre.mapM id)
            ((pre.mapM id).bind fun _ => (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2))])
          rest more

theorem Turns.append {a : Answers I} : ∀ {ks ks' : List (Kind I v)} {pre : List (Option Message)} {h seg seg' : Log}
    {vals vals' : List (Option Message)}, Turns a p v ks pre h seg vals →
    Turns a p v ks' (pre ++ vals) (h ++ seg) seg' vals' → Turns a p v (ks ++ ks') pre h (seg ++ seg') (vals ++ vals')
  | [], ks', pre, h, seg, seg', vals, vals', one, two => by
    obtain ⟨rfl, rfl⟩ := one
    simpa using two
  | none :: ks, ks', pre, h, seg, seg', vals, vals', one, two => by
    obtain ⟨extra, rest, more, rfl, rfl, tail⟩ := one
    refine ⟨extra, rest ++ seg', more ++ vals', rfl, rfl, Turns.append tail ?_⟩
    simpa using two
  | some slot :: ks, ks', pre, h, seg, seg', vals, vals', one, two => by
    obtain ⟨rest, more, rfl, rfl, tail⟩ := one
    refine ⟨rest ++ seg', more ++ vals', rfl, rfl, Turns.append tail ?_⟩
    simpa using two

theorem Turns.length {a : Answers I} : ∀ {ks : List (Kind I v)} {pre : List (Option Message)} {h seg : Log}
    {vals : List (Option Message)}, Turns a p v ks pre h seg vals → vals.length = ks.length
  | [], _, _, _, _, one => by simp [one.2]
  | none :: ks, _, _, _, _, one => by
    obtain ⟨extra, rest, more, -, rfl, tail⟩ := one
    simp [tail.length]
  | some slot :: ks, _, _, _, _, one => by
    obtain ⟨rest, more, -, rfl, tail⟩ := one
    simp [tail.length]

/-! ## One step of Core's run -/

theorem play_apply (a : Answers I) {X Y : Type} {n : Nat} (op : Action I n) (args : Fin n → X)
    (rest : Dataflow (Action I) WireFn (X ⊕ Unit) Y) (x : X → Option Message) (h : Log) :
    (play a (.apply op args rest) x).run h =
      (play a rest (Sum.elim x fun _ => answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))).run
        (h ++ [.turn (nextTurn h op.party) op.party ((List.ofFn (x ∘ args)).mapM id)
          (answer a (nextTurn h op.party) op ((List.ofFn (x ∘ args)).mapM id))]) := rfl

theorem play_letMany (a : Answers I) {X Y K : Type} {n : Nat} (f : WireFn n K) (args : Fin n → X)
    (rest : Dataflow (Action I) WireFn (X ⊕ K) Y) (x : X → Option Message) (h : Log) :
    ∃ vals : K → Option Message, (play a (.letMany f args rest) x).run h = (play a rest (Sum.elim x vals)).run h := by
  unfold play interactFlow
  simp only [Dataflow.foldM, localResults]
  split <;> exact ⟨_, rfl⟩

theorem play_plug (a : Answers I) {X Y Z : Type} (g : Dataflow (Action I) WireFn X Y)
    (k : Dataflow (Action I) WireFn (X ⊕ Y) Z) (x : X → Option Message) (h : Log) :
    (play a (g.plug k) x).run h =
      (play a k (Sum.elim x ((play a g x).run h).1)).run ((play a g x).run h).2 := by
  unfold play interactFlow
  rw [Dataflow.foldM_plug]
  rfl

theorem bind_ok {α β : Type 1} {x : Except String α} {f : α → Except String β} {b : β}
    (h : x >>= f = .ok b) : ∃ a, x = .ok a ∧ f a = .ok b := by
  cases x with
  | error e => cases h
  | ok a => exact ⟨a, rfl, h⟩

theorem ofFn_addCases {X V : Type} {m : Nat} (x : X → V) (f : Fin m → X) (l : List X) :
    List.ofFn (x ∘ (Fin.addCases f l.get : Fin (m + l.length) → X)) = List.ofFn (x ∘ f) ++ l.map x := by
  have : (x ∘ (Fin.addCases f l.get : Fin (m + l.length) → X)) = Fin.append (x ∘ f) (x ∘ l.get) := by
    funext i
    refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp [Fin.append]
  rw [this, List.ofFn_fin_append]
  congr 1
  apply List.ext_getElem <;> simp

theorem ofFn_get {X V : Type} (x : X → V) (l : List X) : List.ofFn (x ∘ l.get) = l.map x := by
  apply List.ext_getElem <;> simp

/-! ## The compiler, piece by piece -/

/-- **A piece of the compiler emits the turns `ks`.** Whatever continuation `done` it is given, the run of what it
builds is the turns `ks` on the transcript so far, then the run of what `done` builds, in a scope where the earlier
wires keep their values and the transcript has grown by the turns' results. -/
def Emits (a : Answers I) (p v : Party) (R : Type) {A B : Type}
    (e : ∀ {X : Type}, (A → X) → X → List X →
      (∀ {Z : Type}, (X → Z) → (B → Z) → List Z → Except String (Dataflow (Action I) WireFn Z R)) →
      Except String (Dataflow (Action I) WireFn X R))
    (ks : List (Kind I v)) : Prop :=
  ∀ (X : Type) (env : A → X) (act : X) (history : List X)
    (done : ∀ {Z : Type}, (X → Z) → (B → Z) → List Z → Except String (Dataflow (Action I) WireFn Z R))
    (body : Dataflow (Action I) WireFn X R), e env act history done = .ok body →
    ∀ (x : X → Option Message) (h : Log),
      ∃ (Z : Type) (lift : X → Z) (refs : B → Z) (history' : List Z) (body' : Dataflow (Action I) WireFn Z R)
        (x' : Z → Option Message) (seg : Log) (vals : List (Option Message)),
        done lift refs history' = .ok body' ∧ (play a body x).run h = (play a body' x').run (h ++ seg) ∧
          x' ∘ lift = x ∧ history'.map x' = history.map x ++ vals ∧ Turns a p v ks (history.map x) h seg vals

theorem kinds_flatMap {A B : Type} {m : Nat} (body : Fin m → Interaction I p v A B) (l : List (Fin m)) :
    (l.flatMap fun i => (body i).operations).filterMap (fun op : (Σ n, Move I p v n) => match op.2 with
      | .reply .. => some (none : Kind I v)
      | .challenge slot => some (some slot)
      | .compute _ => none) = l.flatMap fun i => kinds (body i) := by
  induction l with
  | nil => rfl
  | cons i l ih => simp [List.flatMap_cons, List.filterMap_append, ih, kinds]

theorem emits_copies (a : Answers I) {S A B R : Type} : ∀ {m : Nat}
    (e : Fin m → ∀ {X : Type}, (S ⊕ A → X) → X → List X →
      (∀ {Z : Type}, (X → Z) → (S ⊕ B → Z) → List Z → Except String (Dataflow (Action I) WireFn Z R)) →
      Except String (Dataflow (Action I) WireFn X R))
    (ks : Fin m → List (Kind I v)), (∀ i, Emits a p v R (e i) (ks i)) →
    Emits a p v R (copies (I := I) e) ((List.finRange m).flatMap ks)
  | 0, e, ks, _ => by
    intro X env act history done body eq x h
    simp only [copies] at eq
    exact ⟨X, id, _, history, body, x, [], [], eq, by simp, rfl, by simp, rfl, rfl⟩
  | m + 1, e, ks, each => by
    intro X env act history done body eq x h
    simp only [copies] at eq
    obtain ⟨Z₁, left, first, hist₁, body₁, x₁, seg₁, vals₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      each 0 X _ act history _ body eq x h
    obtain ⟨Z₂, right, tail, hist₂, body₂, x₂, seg₂, vals₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      emits_copies a (fun i => e i.succ) (fun i => ks i.succ) (fun i => each i.succ) Z₁ _ (left act) hist₁ _ body₁ eq₁ x₁
        (h ++ seg₁)
    refine ⟨Z₂, right ∘ left, _, hist₂, body₂, x₂, seg₁ ++ seg₂, vals₁ ++ vals₂, eq₂, ?_, ?_, ?_, ?_⟩
    · rw [run₁, run₂, List.append_assoc]
    · rw [← keep₁, ← keep₂]; rfl
    · rw [grown₂, grown₁, List.append_assoc]
    · rw [List.finRange_succ, List.flatMap_cons, List.flatMap_map]
      exact turns₁.append (by rw [← grown₁]; exact turns₂)

section Compile

variable (a : Answers I) (prover : a.prover = p) (other : v ≠ p)

include prover other

theorem emits_compile {A B : Type} (g : Interaction I p v A B) :
    ∀ R : Type, Emits a p v R (fun env act history done => compile g env act history done) (kinds g) := by
  induction g with
  | ret refs =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    exact ⟨X, id, _, history, body, x, [], [], eq, by simp, rfl, by simp, rfl, rfl⟩
  | apply op args rest ih =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    cases op with
    | compute f =>
      obtain ⟨next, made, same⟩ := bind_ok eq
      cases same
      obtain ⟨local_, step⟩ := play_letMany a (localWork (Normalize.single f)) (Fin.cases act (env ∘ args)) next x h
      obtain ⟨Z, lift, refs, hist, body', x', seg, vals, eq', run, keep, grown, turns⟩ :=
        ih R _ _ _ _ _ next made (Sum.elim x local_) h
      refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', seg, vals, eq', step.trans run, ?_, ?_, ?_⟩
      · rw [← Function.comp_assoc, keep]; rfl
      · simpa [Function.comp_def] using grown
      · simpa [Function.comp_def, kinds, Dataflow.operations] using turns
    | reply w req f =>
      obtain ⟨next, made, same⟩ := bind_ok eq
      cases same
      obtain ⟨given, hgiven⟩ : ∃ given, given = (List.ofFn (x ∘ fun i =>
          Fin.addCases (fun i => Fin.cases act (env ∘ args) i) history.get i)).mapM id := ⟨_, rfl⟩
      obtain ⟨y, hy⟩ : ∃ y, y = answer a (nextTurn h p) (padded w req f history.length) given := ⟨_, rfl⟩
      obtain ⟨Z, lift, refs, hist, body', x', seg, vals, eq', run, keep, grown, turns⟩ :=
        ih R _ _ _ _ _ next made (Sum.elim x fun _ => y) (h ++ [.turn (nextTurn h p) p given y])
      refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', .turn (nextTurn h p) p given y :: seg, y :: vals, eq', ?_,
        ?_, ?_, ?_⟩
      · rw [play_apply, ← hgiven]
        change (play a next (Sum.elim x fun _ => answer a (nextTurn h p) (padded w req f history.length) given)).run
          (h ++ [.turn (nextTurn h p) p given (answer a (nextTurn h p) (padded w req f history.length) given)]) = _
        rw [← hy, run]; simp
      · rw [← Function.comp_assoc, keep]; rfl
      · simpa [Function.comp_def] using grown
      · have shape : given = (List.ofFn (x ∘ fun i => Fin.cases act (env ∘ args) i) ++ history.map x).mapM id := by
          rw [hgiven]; exact congrArg _ (ofFn_addCases x _ history)
        have reply : y = given.bind fun _ => a.reply (nextTurn h p) := by
          rw [hy]
          change (given.bind fun _ => if (p == a.prover) = true then a.reply (nextTurn h p) else _) = _
          simp [prover]
        have pre : List.map (Sum.elim x fun _ => y) (List.map Sum.inl history ++ [Sum.inr ()]) =
            history.map x ++ [y] := by simp [Function.comp_def]
        rw [pre] at turns
        subst reply
        subst shape
        exact ⟨_, seg, vals, rfl, rfl, turns⟩
    | challenge slot =>
      obtain ⟨next, made, same⟩ := bind_ok eq
      cases same
      obtain ⟨given, hgiven⟩ : ∃ given, given = (List.ofFn (x ∘ history.get)).mapM id := ⟨_, rfl⟩
      obtain ⟨y, hy⟩ : ∃ y, y = answer a (nextTurn h v)
          (⟨v, .ask slot.1, fun bits _ => Move.sized slot.2 bits⟩ : Action I history.length) given := ⟨_, rfl⟩
      obtain ⟨Z, lift, refs, hist, body', x', seg, vals, eq', run, keep, grown, turns⟩ :=
        ih R _ _ _ _ _ next made (Sum.elim x fun _ => y) (h ++ [.turn (nextTurn h v) v given y])
      refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', .turn (nextTurn h v) v given y :: seg, y :: vals, eq', ?_,
        ?_, ?_, ?_⟩
      · rw [play_apply, ← hgiven]
        change (play a next (Sum.elim x fun _ => answer a (nextTurn h v) _ given)).run
          (h ++ [.turn (nextTurn h v) v given (answer a (nextTurn h v) _ given)]) = _
        rw [← hy, run]; simp
      · rw [← Function.comp_assoc, keep]; rfl
      · simpa [Function.comp_def] using grown
      · have shape : given = (history.map x).mapM id := by rw [hgiven, ofFn_get]
        have coins : y = given.bind fun _ =>
            (a.input (nextTurn h v) slot.1 : Option Message).bind (Move.sized slot.2) := by
          rw [hy]
          have away : (v == a.prover) = false := by rw [prover]; exact beq_eq_false_iff_ne.mpr other
          cases given with
          | none => rfl
          | some xs => simp [answer, away, Action.respond, PrivateInput.respond]; rfl
        have pre : List.map (Sum.elim x fun _ => y) (List.map Sum.inl history ++ [Sum.inr ()]) =
            history.map x ++ [y] := by simp [Function.comp_def]
        rw [pre] at turns
        subst coins
        subst shape
        exact ⟨seg, vals, rfl, rfl, turns⟩
  | letMany f args rest ih =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    obtain ⟨next, made, same⟩ := bind_ok eq
    cases same
    obtain ⟨local_, step⟩ := play_letMany a (localWork f) (Fin.cases act (env ∘ args)) next x h
    obtain ⟨Z, lift, refs, hist, body', x', seg, vals, eq', run, keep, grown, turns⟩ :=
      ih R _ _ _ _ _ next made (Sum.elim x local_) h
    refine ⟨Z, lift ∘ Sum.inl, refs, hist, body', x', seg, vals, eq', step.trans run, ?_, ?_, ?_⟩
    · rw [← Function.comp_assoc, keep]; rfl
    · simpa [Function.comp_def] using grown
    · simpa [Function.comp_def, kinds, Dataflow.operations] using turns
  | cond b yes no rest ht he ih =>
    intro R X env act history done body eq x h
    simp only [compile] at eq
    obtain ⟨next, made, same⟩ := bind_ok eq
    obtain ⟨flags, step⟩ : ∃ vals, (play a body x).run h = (play a next (Sum.elim x vals)).run h := by
      cases same; exact play_letMany a _ _ next x h
    obtain ⟨Z₁, left, t, taken, body₁, x₁, seg₁, vals₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      ht R _ _ _ _ _ next made (Sum.elim x flags) h
    obtain ⟨Z₂, right, f, both, body₂, x₂, seg₂, vals₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      he R _ _ _ _ _ body₁ eq₁ x₁ (h ++ seg₁)
    obtain ⟨suffix, made₃, same₃⟩ := bind_ok eq₂
    obtain ⟨chosen, step₃⟩ : ∃ vals, (play a body₂ x₂).run (h ++ seg₁ ++ seg₂) =
        (play a suffix (Sum.elim x₂ vals)).run (h ++ seg₁ ++ seg₂) := by
      cases same₃; exact play_letMany a _ _ suffix x₂ _
    obtain ⟨Z₃, lift, refs, hist, body₃, x₃, seg₃, vals₃, eq₃, run₃, keep₃, grown₃, turns₃⟩ :=
      ih R _ _ _ _ _ suffix made₃ (Sum.elim x₂ chosen) (h ++ seg₁ ++ seg₂)
    refine ⟨Z₃, _, refs, hist, body₃, x₃, seg₁ ++ seg₂ ++ seg₃, vals₁ ++ vals₂ ++ vals₃, eq₃, ?_, ?_, ?_, ?_⟩
    · rw [step, run₁, run₂, step₃, run₃]; simp [List.append_assoc]
    · funext z
      have a₃ := congrFun keep₃ (Sum.inl (right (left (Sum.inl z))))
      have a₂ := congrFun keep₂ (left (Sum.inl z))
      have a₁ := congrFun keep₁ (Sum.inl z)
      simp only [Function.comp_apply, Sum.elim_inl] at a₁ a₂ a₃ ⊢
      rw [a₃, a₂, a₁]
    · simp only [List.map_map, Function.comp_def, Sum.elim_inl] at grown₁ grown₃
      rw [grown₃, grown₂, grown₁]; simp [List.append_assoc]
    · have split : kinds (Dataflow.cond b yes no rest) = kinds yes ++ kinds no ++ kinds rest := by
        simp [kinds, Dataflow.operations, List.filterMap_append]
      simp only [List.map_map, Function.comp_def, Sum.elim_inl] at grown₁ turns₁ turns₃
      rw [split]
      refine (turns₁.append ?_).append ?_
      · rw [← grown₁]; exact turns₂
      · rw [← List.append_assoc, ← List.append_assoc, ← grown₁, ← grown₂]; exact turns₃
  | loop body args rest it ih =>
    intro R X env act history done body' eq x h
    simp only [compile] at eq
    obtain ⟨Z₁, lift₁, refs₁, hist₁, body₁, x₁, seg₁, vals₁, eq₁, run₁, keep₁, grown₁, turns₁⟩ :=
      emits_copies a (fun i {X} env act history done => compile (body i) env act history done)
        (fun i => kinds (body i)) (fun i => it i R) X _ act history _ body' eq x h
    obtain ⟨Z₂, lift₂, refs₂, hist₂, body₂, x₂, seg₂, vals₂, eq₂, run₂, keep₂, grown₂, turns₂⟩ :=
      ih R _ _ _ _ _ body₁ eq₁ x₁ (h ++ seg₁)
    refine ⟨Z₂, lift₂ ∘ lift₁, refs₂, hist₂, body₂, x₂, seg₁ ++ seg₂, vals₁ ++ vals₂, eq₂, ?_, ?_, ?_, ?_⟩
    · rw [run₁, run₂, List.append_assoc]
    · rw [← keep₁, ← keep₂]; rfl
    · rw [grown₂, grown₁, List.append_assoc]
    · have split : kinds (Dataflow.loop body args rest) =
          ((List.finRange _).flatMap fun i => kinds (body i)) ++ kinds rest := by
        simp only [kinds, Dataflow.operations, List.filterMap_append]
        rw [kinds_flatMap]; rfl
      rw [split]
      exact turns₁.append (by rw [← grown₁]; exact turns₂)

/-- **ONE run of a normalized graph, turn by turn.** Core's run of `N.graph` against the table `a` on the inputs `x` is
the turns of `N.source` in order on the transcript that starts with the inputs, one result for each slot, then the
verifier's verdict on the inputs followed by those results. -/
theorem graph_turns {n : Nat} (N : Normalized I p v n) {g : Graph I n} (prepared : N.graph = .ok g)
    (x : Fin n → Option Message) :
    ∃ (seg : Log) (vals : List (Option Message)),
      Turns a p v (kinds N.source) (List.ofFn x) [] seg vals ∧ vals.length = N.slots.length ∧
        (play a g x).run [] =
          (fun _ => ((List.ofFn x ++ vals).mapM id).map fun xs => [N.decide xs],
            seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ vals).mapM id)
              (((List.ofFn x ++ vals).mapM id).map fun xs => [N.decide xs])]) := by
  obtain ⟨T, madeT, same⟩ := bind_ok (show N.transcript >>= _ = Except.ok g from prepared)
  cases same
  obtain ⟨body, made, same⟩ := bind_ok (show _ >>= _ = Except.ok T from madeT)
  cases same
  obtain ⟨start, step⟩ := play_letMany a (n := 0) (fun _ => Thunk.pure fun _ : Unit => [true]) Fin.elim0 body x []
  obtain ⟨Z, lift, refs, hist, body', x', seg, vals, eq', run, keep, grown, turns⟩ :=
    emits_compile a prover other N.source _ _ _ _ _ _ body made (Sum.elim x start) []
  have inputs : List.map (Sum.elim x start) ((List.finRange n).map Sum.inl) = List.ofFn x := by
    apply List.ext_getElem <;> simp
  rw [inputs] at grown turns
  have len : (List.ofFn x).length = n := by simp
  have dropped : (hist.drop n).map x' = vals := by
    rw [List.map_drop, grown, List.drop_left' len]
  split at eq'
  · rename_i fits
    cases eq'
    refine ⟨seg, vals, turns, ?_, ?_⟩
    · rw [← dropped, List.length_map, ← fits]
    · have yv : List.ofFn (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) = vals := by
        rw [← dropped]
        apply List.ext_getElem
        · simpa using fits
        · simp
      have args : List.ofFn (Sum.elim x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) ∘
          fun i => Fin.addCases Sum.inl Sum.inr i) = List.ofFn x ++ vals := by
        have : (Sum.elim x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) ∘
            fun i => Fin.addCases Sum.inl Sum.inr i) =
            Fin.append x (x' ∘ (List.drop n hist).get ∘ Fin.cast fits) := by
          funext i
          refine Fin.addCases (fun j => ?_) (fun j => ?_) i <;> simp [Fin.append]
        rw [this, List.ofFn_fin_append, yv]
      have away : (v == a.prover) = false := by rw [prover]; exact beq_eq_false_iff_ne.mpr other
      have verdict : answer a (nextTurn seg v) (Action.test v N.decide : Action I (n + N.slots.length))
          ((List.ofFn x ++ vals).mapM id) = ((List.ofFn x ++ vals).mapM id).map fun xs => [N.decide xs] := by
        cases (List.ofFn x ++ vals).mapM id with
        | none => rfl
        | some xs => simp [answer, Action.test, away, Action.respond, PrivateInput.respond]; rfl
      rw [play_plug, step, run]
      rw [show (play a (Dataflow.ret ((List.drop n hist).get ∘ Fin.cast fits)) x').run ([] ++ seg) =
        (x' ∘ (List.drop n hist).get ∘ Fin.cast fits, seg) from rfl]
      rw [play_apply, args]
      show ((play a (Dataflow.ret Sum.inr) (Sum.elim (Sum.elim x _) fun _ =>
        answer a (nextTurn seg v) (Action.test v N.decide) ((List.ofFn x ++ vals).mapM id))).run
          (seg ++ [.turn (nextTurn seg v) v ((List.ofFn x ++ vals).mapM id)
            (answer a (nextTurn seg v) (Action.test v N.decide) ((List.ofFn x ++ vals).mapM id))])) = _
      rw [verdict]
      rfl
  · cases eq'

end Compile

end FlockArgument.Spot
