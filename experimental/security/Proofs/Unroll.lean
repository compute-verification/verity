module

public import security.Proofs.Program

/-! The same graph folded over inputs and over branch outcomes. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Program
open Unroll
private abbrev H := History BitOp
private abbrev F := Snapshot BitOp → State BitOp
private abbrev G := Snapshot BitOp → Result
variable {n : Nat}

private structure Same (h t : H n) : Prop where
  gates : h.gate = t.gate
  outputs : h.outputs = t.outputs
  tests : h.tests = t.tests
  scopes : h.scopes = t.scopes

private theorem Same.eq {h t : H n} (e : Same h t) : h.circuit = t.circuit := by
  unfold History.circuit
  rw [e.gates,e.tests,e.scopes]
  exact congrArg (fun out : List (Fin n) =>
    (⟨n,t.gate,out.length,out.get,.empty,t.tests,t.scopes.1.done.reverse⟩ : CircuitDescription BitOp)) e.outputs

private def label (d : CircuitDescription BitOp) (v : Nat → Bool) : Computation BitOp :=
  ⟨d,fun i => v i.val⟩

private def reads (h : H n) (v : Nat → Bool) :=
  (List.finRange n).filterMap fun i => if History.isOperation (h.gate i) then none else some (v i.val)

private theorem reads_eq (h : H n) (v : Nat → Bool) :
    (label h.circuit v).inputBits = reads h v := by
  simp only [label,Computation.inputBits,History.computed_eq]
  rfl

private theorem input_bits (h : H n) : h.assigned.inputBits =
    (List.finRange n).filterMap fun i =>
      if History.isOperation (h.gate i) then none else some (h.value i) := by
  simp only [Computation.inputBits,History.assigned,History.computed_eq]
  rfl

private def outcomes (h : H n) (v : Nat → Bool) := h.tests.map (fun i => v i.val)

private def correct (h : H n) (v : Nat → Bool) : Prop :=
  ∀ i : Fin n, match h.gate i with
    | .input => True
    | .apply op src => v i.val = BitOp.eval op (fun j => v (src j).val)

private theorem correct_of_valid (h : H n) (v : Nat → Bool)
    (ok : (label h.circuit v).Valid BitOp.eval) : correct h v := by
  intro i
  have a := ok i
  simp only [label, CircuitDescription.correctAt, History.circuit] at a
  cases e : h.gate i <;> rw [e] at a <;> exact a

private theorem earlier {h : H n} {t : H (n+1)} {v : Nat → Bool}
    (old : ∀ i : Fin n, t.gate i.castSucc = h.gate i)
    (ok : correct t v) : correct h v := by
  intro i
  have a := ok i.castSucc
  rw [old] at a
  cases e : h.gate i <;> rw [e] at a <;> exact a

private def matchesValues (h : H n) (v : Nat → Bool) := ∀ i : Fin n, h.value i = v i.val

private theorem extend {h : H n} {t : H (n+1)} {v : Nat → Bool}
    (old : ∀ i : Fin n, t.value i.castSucc = h.value i)
    (last : t.value (Fin.last n) = v n) (ok : matchesValues h v) : matchesValues t v := by
  intro i
  cases i using Fin.lastCases with
  | last => exact last
  | cast i => exact (old i).trans (ok i)

/-- Allow an arbitrary suffix so the same proof rules out a complete
    decision word being a proper prefix of another. -/
private def Complete (f : F) (g : G) : Prop :=
  ∀ {n} {h t : H n} {x u}, Same h t → (f ⟨_,h⟩).feed x = some u →
    u.2.assigned.inputBits = h.assigned.inputBits ++ x ∧
    ∃ a, u.2.assigned.decisions = h.assigned.decisions ++ a ∧
      ∀ rest, g ⟨_,t⟩ (a ++ rest) = some (u.2.circuit,rest)

/-- Restrict a valid final assignment to the prefix. If its decisions
    agree with the consumed bits, the suffix replays on its own inputs. -/
private def Sound (f : F) (g : G) : Prop :=
  ∀ {n} (t : H n) {a d rest}, g ⟨_,t⟩ a = some (d,rest) →
    ∀ v, (label d v).Valid BitOp.eval →
    correct t v ∧ ∃ x b,
      (label d v).inputBits = reads t v ++ x ∧
      (label d v).decisions = outcomes t v ++ b ∧
      (a = b ++ rest → ∀ h : H n, Same h t → matchesValues h v →
        ((f ⟨_,h⟩).feed x).map (fun u => u.2.assigned) = some (label d v))

private def Correspond (f : F) (g : G) := Complete f g ∧ Sound f g

private theorem finish : Correspond State.done (fun h a => some (h.2.circuit,a)) := by
  constructor
  · intro n h t x u e ran
    cases x <;> simp [State.feed] at ran
    subst u
    exact ⟨by simp,[],by simp,fun _ => by simp [e.eq]⟩
  · intro n t a d rest ran v ok
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj ran)
    refine ⟨correct_of_valid _ _ ok,[],[],by simp [reads_eq],by rw [List.append_nil]; rfl,?_⟩
    intro _ h e values
    change some h.assigned = some (label t.circuit v)
    rw [← e.eq]
    exact congrArg some (congrArg (Computation.mk h.circuit) (funext values))

private def Related {A : Type} (p : Build BitOp A) (q : M A) :=
  ∀ k l, (∀ a, Correspond (k a) (l a)) → Correspond (p k) (q l)

private theorem input_step (w : Fin 0 → Nat) :
    Related (perform BitOp.eval (.input .external) w) (step (.input .external) w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    cases x <;> simp only [perform,State.feed] at r <;> try contradiction
    rename_i b x
    obtain ⟨readIn,a,eq,keep⟩ := (next n).1 (h := h.input .external b) (t := t.input .external false)
      ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
        by simp [History.tests,e.tests],e.scopes⟩ r
    refine ⟨?_,a,?_,keep⟩
    · simpa [input_bits,List.finRange_succ_last,History.gate,History.isOperation,
        History.value,Function.comp_def] using! readIn
    simpa only [Computation.decisions, CircuitDescription.decisions,History.assigned,
      History.circuit,History.tests,History.value,List.map_map,Function.comp_def,snoc_old] using eq
  · intro n t a d rest run v ok
    obtain ⟨valid,x,b,ins,tests,back⟩ := (next n).2 (t.input .external false) run v ok
    refine ⟨earlier (h := t) (by simp [History.gate]) valid, v n :: x, b, ?_,?_,?_⟩
    · simpa [reads,List.finRange_succ_last,History.gate,History.isOperation,Function.comp_def] using! ins
    · simpa [outcomes,History.tests,Function.comp_def] using tests
    · intro used h e hv
      exact back used (h.input .external (v n))
        ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
          by simp [History.tests,e.tests],e.scopes⟩
        (extend (by simp [History.value]) (by simp [History.value]) hv)

private theorem gate {a : Nat} (g : BitOp a) (w : Fin a → Nat) :
    Related (perform BitOp.eval (.gate g) w) (step (.gate g) w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    simp only [perform] at r
    split at r
    · rename_i good
      let src := fun i => (⟨_,good i⟩ : Fin n)
      obtain ⟨readIn,a,eq,keep⟩ := (next n).1 (h := h.apply g src (BitOp.eval g (h.value ∘ src)))
        (t := t.apply g src false)
        ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
          by simp [History.tests,e.tests],e.scopes⟩ r
      refine ⟨?_,a,?_,?_⟩
      · simpa [input_bits,List.finRange_succ_last,History.gate,History.isOperation,
          History.value,Function.comp_def] using! readIn
      · simpa only [Computation.decisions,CircuitDescription.decisions,History.assigned,
          History.circuit,History.tests,History.value,List.map_map,Function.comp_def,snoc_old] using eq
      · simpa only [step,dite_eq_left good] using keep
    · cases x <;> contradiction
  · intro n t a d rest run v ok
    simp only [step] at run
    split at run
    · rename_i good
      let src := fun i => (⟨_,good i⟩ : Fin n)
      obtain ⟨valid,x,b,ins,tests,back⟩ := (next n).2 (t.apply g src false) run v ok
      refine ⟨earlier (h := t) (by simp [History.gate]) valid,x,b,?_,?_,?_⟩
      · simpa [reads,List.finRange_succ_last,History.gate,History.isOperation,Function.comp_def] using! ins
      · simpa [outcomes,History.tests,Function.comp_def] using tests
      · intro used h e hv
        simp only [perform,dite_eq_left good]
        apply back used (h.apply g src (BitOp.eval g (h.value ∘ src)))
          ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
            by simp [History.tests,e.tests],e.scopes⟩
        apply extend (by simp [History.value]) _ hv
        have last := valid (Fin.last n)
        simp only [History.gate,snoc_last] at last
        simp only [History.value,snoc_last]
        exact (congrArg (BitOp.eval g) (funext fun i => hv (src i))).trans last.symm
    · contradiction

private theorem Same.mark {h t : H n} (e : Same h t) (b : Boundary) (w : List Nat) :
    Same (h.mark b w) (t.mark b w) :=
  ⟨e.gates,e.outputs,e.tests,by simp [History.scopes,e.scopes]⟩

private theorem record_step {m K} (b : Binding m K) (w : Fin m → Nat) :
    Related (record b w) (record b w) := by
  cases b with
  | record kind =>
    intro k l next
    have recurs := next (Thunk.mk fun _ => Empty.elim)
    constructor
    · intro n h t x u e r
      have hit := recurs.1 (h := h.mark kind (List.ofFn w)) (t := t.mark kind (List.ofFn w))
        (e.mark _ _) r
      simp only [input_bits] at hit ⊢
      simpa only [History.gate,History.value,Computation.decisions,CircuitDescription.decisions,
        History.assigned,History.circuit,History.tests] using! hit
    · intro n t a d rest run v ok
      obtain ⟨valid,x,b,ins,tests,back⟩ := recurs.2 (t.mark kind (List.ofFn w)) run v ok
      exact ⟨valid,x,b,ins,tests,fun used h e hv =>
        back used (h.mark kind (List.ofFn w)) (e.mark _ _) hv⟩

private theorem emit_step (w : Fin 1 → Nat) :
    Related (perform BitOp.eval .output w) (step .output w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    simp only [perform] at r
    split at r
    · rename_i good
      simp only [State.feed] at r
      have recurs := (next (w 0)).1 (t := t.emit ⟨_,good⟩)
        (h := h.emit ⟨_,good⟩) ⟨e.gates,by simp [History.outputs,e.outputs],e.tests,e.scopes⟩ r
      simp only [input_bits] at recurs ⊢
      simpa only [step,dite_eq_left good,Computation.decisions,CircuitDescription.decisions,
        History.assigned,History.circuit,History.tests,History.gate,History.value] using! recurs
    · cases x <;> contradiction
  · intro n t a d rest run v ok
    simp only [step] at run
    split at run
    · rename_i good
      obtain ⟨valid,x,b,ins,tests,back⟩ := (next (w 0)).2 (t.emit ⟨_,good⟩) run v ok
      refine ⟨?_,x,b,?_,?_,?_⟩
      · simpa only [correct,History.gate] using! valid
      · simpa only [reads,History.gate] using! ins
      · simpa only [outcomes,History.tests] using! tests
      · intro used h e hv
        simp only [perform,dite_eq_left good,State.feed]
        exact back used (h.emit ⟨_,good⟩) ⟨e.gates,by simp [History.outputs,e.outputs],e.tests,e.scopes⟩ hv
    · contradiction

private theorem test_step {O : Type} (i : Nat) {y z : Unit → Build BitOp (O → Nat)}
    {s t : Unit → M (O → Nat)} (yes : Related (y ()) (s ())) (no : Related (z ()) (t ())) :
    Related (recordBranch i y z) (branch i s t) := by
  intro k l next
  have arm (b : Bool) : Correspond ((if b then y () else z ()) k) ((if b then s () else t ()) l) := by
    split
    · exact yes k l next
    · exact no k l next
  constructor
  · intro n h t' x u e r
    simp only [recordBranch] at r
    split at r
    · rename_i good
      let j : Fin n := ⟨i,good⟩
      obtain ⟨readIn,a,eq,keep⟩ := (arm (h.value j)).1 (t := t'.test j) (h := h.test j)
        ⟨e.gates,e.outputs,by simp [History.tests,e.tests],e.scopes⟩ r
      refine ⟨?_,h.value j :: a,?_,?_⟩
      · simpa only [input_bits,History.gate,History.value] using! readIn
      · simpa [Computation.decisions,CircuitDescription.decisions,History.assigned,
          History.circuit,History.tests,History.value] using! eq
      · intro rest
        simpa [branch,good,j] using! keep rest
    · cases x <;> contradiction
  · intro n t' a d rest run v ok
    cases a with
    | nil => contradiction
    | cons bit a =>
      simp [branch] at run
      obtain ⟨good,run⟩ := run
      · let j : Fin n := ⟨i,good⟩
        obtain ⟨valid,x,b,ins,tests,back⟩ := (arm bit).2 (t'.test j) run v ok
        refine ⟨?_,x,v i :: b,?_,?_,?_⟩
        · simpa only [correct,History.gate] using! valid
        · simpa only [reads,History.gate] using! ins
        · simpa [outcomes,History.tests,j] using! tests
        · intro used h e hv
          obtain ⟨head,tail⟩ := List.cons.inj used
          subst bit
          simp only [recordBranch,dite_eq_left good,hv ⟨i,good⟩]
          exact back tail (h.test j) ⟨e.gates,e.outputs,by simp [History.tests,e.tests],e.scopes⟩ hv

private theorem bind {A B : Type} {p : Build BitOp A} {q : M A}
    {f : A → Build BitOp B} {g : A → M B}
    (left : Related p q) (right : ∀ i, Related (f i) (g i)) :
    Related (p >>= f) (q >>= g) :=
  fun k l next => left _ _ fun i => right i k l next

private theorem pure_rel {A : Type} (x : A) : Related (pure x) (pure x) :=
  fun _ _ next => next x

open Dataflow in
private theorem loop {S X Y : Type} {n : Nat}
    (f : Fin n → (S ⊕ X → Nat) → Build BitOp (S ⊕ Y → Nat))
    (g : Fin n → (S ⊕ X → Nat) → M (S ⊕ Y → Nat))
    (step : ∀ i x, Related (f i x) (g i x)) (args : Batch S n X → Nat) :
    Related (iterateM f args) (iterateM g args) := by
  induction n with
  | zero => rw [iterateM,iterateM]; apply pure_rel
  | succ n ih =>
    rw [iterateM,iterateM]
    apply bind (step 0 _)
    intro _
    apply bind (ih _ _ (fun i => step i.succ) _)
    intro _
    apply pure_rel

private theorem graph {I O : Type} (p : Code BitOp I O) (x : I → Nat) :
    Related (p.runWith (Dataflow.Program.dispatch (perform BitOp.eval) record)
        (fun _ => recordBranch) x)
      (p.runWith (Dataflow.Program.dispatch step record) (fun _ => branch) x) := by
  induction p with
  | ret => exact pure_rel _
  | prim instr =>
    cases instr with
    | compute f =>
      rw [Dataflow.Program.runWith, Dataflow.Program.runWith, Dataflow.Program.dispatch, Dataflow.Program.dispatch]
      exact bind (record_step f _) (fun _ => pure_rel _)
    | action op =>
      rw [Dataflow.Program.runWith, Dataflow.Program.runWith, Dataflow.Program.dispatch, Dataflow.Program.dispatch]
      apply bind _ (fun _ => pure_rel _)
      cases op with
      | gate op => exact gate op _
      | output => exact emit_step _
      | input s =>
        cases s with
        | external => exact input_step _
        | _ =>
          intro k l _
          constructor
          · intro n h t x u e r
            cases x <;> contradiction
          · intro n t a d rest r
            contradiction
  | «let» _ _ _ left right =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact bind (left _) fun _ => right _
  | branch _ _ _ t f =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact test_step _ (t x) (f x)
  | scan _ _ body =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact loop _ _ (fun _ => body) _
  | annotate tag => exact tag.elim

private def initial : H 2 := .start (fun i => (.constant,i == 1))

private theorem closed_complete {p : Program BitOp 2} {x : Word} {u : Snapshot BitOp}
    (r : closed p x = some u) :
    u.2.assigned.inputBits = false :: true :: x ∧
    ∃ a, u.2.assigned.decisions = a ∧
      ∀ rest, read p (a ++ rest) = some (u.2.circuit,rest) :=
  (graph p Fin.val _ _ (fun _ => finish)).1 (h := initial) (t := initial) ⟨rfl,rfl,rfl,rfl⟩ r

theorem Description.inputs {p : Description} {x : Word} {c : Computation BitOp}
    (ran : p.execute x = some c) : c.inputBits = false :: true :: x := by
  obtain ⟨u,ok,rfl⟩ := Option.map_eq_some_iff.mp ran
  unfold Description.run at ok
  split at ok
  · contradiction
  exact (closed_complete ok).1

private theorem complete {p : Program BitOp 2} {x : Word} {u : Snapshot BitOp}
    (r : closed p x = some u) (tail : Word) :
    read p (u.2.assigned.decisions ++ tail) = some (u.2.circuit,tail) := by
  obtain ⟨_,a,decisions,ok⟩ := closed_complete r
  rw [decisions]
  exact ok tail

private theorem path_execute {p : Description} {x : Word} {c : Computation BitOp}
    (r : p.execute x = some c) : path p c.decisions = some c.circuit := by
  unfold Description.execute Description.run at r
  unfold path
  split at r
  · contradiction
  rename_i g linked
  obtain ⟨u,ran,rfl⟩ := Option.map_eq_some_iff.mp r
  have eq := complete ran []
  rw [List.append_nil] at eq
  rw [eq]; rfl

/-- Test the candidate's own trace against the advice. It must also
    satisfy every gate and carry exactly the input word with its constants. -/
private theorem path_iff {p : Description} {x : Word} {c : Computation BitOp} :
    p.execute x = some c ↔
      path p c.decisions = some c.circuit ∧ c.inputBits = false :: true :: x ∧
      c.Valid BitOp.eval := by
  constructor
  · intro ran
    exact ⟨path_execute ran, Description.inputs ran, Description.valid ran⟩
  rintro ⟨built,ins,valid⟩
  unfold Description.execute Description.run
  unfold path at built
  cases linked : p.link with
  | none => simp [linked] at built
  | some g =>
    simp only [linked] at built
    have decoded : read g c.decisions = some (c.circuit,[]) := by
      split at built
      · rename_i d eq
        rw [Option.some.inj built] at eq
        exact eq
      · contradiction
    let v (i : Nat) := if hi : i < c.circuit.size then c.trace ⟨i,hi⟩ else false
    have eq : label c.circuit v = c := by
      cases c with
      | mk d τ =>
        apply congrArg (Computation.mk d)
        funext i
        simp [v,i.isLt]
    obtain ⟨_,z,b,readIn,readTests,back⟩ :=
      (graph g Fin.val _ _ (fun _ => finish)).2 initial decoded v (eq.symm ▸ valid)
    rw [eq,ins] at readIn
    change false :: true :: x = v 0 :: v 1 :: z at readIn
    obtain ⟨a,t⟩ := List.cons.inj readIn
    obtain ⟨b',rfl⟩ := List.cons.inj t
    rw [eq] at readTests back
    change c.decisions = b at readTests
    apply back (by rw [readTests,List.append_nil]) initial ⟨rfl,rfl,rfl,rfl⟩
    intro i
    match i with
    | ⟨0,_⟩ => exact a
    | ⟨1,_⟩ => exact b'

private def restrict (ws : List (Fin n)) (v : Bits n) (i : Fin n) :=
  if i ∈ ws then some (v i) else none

private theorem assign_map (ws : List (Fin n)) (v : Bits n) :
    assign ws (ws.map v) = some (restrict ws v) := by
  induction ws with
  | nil => simp [assign,restrict,funext_iff]
  | cons i ws ih =>
    have ok : restrict ws v i ≠ some (!v i) := by
      unfold restrict
      split <;> simp
    simp only [List.map_cons,assign,ih,Option.bind,ite_eq_right ok]
    congr 1
    funext j
    by_cases e : j = i <;> simp [restrict,e]

private theorem assign_iff {ws : List (Fin n)} {a : Word} {f : Fin n → Option Bool}
    (ok : assign ws a = some f) (v : Bits n) :
    (∀ i b, f i = some b → v i = b) ↔ ws.map v = a := by
  induction ws generalizing a f with
  | nil => cases a <;> simp [assign] at ok <;> subst f <;> simp
  | cons i ws ih =>
    cases a with
    | nil => contradiction
    | cons b a =>
      simp only [assign,Option.bind_eq_some_iff] at ok
      obtain ⟨r,tail,h⟩ := ok
      split at h
      · contradiction
      rename_i ne
      cases Option.some.inj h
      rw [List.map_cons,List.cons.injEq,← ih tail]
      constructor
      · intro agree
        have head := agree i b (by simp)
        refine ⟨head,?_⟩
        intro j c e
        by_cases eq : j = i
        · subst j
          cases b <;> cases c <;> simp_all
        exact agree j c (by simp [eq,e])
      · rintro ⟨head,tail'⟩ j c val
        dsimp only at val
        split at val
        · subst j
          exact head.trans (Option.some.inj val)
        exact tail' _ _ val

theorem Description.unroll_execute {p : Description} {x : Word} {c : Computation BitOp}
    (r : p.execute x = some c) : p.unroll c.decisions = some ⟨c.circuit,c.circuit.tested c.trace⟩ := by
  unfold Description.unroll
  rw [path_execute r]
  simp [Computation.decisions,CircuitDescription.decisions,assign_map]
  rfl

private theorem decoded {p : Description} {a : Word} {d : CircuitDescription BitOp}
    {f : d.PartialTrace} (h : p.unroll a = some ⟨d,f⟩) :
    path p a = some d ∧ assign d.tests a = some f := by
  simp only [Description.unroll,Option.bind_eq_some_iff,Option.some.injEq] at h
  obtain ⟨_,r,_,s,e⟩ := h
  cases e
  exact ⟨r,s⟩

/-- Checking the partial trace checks every decision, in order. -/
theorem Description.agrees_iff {p : Description} {a : Word} {d : CircuitDescription BitOp}
    {f : d.PartialTrace} (built : p.unroll a = some ⟨d,f⟩) (v : d.Trace) :
    d.agrees f v ↔ d.decisions v = a :=
  assign_iff (decoded built).2 v

/-- No advice is attached to untested wires, even if their values
    could be inferred from the gate equations. -/
theorem Description.assigned_iff {p : Description} {a : Word} {d : CircuitDescription BitOp}
    {f : d.PartialTrace} (built : p.unroll a = some ⟨d,f⟩) (i : d.Gate) :
    (f i).isSome = true ↔ i ∈ d.tests := by
  let v : d.Trace := fun j => (f j).getD false
  have eq := (agrees_iff built v).mp (by intro j b h; simp [v,h])
  have h := (decoded built).2
  rw [← eq,CircuitDescription.decisions,assign_map] at h
  rw [← Option.some.inj h]
  simp [restrict]

theorem Description.execute_iff {p : Description} {x : Word} {c : Computation BitOp} :
    p.execute x = some c ↔
      p.unroll c.decisions = some ⟨c.circuit,c.circuit.tested c.trace⟩ ∧
      c.inputBits = false :: true :: x ∧ c.Valid BitOp.eval :=
  ⟨fun r => ⟨unroll_execute r,(path_iff.mp r).2⟩,
   fun ⟨h,t⟩ => path_iff.mpr ⟨(decoded h).1,t⟩⟩

/-- Any valid completion agreeing with the advice is the actual execution. -/
theorem Description.execute_of_unroll {p : Description} {a x : Word} {c : Computation BitOp}
    {f : c.circuit.PartialTrace} (built : p.unroll a = some ⟨c.circuit,f⟩)
    (ins : c.inputBits = false :: true :: x) (valid : c.Valid BitOp.eval)
    (agree : c.circuit.agrees f c.trace) : p.execute x = some c := by
  apply path_iff.mpr
  have eq : c.decisions = a := (agrees_iff built _).mp agree
  exact ⟨eq.symm ▸ (decoded built).1,ins,valid⟩

/-- Complete decision words are prefix-free and identify the full circuit. -/
theorem Description.wiring {p : Description} {x y : Word} {C D : Computation BitOp}
    (r : p.execute x = some C) (s : p.execute y = some D)
    (agree : C.decisions <+: D.decisions) :
    C.circuit = D.circuit ∧ C.decisions = D.decisions := by
  unfold Description.execute Description.run at r s
  split at r
  · contradiction
  rename_i g linked
  rw [linked] at s
  obtain ⟨u,ran,rfl⟩ := Option.map_eq_some_iff.mp r
  obtain ⟨v,ran',rfl⟩ := Option.map_eq_some_iff.mp s
  obtain ⟨tail,eq⟩ := agree
  have l := complete ran tail
  have m := complete ran' []
  rw [List.append_nil] at m
  rw [eq] at l
  obtain ⟨circuit,rfl⟩ := Prod.mk.inj (Option.some.inj (l.symm.trans m))
  exact ⟨circuit,by simpa using eq⟩
end Verity.Program
