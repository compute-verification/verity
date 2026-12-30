module

public import security.Proofs.Program

/-! The same graph folded over inputs and over branch outcomes. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Verity.Program
open Unroll
open BooleanValue
variable {Op : Nat → Type} {V : Type} {n : Nat}

private structure Same (h : History Op V n) (t : History Op Unit n) : Prop where
  gates : h.gate = t.gate
  outputs : h.outputs = t.outputs
  tests : h.tests = t.tests
  scopes : h.scopes = t.scopes

private theorem Same.eq {h : History Op V n} {t : History Op Unit n} (e : Same h t) : h.circuit = t.circuit := by
  unfold History.circuit
  rw [e.gates,e.tests,e.scopes]
  exact congrArg (fun out : List (Fin n) =>
    (⟨n,t.gate,out.length,out.get,.empty,t.tests,t.scopes.1.done.reverse⟩ : CircuitDescription Op)) e.outputs

private def label (d : CircuitDescription Op) (v : Nat → V) : Computation Op V :=
  ⟨d,fun i => v i.val⟩

private def reads (h : History Op Unit n) (v : Nat → V) :=
  (List.finRange n).filterMap fun i => if History.isOperation (h.gate i) then none else some (v i.val)

private theorem reads_eq (h : History Op Unit n) (v : Nat → V) :
    (label h.circuit v).inputs = reads h v := by
  simp only [label,Computation.inputs,History.computed_eq]
  rfl

private theorem input_values (h : History Op V n) : h.assigned.inputs =
    (List.finRange n).filterMap fun i =>
      if History.isOperation (h.gate i) then none else some (h.value i) := by
  simp only [Computation.inputs,History.assigned,History.computed_eq]
  rfl

private def outcomes (h : History Op Unit n) (v : Nat → V) := h.tests.map (fun i => v i.val)

variable (eval : ∀ {k}, Op k → (Fin k → V) → V)

private def correct (h : History Op Unit n) (v : Nat → V) : Prop :=
  ∀ i : Fin n, match h.gate i with
    | .input => True
    | .apply op src => v i.val = eval op (fun j => v (src j).val)

private theorem correct_of_valid (h : History Op Unit n) (v : Nat → V)
    (ok : (label h.circuit v).Valid eval) : correct eval h v := by
  intro i
  have a := ok i
  simp only [label, CircuitDescription.correctAt, History.circuit] at a
  cases e : h.gate i <;> rw [e] at a <;> exact a

private theorem earlier {h : History Op Unit n} {t : History Op Unit (n+1)} {v : Nat → V}
    (old : ∀ i : Fin n, t.gate i.castSucc = h.gate i)
    (ok : correct eval t v) : correct eval h v := by
  intro i
  have a := ok i.castSucc
  rw [old] at a
  cases e : h.gate i <;> rw [e] at a <;> exact a

private def matchesValues (h : History Op V n) (v : Nat → V) := ∀ i : Fin n, h.value i = v i.val

private theorem extend {h : History Op V n} {t : History Op V (n+1)} {v : Nat → V}
    (old : ∀ i : Fin n, t.value i.castSucc = h.value i)
    (last : t.value (Fin.last n) = v n) (ok : matchesValues h v) : matchesValues t v := by
  intro i
  cases i using Fin.lastCases with
  | last => exact last
  | cast i => exact (old i).trans (ok i)

variable [BooleanValue V]

/-- Allow an arbitrary suffix so the same proof rules out a complete
    decision word being a proper prefix of another. -/
private def Complete (f : Snapshot Op V → State Op V) (g : Snapshot Op Unit → Result Op) : Prop :=
  ∀ {n} {h : History Op V n} {t : History Op Unit n} {x u}, Same h t → (f ⟨_,h⟩).feed x = some u →
    u.2.assigned.inputs = h.assigned.inputs ++ x ∧
    ∃ a, u.2.assigned.decisions = h.assigned.decisions ++ a.map flag ∧
      ∀ rest, g ⟨_,t⟩ (a ++ rest) = some (u.2.circuit,rest)

/-- Restrict a valid final assignment to the prefix. If its decisions
    agree with the consumed bits, the suffix replays on its own inputs. -/
private def Sound (f : Snapshot Op V → State Op V) (g : Snapshot Op Unit → Result Op) : Prop :=
  ∀ {n} (t : History Op Unit n) {a d rest}, g ⟨_,t⟩ a = some (d,rest) →
    ∀ v, (label d v).Valid eval →
    correct eval t v ∧ ∃ x b,
      (label d v).inputs = reads t v ++ x ∧
      (label d v).decisions = outcomes t v ++ b ∧
      (∀ pre : Word, a = pre ++ rest → pre.map flag = b → ∀ h : History Op V n, Same h t → matchesValues h v →
        ((f ⟨_,h⟩).feed x).map (fun u => u.2.assigned) = some (label d v))

private def Correspond (f : Snapshot Op V → State Op V) (g : Snapshot Op Unit → Result Op) := Complete f g ∧ Sound eval f g

private theorem finish : Correspond eval State.done (fun h a => some (h.2.circuit,a)) := by
  constructor
  · intro n h t x u e ran
    cases x <;> simp [State.feed] at ran
    subst u
    exact ⟨by simp,[],by simp,fun _ => by simp [e.eq]⟩
  · intro n t a d rest ran v ok
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (Option.some.inj ran)
    refine ⟨correct_of_valid eval _ _ ok,[],[],by simp [reads_eq],by rw [List.append_nil]; rfl,?_⟩
    intro _ _ _ h e values
    change some h.assigned = some (label t.circuit v)
    rw [← e.eq]
    exact congrArg some (congrArg (Computation.mk h.circuit) (funext values))

private def Related {A : Type} (p : Build Op V A) (q : M Op A) :=
  ∀ k l, (∀ a, Correspond eval (k a) (l a)) → Correspond eval (p k) (q l)

private theorem input_step (w : Fin 0 → Nat) :
    Related eval (perform eval (.input .external) w) (step (.input .external) w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    cases x <;> simp only [perform,State.feed] at r <;> try contradiction
    rename_i b x
    obtain ⟨readIn,a,eq,keep⟩ := (next n).1 (h := h.input .external b) (t := t.input .external ())
      ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
        by simp [History.tests,e.tests],e.scopes⟩ r
    refine ⟨?_,a,?_,keep⟩
    · simpa [input_values,List.finRange_succ_last,History.gate,History.isOperation,
        History.value,Function.comp_def] using! readIn
    simpa only [Computation.decisions, CircuitDescription.decisions,History.assigned,
      History.circuit,History.tests,History.value,List.map_map,Function.comp_def,snoc_old] using eq
  · intro n t a d rest run v ok
    obtain ⟨valid,x,b,ins,tests,back⟩ := (next n).2 (t.input .external ()) run v ok
    refine ⟨earlier eval (h := t) (by simp [History.gate]) valid, v n :: x, b, ?_,?_,?_⟩
    · simpa [reads,List.finRange_succ_last,History.gate,History.isOperation,Function.comp_def] using! ins
    · simpa [outcomes,History.tests,Function.comp_def] using tests
    · intro pre used matchFlags h e hv
      exact back pre used matchFlags (h.input .external (v n))
        ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
          by simp [History.tests,e.tests],e.scopes⟩
        (extend (by simp [History.value]) (by simp [History.value]) hv)

private theorem gate {a : Nat} (g : Op a) (w : Fin a → Nat) :
    Related eval (perform eval (.gate g) w) (step (.gate g) w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    simp only [perform] at r
    split at r
    · rename_i good
      let src := fun i => (⟨_,good i⟩ : Fin n)
      obtain ⟨readIn,a,eq,keep⟩ := (next n).1 (h := h.apply g src (eval g (h.value ∘ src)))
        (t := t.apply g src ())
        ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
          by simp [History.tests,e.tests],e.scopes⟩ r
      refine ⟨?_,a,?_,?_⟩
      · simpa [input_values,List.finRange_succ_last,History.gate,History.isOperation,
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
      obtain ⟨valid,x,b,ins,tests,back⟩ := (next n).2 (t.apply g src ()) run v ok
      refine ⟨earlier eval (h := t) (by simp [History.gate]) valid,x,b,?_,?_,?_⟩
      · simpa [reads,List.finRange_succ_last,History.gate,History.isOperation,Function.comp_def] using! ins
      · simpa [outcomes,History.tests,Function.comp_def] using tests
      · intro pre used matchFlags h e hv
        simp only [perform,dite_eq_left good]
        apply back pre used matchFlags (h.apply g src (eval g (h.value ∘ src)))
          ⟨by simp [History.gate,e.gates],by simp [History.outputs,e.outputs],
            by simp [History.tests,e.tests],e.scopes⟩
        apply extend (by simp [History.value]) _ hv
        have last := valid (Fin.last n)
        simp only [History.gate,snoc_last] at last
        simp only [History.value,snoc_last]
        exact (congrArg (eval g) (funext fun i => hv (src i))).trans last.symm
    · contradiction

omit [BooleanValue V] in
private theorem Same.mark {h : History Op V n} {t : History Op Unit n} (e : Same h t) (b : Boundary) (w : List Nat) :
    Same (h.mark b w) (t.mark b w) :=
  ⟨e.gates,e.outputs,e.tests,by simp [History.scopes,e.scopes]⟩

private theorem record_step {m K} (b : Binding m K) (w : Fin m → Nat) :
    Related eval (record b w) (record b w) := by
  cases b with
  | record kind =>
    intro k l next
    have recurs := next (Thunk.mk fun _ => Empty.elim)
    constructor
    · intro n h t x u e r
      have hit := recurs.1 (h := h.mark kind (List.ofFn w)) (t := t.mark kind (List.ofFn w))
        (e.mark _ _) r
      simp only [input_values] at hit ⊢
      simpa only [History.gate,History.value,Computation.decisions,CircuitDescription.decisions,
        History.assigned,History.circuit,History.tests] using! hit
    · intro n t a d rest run v ok
      obtain ⟨valid,x,b,ins,tests,back⟩ := recurs.2 (t.mark kind (List.ofFn w)) run v ok
      exact ⟨valid,x,b,ins,tests,fun pre used matchFlags h e hv =>
        back pre used matchFlags (h.mark kind (List.ofFn w)) (e.mark _ _) hv⟩

private theorem emit_step (w : Fin 1 → Nat) :
    Related eval (perform eval .output w) (step .output w) := by
  intro k l next
  constructor
  · intro n h t x u e r
    simp only [perform] at r
    split at r
    · rename_i good
      simp only [State.feed] at r
      have recurs := (next (w 0)).1 (t := t.emit ⟨_,good⟩)
        (h := h.emit ⟨_,good⟩) ⟨e.gates,by simp [History.outputs,e.outputs],e.tests,e.scopes⟩ r
      simp only [input_values] at recurs ⊢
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
      · intro pre used matchFlags h e hv
        simp only [perform,dite_eq_left good,State.feed]
        exact back pre used matchFlags (h.emit ⟨_,good⟩) ⟨e.gates,by simp [History.outputs,e.outputs],e.tests,e.scopes⟩ hv
    · contradiction

private theorem test_step {O : Type} (i : Nat) {y z : Unit → Build Op V (O → Nat)}
    {s t : Unit → M Op (O → Nat)} (yes : Related eval (y ()) (s ())) (no : Related eval (z ()) (t ())) :
    Related eval (recordBranch i y z) (branch i s t) := by
  intro k l next
  have arm (b : Bool) : Correspond eval ((if b then y () else z ()) k) ((if b then s () else t ()) l) := by
    split
    · exact yes k l next
    · exact no k l next
  constructor
  · intro n h t' x u e r
    simp only [recordBranch] at r
    split at r
    · rename_i good
      let j : Fin n := ⟨i,good⟩
      cases test : read? (h.value ⟨i,good⟩) with
      | none =>
        simp only [test] at r
        cases x <;> contradiction
      | some bit =>
        simp only [test] at r
        have value := (read_iff _ _).mp test
        obtain ⟨readIn,a,eq,keep⟩ := (arm bit).1 (t := t'.test j) (h := h.test j)
          ⟨e.gates,e.outputs,by simp [History.tests,e.tests],e.scopes⟩ r
        refine ⟨?_,bit :: a,?_,?_⟩
        · simpa only [input_values,History.gate,History.value] using! readIn
        · simpa [Computation.decisions,CircuitDescription.decisions,History.assigned,
            History.circuit,History.tests,History.value,j,value] using! eq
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
        · intro pre used matchFlags h e hv
          cases pre with
          | nil => contradiction
          | cons b' pre =>
            obtain ⟨rfl,tail⟩ := List.cons.inj used
            obtain ⟨head,flags⟩ := List.cons.inj matchFlags
            have test := (read_iff _ _).mpr head.symm
            simp only [recordBranch,dite_eq_left good,hv ⟨i,good⟩,test]
            exact back pre tail flags (h.test j) ⟨e.gates,e.outputs,by simp [History.tests,e.tests],e.scopes⟩ hv

private theorem bind {A B : Type} {p : Build Op V A} {q : M Op A}
    {f : A → Build Op V B} {g : A → M Op B}
    (left : Related eval p q) (right : ∀ i, Related eval (f i) (g i)) :
    Related eval (p >>= f) (q >>= g) :=
  fun k l next => left _ _ fun i => right i k l next

private theorem pure_rel {A : Type} (x : A) : Related eval (pure x) (pure x) :=
  fun _ _ next => next x

open Dataflow in
private theorem loop {S X Y : Type} {n : Nat}
    (f : Fin n → (S ⊕ X → Nat) → Build Op V (S ⊕ Y → Nat))
    (g : Fin n → (S ⊕ X → Nat) → M Op (S ⊕ Y → Nat))
    (step : ∀ i x, Related eval (f i x) (g i x)) (args : Batch S n X → Nat) :
    Related eval (iterateM f args) (iterateM g args) := by
  induction n with
  | zero => rw [iterateM,iterateM]; apply pure_rel eval
  | succ n ih =>
    rw [iterateM,iterateM]
    apply bind eval (step 0 _)
    intro _
    apply bind eval (ih _ _ (fun i => step i.succ) _)
    intro _
    apply pure_rel eval

private theorem graph {I O : Type} (p : Code Op I O) (x : I → Nat) :
    Related eval (p.runWith (Dataflow.Program.dispatch (perform eval) record)
        (fun _ => recordBranch) x)
      (p.runWith (Dataflow.Program.dispatch step record) (fun _ => branch) x) := by
  induction p with
  | ret => exact pure_rel eval _
  | prim instr =>
    cases instr with
    | compute f =>
      rw [Dataflow.Program.runWith, Dataflow.Program.runWith, Dataflow.Program.dispatch, Dataflow.Program.dispatch]
      exact bind eval (record_step eval f _) (fun _ => pure_rel eval _)
    | action op =>
      rw [Dataflow.Program.runWith, Dataflow.Program.runWith, Dataflow.Program.dispatch, Dataflow.Program.dispatch]
      apply bind eval _ (fun _ => pure_rel eval _)
      cases op with
      | gate op => exact gate eval op _
      | output => exact emit_step eval _
      | input s =>
        cases s with
        | external => exact input_step eval _
        | _ =>
          intro k l _
          constructor
          · intro n h t x u e r
            cases x <;> contradiction
          · intro n t a d rest r
            contradiction
  | «let» _ _ _ left right =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact bind eval (left _) fun _ => right _
  | branch _ _ _ t f =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact test_step eval _ (t x) (f x)
  | scan _ _ body =>
    rw [Dataflow.Program.runWith, Dataflow.Program.runWith]
    exact loop eval _ _ (fun _ => body) _
  | annotate tag => exact tag.elim


variable {eval}

private theorem closed_complete {p : Program Op n} {x : Fin n → V} {xs : List V}
    {u : Snapshot Op V} (r : closed eval p x xs = some u) :
    u.2.assigned.inputs = List.ofFn x ++ xs ∧
    ∃ a : Word, u.2.assigned.decisions = a.map flag ∧
      ∀ rest, read p (a ++ rest) = some (u.2.circuit,rest) := by
  obtain ⟨ins,a,tests,keep⟩ := (graph eval p Fin.val _ _ (fun _ => finish eval)).1
    (h := .start fun i => (.constant,x i)) (t := .start fun _ : Fin n => (.constant,()))
    ⟨rfl,rfl,rfl,rfl⟩ r
  refine ⟨ins.trans ?_,a,tests,keep⟩
  simp [input_values,History.gate,History.value,History.isOperation,List.finRange,List.map_ofFn,Function.comp_def]

private theorem of_path {p : Program Op n} {x : Fin n → V} {xs : List V}
    {c : Computation Op V} {a : Word}
    (built : path p a = some c.circuit) (ins : c.inputs = List.ofFn x ++ xs)
    (valid : c.Valid eval) (tests : c.decisions = a.map flag) :
    execute eval p x xs = some c := by
  have decoded : read p a = some (c.circuit,[]) := by
    unfold path at built
    split at built
    · rename_i d eq
      rw [Option.some.inj built] at eq
      exact eq
    · contradiction
  let v (i : Nat) := if hi : i < c.circuit.size then c.trace ⟨i,hi⟩ else flag false
  have eq : label c.circuit v = c := by
    cases c with
    | mk d τ =>
      apply congrArg (Computation.mk d)
      funext i
      simp [v,i.isLt]
  obtain ⟨_,z,b,readIn,readTests,back⟩ :=
    (graph eval p Fin.val _ _ (fun _ => finish eval)).2
      (.start fun _ : Fin n => (.constant,())) decoded v (eq.symm ▸ valid)
  rw [eq,ins] at readIn
  have inputEq : List.ofFn x ++ xs = List.ofFn (fun i : Fin n => v i.val) ++ z := by
    simpa [reads,History.gate,History.isOperation,List.finRange,List.map_ofFn,Function.comp_def] using readIn
  obtain ⟨first,rfl⟩ := List.append_inj inputEq (by simp)
  rw [eq] at readTests back
  change c.decisions = b at readTests
  apply back a (by simp) (tests.symm.trans readTests) (.start fun i => (.constant,x i)) ⟨rfl,rfl,rfl,rfl⟩
  intro i
  have atWire := congrArg (fun l => l[i.val]?) first
  simpa [List.getElem?_ofFn,i.isLt,History.value] using atWire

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
    (ok : assign ws a = some f) (v : Fin n → V) :
    (∀ i b, f i = some b → v i = flag b) ↔ ws.map v = a.map flag := by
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
      rw [List.map_cons,List.map_cons,List.cons.injEq,← ih tail]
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
          exact head.trans (congrArg flag (Option.some.inj val))
        exact tail' _ _ val


private theorem flags_iff {vs : List V} {a : Word} :
    vs.mapM read? = some a ↔ vs = a.map flag := by
  induction vs generalizing a with
  | nil => cases a <;> simp
  | cons x xs ih =>
    cases a <;> simp [List.mapM_cons,Option.bind_eq_some_iff,ih,read_iff]

private theorem assigned {d : CircuitDescription Op} {a : Word} {v : d.Trace V}
    (h : d.decisions v = a.map flag) :
    assign d.tests a = some (d.tested v) := by
  let b := fun i => (read? (v i)).getD false
  have atTest (i) (hi : i ∈ d.tests) : read? (v i) = some (b i) := by
    have mem : v i ∈ a.map flag := h ▸ List.mem_map_of_mem hi
    obtain ⟨bit,_,hb⟩ := List.mem_map.mp mem
    simp [b,(read_iff _ _).mpr hb.symm]
  have eq : d.tests.map b = a := by
    change d.tests.map ((fun z => (read? z).getD false) ∘ v) = a
    rw [← List.map_map,show d.tests.map v = _ from h,List.map_map]
    have r (x : Bool) : read? (flag (V := V) x) = some x := (read_iff _ _).mpr rfl
    simp [Function.comp_def,r]
  rw [← eq,assign_map]
  congr 1
  funext i
  by_cases hi : i ∈ d.tests
  · simp [restrict,CircuitDescription.tested,hi,atTest i hi]
  · simp [restrict,CircuitDescription.tested,hi]

private theorem decoded {p : Program Op n} {a : Word} {d : CircuitDescription Op}
    {f : d.PartialTrace} (h : unroll p a = some ⟨d,f⟩) :
    path p a = some d ∧ assign d.tests a = some f := by
  simp only [unroll,Option.bind_eq_some_iff,Option.some.injEq] at h
  obtain ⟨_,r,_,s,e⟩ := h
  cases e
  exact ⟨r,s⟩

/-- Checking the partial trace checks every decision, in order. -/
theorem agrees_iff {p : Program Op n} {a : Word} {d : CircuitDescription Op}
    {f : d.PartialTrace} (built : unroll p a = some ⟨d,f⟩) (v : d.Trace V) :
    d.agrees f v ↔ d.decisions v = a.map flag :=
  assign_iff (decoded built).2 v

/-- No advice is attached to untested wires, even if their values
    could be inferred from the gate equations. -/
theorem assigned_iff {p : Program Op n} {a : Word} {d : CircuitDescription Op}
    {f : d.PartialTrace} (built : unroll p a = some ⟨d,f⟩) (i : d.Gate) :
    (f i).isSome = true ↔ i ∈ d.tests := by
  let v : d.Trace := fun j => (f j).getD false
  have eq := (agrees_iff built v).mp (by intro j b h; simp [v,h]; rfl)
  have h := (decoded built).2
  change d.decisions v = a.map id at eq
  simp only [List.map_id] at eq
  rw [← eq,CircuitDescription.decisions,assign_map] at h
  rw [← Option.some.inj h]
  simp [restrict]


/-- Reading the tested flags of a run recovers its precise circuit and
    their partial trace without evaluating any gate a second time. -/
theorem unroll_execute {p : Program Op n} {x : Fin n → V} {xs : List V}
    {c : Computation Op V} (r : execute eval p x xs = some c) :
    c.advice?.bind (unroll p) = some ⟨c.circuit,c.circuit.tested c.trace⟩ := by
  obtain ⟨u,ran,rfl⟩ := Option.map_eq_some_iff.mp r
  obtain ⟨_,a,tests,keep⟩ := closed_complete ran
  specialize keep []
  rw [List.append_nil] at keep
  have word : u.2.assigned.advice? = some a := flags_iff.mpr tests
  rw [word]
  have h : path p a = some u.2.assigned.circuit := by simp [path,keep,History.assigned]
  simp only [Option.bind_some,unroll,h,assigned tests]

/-- Every valid agreeing completion on the stated inputs is an execution. -/
theorem execute_of_unroll {p : Program Op n} {x : Fin n → V} {xs : List V} {a : Word}
    {c : Computation Op V} {f : c.circuit.PartialTrace}
    (built : unroll p a = some ⟨c.circuit,f⟩)
    (ins : c.inputs = List.ofFn x ++ xs) (valid : c.Valid eval)
    (agree : c.circuit.agrees f c.trace) : execute eval p x xs = some c :=
  of_path (decoded built).1 ins valid ((agrees_iff built _).mp agree)

theorem execute_iff {p : Program Op n} {x : Fin n → V} {xs : List V}
    {c : Computation Op V} :
    execute eval p x xs = some c ↔
      c.advice?.bind (unroll p) = some ⟨c.circuit,c.circuit.tested c.trace⟩ ∧
      c.inputs = List.ofFn x ++ xs ∧ c.Valid eval := by
  constructor
  · intro r
    refine ⟨unroll_execute r,?_⟩
    obtain ⟨u,ok,rfl⟩ := Option.map_eq_some_iff.mp r
    exact ⟨(closed_complete ok).1,closed_valid ok⟩
  rintro ⟨h,ins,valid⟩
  obtain ⟨a,word,built⟩ := Option.bind_eq_some_iff.mp h
  exact of_path (decoded built).1 ins valid (flags_iff.mp word)


/- The binary format fixes two input constants. Its laws specialize
   the same graph theorem. -/
private theorem bits_advice (c : Computation BitOp) : c.advice? = some c.decisions := by
  change c.decisions.mapM some = some c.decisions
  induction c.decisions <;> simp_all

private theorem bit_inputs (x : Word) :
    List.ofFn (fun i : Fin 2 => i == 1) ++ x = false :: true :: x := rfl

theorem Description.execute_iff {p : Description} {x : Word} {c : Computation BitOp} :
    p.execute x = some c ↔
      p.unroll c.decisions = some ⟨c.circuit,c.circuit.tested c.trace⟩ ∧
      c.inputs = false :: true :: x ∧ c.Valid BitOp.eval := by
  unfold Description.execute Description.run Description.unroll
  cases linked : p.link with
  | none => simp
  | some g =>
    change Program.execute BitOp.eval g (fun i => i == 1) x = some c ↔ _
    rw [Program.execute_iff,bits_advice,bit_inputs]
    rfl

theorem Description.inputs {p : Description} {x : Word} {c : Computation BitOp}
    (ran : p.execute x = some c) : c.inputs = false :: true :: x :=
  (execute_iff.mp ran).2.1

theorem Description.unroll_execute {p : Description} {x : Word} {c : Computation BitOp}
    (r : p.execute x = some c) : p.unroll c.decisions = some ⟨c.circuit,c.circuit.tested c.trace⟩ :=
  (execute_iff.mp r).1

theorem Description.agrees_iff {p : Description} {a : Word} {d : CircuitDescription BitOp}
    {f : d.PartialTrace} (built : p.unroll a = some ⟨d,f⟩) (v : d.Trace) :
    d.agrees f v ↔ d.decisions v = a := by
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp built
  have eq := Program.agrees_iff h v
  change d.agrees f v ↔ d.decisions v = a.map id at eq
  simpa using eq

theorem Description.assigned_iff {p : Description} {a : Word} {d : CircuitDescription BitOp}
    {f : d.PartialTrace} (built : p.unroll a = some ⟨d,f⟩) (i : d.Gate) :
    (f i).isSome = true ↔ i ∈ d.tests := by
  obtain ⟨_,_,h⟩ := Option.bind_eq_some_iff.mp built
  exact Program.assigned_iff h i

theorem Description.execute_of_unroll {p : Description} {a x : Word} {c : Computation BitOp}
    {f : c.circuit.PartialTrace} (built : p.unroll a = some ⟨c.circuit,f⟩)
    (ins : c.inputs = false :: true :: x) (valid : c.Valid BitOp.eval)
    (agree : c.circuit.agrees f c.trace) : p.execute x = some c := by
  obtain ⟨g,link,ok⟩ := Option.bind_eq_some_iff.mp built
  unfold Description.execute Description.run
  rw [link]
  exact Program.execute_of_unroll (x := fun i => i == 1) (xs := x) ok ins valid agree

private theorem complete {p : Program BitOp 2} {x : Word} {u : Snapshot BitOp}
    (r : closed BitOp.eval p (fun i => i == 1) x = some u) (tail : Word) :
    read p (u.2.assigned.decisions ++ tail) = some (u.2.circuit,tail) := by
  obtain ⟨_,a,decisions,ok⟩ := closed_complete r
  change u.2.assigned.decisions = a.map id at decisions
  simp only [List.map_id] at decisions
  rw [decisions]
  exact ok tail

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
