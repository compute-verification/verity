module

public import security.Proofs.Foundations
public import verity.circuits.Evaluation
public import verity.circuits.ProgramCode
public import verity.circuits.Query

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Program
variable {V : Type} {Op : Nat → Type} {n a : Nat}
@[simp] theorem snoc_old {motive : Fin (n+1) → Type} {last old} (i : Fin n) :
    snoc (motive := motive) last old i.castSucc = old i := by
  simp [snoc]

@[simp] theorem snoc_last {motive : Fin (n+1) → Type} {last old} :
    snoc (motive := motive) last old (Fin.last n) = last := by
  simp [snoc]

namespace History
theorem sends (h : History Op V n) : h.outputs.map h.value = h.sent := by
  induction h with
  | start => rfl
  | test h i ih => exact ih
  | mark h _ _ ih => exact ih
  | emit h i ih => simp [outputs,value,sent,ih]
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [outputs,List.map_map,value,sent]
    simpa only [Function.comp_def,snoc_old] using ih

variable (eval : ∀ {k}, Op k → (Fin k → V) → V)

private theorem earlier {h : History Op V n} {next : History Op V (n+1)}
    (v : Valid eval h) (gates : ∀ i, next.gate i.castSucc = h.gate i)
    (same : ∀ i, next.value i.castSucc = h.value i) (i : Fin n) :
    next.circuit.correctAt eval next.value i.castSucc := by
  have old := v i
  unfold CircuitDescription.correctAt at old ⊢
  simp only [circuit,gates,same] at old ⊢
  cases g : h.gate i with
  | input => trivial
  | apply op args =>
    rw [g] at old
    refine (show h.value i = _ from old).trans ?_
    apply congrArg (eval op)
    funext j
    exact (same ((args j).castLE (Nat.le_of_lt i.isLt))).symm

theorem take (h : History Op V n) (ok : Valid eval h) (s : Source) (b : V) :
    Valid eval (h.input s b) := by
  intro i
  cases i using Fin.lastCases with
  | last => simp [CircuitDescription.correctAt,circuit,gate]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem calculate (h : History Op V n) (ok : Valid eval h) (op : Op a) (args : Fin a → Fin n) :
    Valid eval (h.apply op args (eval op (h.value ∘ args))) := by
  intro i
  cases i using Fin.lastCases with
  | last =>
    simp only [CircuitDescription.correctAt,circuit,gate,snoc_last,value]
    apply congrArg (eval op)
    funext j
    change h.value (args j) = snoc (motive := fun _ => V) (eval op (h.value ∘ args)) h.value (args j).castSucc
    rw [snoc_old]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem test_valid (h : History Op V n) (ok : Valid eval h) (i : Fin n) :
    Valid eval (h.test i) := by
  intro g
  have v := ok g
  simp only [CircuitDescription.correctAt,circuit,gate,value] at v ⊢
  cases e : h.gate g <;> rw [e] at v <;> exact v

theorem transmit (h : History Op V n) (ok : Valid eval h) (i : Fin n) :
    Valid eval (h.emit i) := by
  intro g
  have v := ok g
  simp only [CircuitDescription.correctAt,circuit,gate,value] at v ⊢
  cases e : h.gate g <;> rw [e] at v <;> exact v

theorem execution (h : History Op V n) :
    List.ofFn (h.assigned.trace ∘ h.circuit.output) = h.sent := by
  change List.ofFn (h.value ∘ h.outputs.get) = h.sent
  rw [← List.map_ofFn]
  rw [show List.ofFn h.outputs.get = h.outputs from List.ofFn_getElem, sends]

end History
end Verity.Program

/- A successful prefix may be waiting for its next input or send.
   A channel mismatch or an unexpected action fails immediately. -/
set_option autoImplicit false
namespace Verity.Program
variable {V : Type} {Op : Nat → Type} {n m : Nat} (eval : ∀ {k}, Op k → (Fin k → V) → V)

namespace History

/-- Earlier gates, values, tests and sends survive.
    The continuations may execute entirely different code. -/
structure Extends (h : History Op V n) (t : History Op V m) : Prop where
  size : n ≤ m
  gates : ∀ i, t.gate (i.castLE size) = h.gate i
  values : ∀ i, t.value (i.castLE size) = h.value i
  messages : h.sent <+: t.sent
  tests : h.tests.map Fin.val <+: t.tests.map Fin.val

theorem refl (h : History Op V n) : h.Extends h :=
  ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,List.prefix_refl _,List.prefix_refl _⟩

theorem Extends.trans {k} {h : History Op V n} {t : History Op V m} {z : History Op V k}
    (a : h.Extends t) (b : t.Extends z) : h.Extends z :=
  ⟨Nat.le_trans a.size b.size,fun i => (b.gates (i.castLE a.size)).trans (a.gates i),
    fun i => (b.values (i.castLE a.size)).trans (a.values i),a.messages.trans b.messages,a.tests.trans b.tests⟩

def isOperation : {i : Nat} → Gate Op i → Bool
  | _, .input => false
  | _, .apply .. => true

theorem computed_eq (h : History Op V n) :
    h.circuit.computed = fun i => isOperation (h.gate i) := by
  funext i
  simp only [CircuitDescription.computed,circuit]
  cases h.gate i <;> rfl

theorem count (h : History Op V n) :
    ((List.finRange n).filter h.circuit.computed).length = h.operations := by
  have step (k : Nat) (f : Fin (k+1) → Bool) :
      ((List.finRange (k+1)).filter f).length =
      ((List.finRange k).filter (f ∘ Fin.castSucc)).length + if f (Fin.last k) then 1 else 0 := by
    rw [List.finRange_succ_last,List.filter_append,List.length_append,List.filter_map]
    cases e : f (Fin.last k) <;> simp [e]
  rw [computed_eq]
  change ((List.finRange n).filter (fun i : Fin n => isOperation (h.gate i))).length = h.operations
  induction h with
  | start => simp [gate,operations,isOperation,List.filter_eq_nil_iff]
  | test h _ ih | emit h _ ih | mark h _ _ ih => simpa only [gate,operations] using ih
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [step]
    simp only [gate,Function.comp_def,snoc_old,
      snoc_last,operations] at *
    simpa [isOperation] using ih

theorem work_eq (h : History Op V n) : h.work = h.circuit.unitWork := by
  have eq := congrArg List.length h.sends
  simp only [List.length_map] at eq
  unfold work CircuitDescription.unitWork
  rw [← h.count, ← eq]
  rfl

theorem input_extends (h : History Op V n) (s : Source) (b : V) :
    h.Extends (h.input s b) :=
  ⟨Nat.le_succ _, fun i => snoc_old i,
    fun i => by simp only [value]; erw [snoc_old (motive := fun _ => V) i],
    List.prefix_refl _, by simp [tests,Function.comp_def]⟩

theorem apply_extends {a} (h : History Op V n) (g : Op a) (w : Fin a → Fin n) (b : V) :
    h.Extends (h.apply g w b) :=
  ⟨Nat.le_succ _, fun i => snoc_old i,
    fun i => by simp only [value]; erw [snoc_old (motive := fun _ => V) i],
    List.prefix_refl _, by simp [tests,Function.comp_def]⟩

end History

/-- Every possible resumption extends the circuit and adds exactly one
    transmitted value at an output and none at an input. -/
def State.Safe : State Op V → Prop
  | .done h | .invalid h => h.2.Valid eval
  | .input h _ k => h.2.Valid eval ∧ ∀ b,
    h.2.Extends (k b).history ∧ (k b).history.sent = h.2.sent ∧ (k b).Safe
  | .output h k => h.2.Valid eval ∧ h.2.Extends (k ()).history ∧
    (k ()).history.sent.length = h.2.sent.length + 1 ∧ (k ()).Safe

private def Ready (h : Snapshot Op V) (q : State Op V) :=
  h.2.Extends q.history ∧ q.history.sent = h.2.sent ∧ q.Safe eval

section
variable (R : (Snapshot Op V → State Op V) → Prop)

/-- A fragment passes wire references to its continuation. -/
def Preserves {α : Type} (p : Build Op V α) :=
  ∀ k : α → Snapshot Op V → State Op V, (∀ a, R (k a)) → R (p k)

private theorem pure_preserves {α : Type} (a : α) : Preserves R (pure a) :=
  fun _ hk => hk a

private theorem bind_preserves {α β : Type} {p : Build Op V α} {f : α → Build Op V β}
    (hp : Preserves R p) (hf : ∀ a, Preserves R (f a)) : Preserves R (p >>= f) :=
  fun k hk => hp _ fun a => hf a k hk

open Dataflow in
private theorem iterate_preserves {S X Y : Type} {t : Nat}
    (f : Fin t → ((S ⊕ X) → Nat) → Build Op V ((S ⊕ Y) → Nat))
    (safe : ∀ i x, Preserves R (f i x)) (args : Batch S t X → Nat) :
    Preserves R (iterateM f args) := by
  induction t with
  | zero => rw [iterateM]; apply pure_preserves
  | succ t ih =>
    rw [iterateM]
    apply bind_preserves R (safe 0 _)
    intro _
    apply bind_preserves R (ih _ (fun i => safe i.succ) _)
    intro _
    apply pure_preserves

/-- Interface records consume no wires and preserve all existing values. -/
theorem fold_preserves [BooleanValue V]
    (step : ∀ {a} (op : Node Op a) src, Preserves R (perform eval op src))
    (mark : ∀ {a K} (b : Binding a K) src, Preserves R (record b src))
    (branch : ∀ {O : Type} i (t f : Unit → Build Op V (O → Nat)),
      Preserves R (t ()) → Preserves R (f ()) → Preserves R (recordBranch i t f))
    {I O : Type} (p : Code Op I O) (x : I → Nat) :
    Preserves R (p.runWith (Dataflow.Program.dispatch (perform eval) record) (fun _ => recordBranch) x) := by
  induction p with
  | ret => exact pure_preserves _ _
  | prim instr =>
    cases instr with
    | action op => exact bind_preserves R (step op _) fun _ => pure_preserves R _
    | compute f => exact bind_preserves R (mark f _) fun _ => pure_preserves R _
  | «let» _ _ _ left right =>
    rw [Dataflow.Program.runWith]
    exact bind_preserves R (left _) fun _ => right _
  | branch _ _ _ t f =>
    rw [Dataflow.Program.runWith]
    apply branch
    · exact t x
    · exact f x
  | scan _ _ body =>
    rw [Dataflow.Program.runWith]
    exact iterate_preserves R _ (fun _ => body) _
  | annotate tag => exact tag.elim

end

private abbrev Good {α : Type} (p : Build Op V α) :=
  Preserves (fun q => ∀ h, h.2.Valid eval → Ready eval h (q h)) p

private theorem perform_good {a} (op : Node Op a) (src : Fin a → Nat) :
    Good eval (perform eval op src) := by
  intro k hk h valid
  obtain ⟨j,h⟩ := h
  change h.Valid eval at valid
  cases op with
  | input s =>
    refine ⟨h.refl,rfl,?_⟩
    simp only [perform,State.Safe]
    refine ⟨valid,fun b => ?_⟩
    obtain ⟨more,same,safe⟩ := hk j ⟨_,h.input s b⟩ (h.take eval valid s b)
    exact ⟨(h.input_extends s b).trans more,same,safe⟩
  | gate g =>
    simp only [perform]
    split
    · rename_i ok
      let w := fun i => (⟨src i,ok i⟩ : Fin j)
      obtain ⟨more,same,safe⟩ := hk j ⟨_,h.apply g w (eval g (h.value ∘ w))⟩ (h.calculate eval valid g w)
      exact ⟨(h.apply_extends g w _).trans more,same,safe⟩
    · exact ⟨h.refl,rfl,valid⟩
  | output =>
    simp only [perform]
    split
    · rename_i ok
      let i : Fin j := ⟨src 0,ok⟩
      obtain ⟨more,same,safe⟩ := hk (src 0) ⟨_,h.emit i⟩ (h.transmit eval valid i)
      have e : h.Extends (h.emit i) := ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,⟨_,rfl⟩,List.prefix_refl _⟩
      refine ⟨h.refl,rfl,valid,e.trans more,?_,safe⟩
      rw [same]
      simp [History.sent]
    · exact ⟨h.refl,rfl,valid⟩

private theorem record_good {n K} (b : Binding n K) (w : Fin n → Nat) :
    Good eval (record b w) := by
  cases b with
  | record kind =>
    intro k hk h valid
    let t := h.2.mark kind (List.ofFn w)
    have ok : t.Valid eval := by
      intro i
      have v := valid i
      simp only [CircuitDescription.correctAt,History.circuit,t,History.gate,History.value] at v ⊢
      cases e : h.2.gate i <;> rw [e] at v <;> exact v
    obtain ⟨more,same,safe⟩ := hk (Thunk.mk fun _ => Empty.elim) ⟨_,t⟩ ok
    have ext : h.2.Extends t := ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,
      List.prefix_refl _, List.prefix_refl _⟩
    exact ⟨ext.trans more,same,safe⟩

private theorem choose_good [BooleanValue V] {a : Type} (i : Nat)
    (t f : Unit → Build Op V (a → Nat))
    (yes : Good eval (t ())) (no : Good eval (f ())) :
    Good eval (recordBranch i t f) := by
  intro k hk h valid
  unfold recordBranch
  split
  · rename_i ok
    let j := (⟨i,ok⟩ : Fin h.1)
    have e : h.2.Extends (h.2.test j) :=
      ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,List.prefix_refl _,
        by simp [History.tests]⟩
    dsimp only
    cases b : BooleanValue.read? (h.2.value ⟨i,ok⟩) with
    | none => exact ⟨h.2.refl,rfl,valid⟩
    | some bit =>
      have step : Good eval (if bit then t () else f ()) := by split <;> assumption
      obtain ⟨ext,same,safe⟩ := step k hk ⟨_,h.2.test j⟩ (h.2.test_valid eval valid j)
      exact ⟨e.trans ext,same,safe⟩
  · exact ⟨h.2.refl,rfl,valid⟩

private theorem initial [BooleanValue V] (p : Program Op n) (x : Fin n → Initial × V) :
    Ready eval ⟨_, .start x⟩ (start eval p x) :=
  fold_preserves eval _ (perform_good eval) (record_good eval) (choose_good eval) p Fin.val (fun _ => .done)
    (fun _ h v => ⟨h.2.refl,rfl,v⟩) _ (fun _ => trivial)

variable {eval}

theorem start_safe [BooleanValue V] (p : Program Op n) (x : Fin n → Initial × V) :
    (start eval p x).Safe eval := (initial eval p x).2.2

theorem State.Safe.valid {q : State Op V} (h : q.Safe eval) : q.history.Valid eval := by
  cases q <;> simp only [State.Safe] at h <;> first | exact h | exact h.1

def sends : List (Event V) → Nat
  | [] => 0
  | .deliver .. :: es => sends es
  | .transmit :: es => sends es + 1

variable {q r : State Op V}

private theorem advance_safe {e : Event V} (safe : q.Safe eval) (ok : q.advance e = some r) :
    r.Safe eval ∧ q.history.Extends r.history ∧
      r.history.sent.length = q.history.sent.length + sends [e] := by
  cases q <;> cases e <;> simp only [State.advance] at ok <;> try contradiction
  · rename_i h s k t b
    split at ok <;> try contradiction
    cases Option.some.inj ok
    rw [State.Safe] at safe
    obtain ⟨ext,same,good⟩ := safe.2 b
    exact ⟨good,ext,congrArg List.length same⟩
  · cases Option.some.inj ok
    rw [State.Safe] at safe
    exact ⟨safe.2.2.2,safe.2.1,safe.2.2.1⟩

theorem State.Safe.run {xs : List (Event V)} (safe : q.Safe eval) (ok : run q xs = some r) :
    r.Safe eval ∧ q.history.Extends r.history ∧
      r.history.sent.length = q.history.sent.length + sends xs := by
  induction xs generalizing q with
  | nil =>
    cases Option.some.inj ok
    exact ⟨safe,History.refl _,rfl⟩
  | cons e es ih =>
    change (q.advance e).bind (fun z => Program.run z es) = some r at ok
    obtain ⟨z,step,rest⟩ := Option.bind_eq_some_iff.mp ok
    obtain ⟨valid,a,len⟩ := advance_safe safe step
    obtain ⟨valid,b,len'⟩ := ih valid rest
    refine ⟨valid,a.trans b,?_⟩
    rw [len',len]
    cases e <;> simp [sends] <;> omega

theorem resume (q : State Op V) (xs ys : List (Event V)) :
    run q (xs ++ ys) = (run q xs).bind (fun s => run s ys) :=
  List.foldlM_append

theorem causal_prefix {l : State Op V} {past left right : List (Event V)}
    (safe : q.Safe eval)
    (a : run q (past ++ left) = some l) (b : run q (past ++ right) = some r) :
    ∃ mid, run q past = some mid ∧
      mid.history.Extends l.history ∧ mid.history.Extends r.history := by
  rw [resume] at a b
  obtain ⟨mid,h,ha⟩ := Option.bind_eq_some_iff.mp a
  rw [h] at b
  have good := (safe.run h).1
  exact ⟨mid,h,(good.run ha).2.1,(good.run b).2.1⟩

theorem before [BooleanValue V] {p : Program Op n} {x : Fin n → Initial × V}
    {mid last : State Op V} {past rest : List (Event V)}
    (earlier : run (start eval p x) past = some mid)
    (full : run (start eval p x) (past ++ rest) = some last) :
    last.history.sent.take (sends past) = mid.history.sent := by
  have length := ((start_safe p x).run earlier).2.2
  rw [(initial eval p x).2.1,History.sent,List.length_nil,Nat.zero_add] at length
  rw [resume,earlier] at full
  obtain ⟨tail,eq⟩ := (((start_safe p x).run earlier).1.run full).2.1.messages
  rw [← length,← eq,List.take_left]

theorem execute_path [BooleanValue V] {requireHalt : Bool} (p : Program Op n) (x : Fin n → Initial × V)
    (es : List (Event V)) {h : Snapshot Op V} (ok : executeEvents eval requireHalt p x es = some h) :
    ∃ q, run (start eval p x) es = some q ∧ q.snapshot = h := by
  obtain ⟨q,ran,done⟩ := Option.bind_eq_some_iff.mp ok
  refine ⟨q,ran,?_⟩
  cases q <;> simp [State.complete,State.finished] at done ⊢ <;> simp_all

def deliveries : List (Event V) → List (Source × V)
  | [] => []
  | .deliver s b :: es => (s,b) :: deliveries es
  | .transmit :: es => deliveries es

/-- Reading a closed input is precisely a complete interactive run with
    the same deliveries and a transmission for each reached output. -/
theorem State.feed_path {x : List V} {h : Snapshot Op V} (ok : q.feed x = some h) :
    ∃ es, deliveries es = x.map (fun b => (.external,b)) ∧
      Program.run q es = some (.done h) := by
  induction q generalizing x with
  | done t =>
    cases x <;> simp [State.feed] at ok
    exact ⟨[],rfl,by rw [ok]; rfl⟩
  | input t s k ih =>
    cases s <;> cases x <;> simp only [State.feed] at ok <;> try contradiction
    rename_i b bs
    obtain ⟨es,same,h'⟩ := ih b ok
    exact ⟨.deliver .external b :: es,by simp [deliveries,same],h'⟩
  | output t k ih =>
    obtain ⟨es,same,h'⟩ := ih () ok
    exact ⟨.transmit :: es,by simp [deliveries,same],h'⟩
  | invalid => cases x <;> contradiction

theorem closed_valid [BooleanValue V] {p : Program Op n} {x : Fin n → V} {xs : List V} {h : Snapshot Op V}
    (ok : closed eval p x xs = some h) : h.2.Valid eval := by
  obtain ⟨_,_,ran⟩ := State.feed_path ok
  exact ((start_safe _ _).run ran).1.valid


theorem Description.valid {p : Description} {x : List Bool} {C : Computation BitOp}
    (ok : p.execute x = some C) : C.Valid BitOp.eval := by
  obtain ⟨h,ran,rfl⟩ := Option.map_eq_some_iff.mp ok
  unfold Description.run at ran
  split at ran
  · contradiction
  exact closed_valid ran

end Verity.Program
