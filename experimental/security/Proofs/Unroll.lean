module

public import security.Proofs.Dataflow
public import verity.circuits.ProgramCode
public import security.Proofs.Program

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false

/- A successful prefix may be waiting for its next input or send.
   A channel mismatch or an unexpected action fails immediately. -/
set_option autoImplicit false
namespace Verity.Program
variable {Op : Nat → Type} {n m : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)

namespace History

/-- Earlier gates, values, choices and sends survive.
    The continuations may execute entirely different code. -/
structure Extends (h : History Op n) (t : History Op m) : Prop where
  size : n ≤ m
  gates : ∀ i, t.gate (i.castLE size) = h.gate i
  values : ∀ i, t.value (i.castLE size) = h.value i
  messages : h.sent <+: t.sent
  choices : h.choices.map Fin.val <+: t.choices.map Fin.val

theorem refl (h : History Op n) : h.Extends h :=
  ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,List.prefix_refl _,List.prefix_refl _⟩

theorem Extends.trans {k} {h : History Op n} {t : History Op m} {z : History Op k}
    (a : h.Extends t) (b : t.Extends z) : h.Extends z :=
  ⟨Nat.le_trans a.size b.size,fun i => (b.gates (i.castLE a.size)).trans (a.gates i),
    fun i => (b.values (i.castLE a.size)).trans (a.values i),a.messages.trans b.messages,a.choices.trans b.choices⟩

private def isOperation : {i : Nat} → Gate Op i → Bool
  | _, .input => false
  | _, .apply .. => true

private theorem computed_eq (h : History Op n) :
    h.circuit.computed = fun i => isOperation (h.gate i) := by
  funext i
  simp only [CircuitDescription.computed,circuit]
  cases h.gate i <;> rfl

theorem count (h : History Op n) :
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
  | test h _ ih | emit h _ ih => simpa only [gate,operations] using ih
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [step]
    simp only [gate,Function.comp_def,snoc_old,
      snoc_last,operations] at *
    simpa [isOperation] using ih

theorem work_eq (h : History Op n) : h.work = h.assigned.work := by
  have eq := congrArg List.length h.sends
  simp only [List.length_map] at eq
  unfold work Computation.work
  rw [← h.count, ← eq]
  rfl

theorem input_extends (h : History Op n) (s : Source) (b : Bool) :
    h.Extends (h.input s b) :=
  ⟨Nat.le_succ _, fun i => snoc_old i,
    fun i => by simp only [value]; erw [snoc_old (motive := fun _ => Bool) i],
    List.prefix_refl _, by simp [choices,Function.comp_def]⟩

theorem apply_extends {a} (h : History Op n) (g : Op a) (w : Fin a → Fin n) (b : Bool) :
    h.Extends (h.apply g w b) :=
  ⟨Nat.le_succ _, fun i => snoc_old i,
    fun i => by simp only [value]; erw [snoc_old (motive := fun _ => Bool) i],
    List.prefix_refl _, by simp [choices,Function.comp_def]⟩

end History

/-- Every possible resumption extends the circuit and adds exactly one
    transmitted bit at an output and none at an input. -/
def State.Safe : State Op → Prop
  | .done h | .invalid h => h.2.Valid eval
  | .input h _ k => h.2.Valid eval ∧ ∀ b,
    h.2.Extends (k b).history ∧ (k b).history.sent = h.2.sent ∧ (k b).Safe
  | .output h k => h.2.Valid eval ∧ h.2.Extends (k ()).history ∧
    (k ()).history.sent.length = h.2.sent.length + 1 ∧ (k ()).Safe

private def Ready (h : Snapshot Op) (q : State Op) :=
  h.2.Extends q.history ∧ q.history.sent = h.2.sent ∧ q.Safe eval

section
variable (R : (Snapshot Op → State Op) → Prop)

/-- A fragment passes wire references to its continuation. -/
def Preserves {α : Type} (p : Build Op α) :=
  ∀ k : α → Snapshot Op → State Op, (∀ a, R (k a)) → R (p k)

private theorem pure_preserves {α : Type} (a : α) : Preserves R (pure a) :=
  fun _ hk => hk a

private theorem bind_preserves {α β : Type} {p : Build Op α} {f : α → Build Op β}
    (hp : Preserves R p) (hf : ∀ a, Preserves R (f a)) : Preserves R (p >>= f) :=
  fun k hk => hp _ fun a => hf a k hk

open Dataflow in
private theorem iterate_preserves {S X Y : Type} {t : Nat}
    (f : Fin t → ((S ⊕ X) → Nat) → Build Op ((S ⊕ Y) → Nat))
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

/-- Prove a property of the executor by checking the ports, primitive
    gates and tests. Wiring and scans preserve it by composition. -/
local instance instLawfulMonadBuild_security : LawfulMonad (Build Op) :=
  LawfulMonad.mk' _ (by intros; rfl) (by intros; rfl) (by intros; rfl)

theorem fold_preserves
    (step : ∀ {a} (op : Node Op a) src, Preserves R (perform eval op src))
    (branch : ∀ {a} ops i (t f : Unit → Build Op (Fin a → Nat)),
      Preserves R (t ()) → Preserves R (f ()) → Preserves R (choose ops i t f))
    {I O : Type} (p : Dataflow (Instruction (Node Op) GatesOnly) I O)
    (x : I → Nat) :
    Preserves R (p.foldActions (perform eval) (fun h => h.elim) choose x) := by
  induction p with
  | ret => rw [Verity.Dataflow.foldActions_ret]; apply pure_preserves
  | letOp instr _ _ ih =>
    cases instr with
    | action op =>
      rw [Dataflow.foldActions_action]
      exact bind_preserves R (step op _) fun _ => ih _
    | compute f => exact f.elim
  | cond _ _ _ _ t f rest =>
    rw [Verity.Dataflow.foldActions_cond]
    exact bind_preserves R (branch _ _ _ _ (t x) (f x)) fun _ => rest _
  | loop _ _ _ body rest =>
    rw [Verity.Dataflow.foldActions_loop]
    exact bind_preserves R (iterate_preserves R _ body _) fun _ => rest _

end

private abbrev Good {α : Type} (p : Build Op α) :=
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

private theorem choose_good {a} (ops : Unit → List (Σ n, Node Op n)) (i : Nat)
    (t f : Unit → Build Op (Fin a → Nat))
    (yes : Good eval (t ())) (no : Good eval (f ())) :
    Good eval (choose ops i t f) := by
  intro k hk h valid
  unfold choose
  split
  · rename_i ok
    let j := (⟨i,ok⟩ : Fin h.1)
    have e : h.2.Extends (h.2.test j) :=
      ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,List.prefix_refl _,
        by simp [History.choices]⟩
    have step : Good eval (if h.2.value j then t () else f ()) := by split <;> assumption
    obtain ⟨ext,same,safe⟩ := step k hk ⟨_,h.2.test j⟩ (h.2.test_valid eval valid j)
    exact ⟨e.trans ext,same,safe⟩
  · exact ⟨h.2.refl,rfl,valid⟩

private theorem initial (p : Program Op n) (x : Fin n → Initial × Bool) :
    Ready eval ⟨_, .start x⟩ (start eval p x) :=
  fold_preserves eval _ (perform_good eval) (choose_good eval) p Fin.val (fun _ => .done)
    (fun _ h v => ⟨h.2.refl,rfl,v⟩) _ (fun _ => trivial)

variable {eval}

theorem start_safe (p : Program Op n) (x : Fin n → Initial × Bool) :
    (start eval p x).Safe eval := (initial eval p x).2.2

theorem State.Safe.valid {q : State Op} (h : q.Safe eval) : q.history.Valid eval := by
  cases q <;> simp only [State.Safe] at h <;> first | exact h | exact h.1

def sends : List Event → Nat
  | [] => 0
  | .deliver .. :: es => sends es
  | .transmit :: es => sends es + 1

variable {q r : State Op}

private theorem advance_safe {e : Event} (safe : q.Safe eval) (ok : q.advance e = some r) :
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

theorem State.Safe.run {xs : List Event} (safe : q.Safe eval) (ok : run q xs = some r) :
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

theorem resume (q : State Op) (xs ys : List Event) :
    run q (xs ++ ys) = (run q xs).bind (fun s => run s ys) :=
  List.foldlM_append

theorem causal_prefix {l : State Op} {past left right : List Event}
    (safe : q.Safe eval)
    (a : run q (past ++ left) = some l) (b : run q (past ++ right) = some r) :
    ∃ mid, run q past = some mid ∧
      mid.history.Extends l.history ∧ mid.history.Extends r.history := by
  rw [resume] at a b
  obtain ⟨mid,h,ha⟩ := Option.bind_eq_some_iff.mp a
  rw [h] at b
  have good := (safe.run h).1
  exact ⟨mid,h,(good.run ha).2.1,(good.run b).2.1⟩

theorem before {p : Program Op n} {x : Fin n → Initial × Bool}
    {mid last : State Op} {past rest : List Event}
    (earlier : run (start eval p x) past = some mid)
    (full : run (start eval p x) (past ++ rest) = some last) :
    last.history.sent.take (sends past) = mid.history.sent := by
  have length := ((start_safe p x).run earlier).2.2
  rw [(initial eval p x).2.1,History.sent,List.length_nil,Nat.zero_add] at length
  rw [resume,earlier] at full
  obtain ⟨tail,eq⟩ := (((start_safe p x).run earlier).1.run full).2.1.messages
  rw [← length,← eq,List.take_left]

theorem execute_path {requireHalt : Bool} (p : Program Op n) (x : Fin n → Initial × Bool)
    (es : List Event) {h : Snapshot Op} (ok : execute eval requireHalt p x es = some h) :
    ∃ q, run (start eval p x) es = some q ∧ q.snapshot = h := by
  obtain ⟨q,ran,done⟩ := Option.bind_eq_some_iff.mp ok
  refine ⟨q,ran,?_⟩
  cases q <;> simp [State.complete,State.finished] at done ⊢ <;> simp_all

def deliveries : List Event → List (Source × Bool)
  | [] => []
  | .deliver s b :: es => (s,b) :: deliveries es
  | .transmit :: es => deliveries es

/-- Reading a closed input is precisely a complete interactive run with
    the same deliveries and a transmission for each reached output. -/
theorem State.feed_path {x : List Bool} {h : Snapshot Op} (ok : q.feed x = some h) :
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

theorem closed_valid {p : Program BitOp 2} {x : List Bool} {h : Snapshot BitOp}
    (ok : closed p x = some h) : h.2.Valid BitOp.eval := by
  obtain ⟨_,_,ran⟩ := State.feed_path ok
  exact ((start_safe _ _).run ran).1.valid


/-- The same execution gives the actual circuit, trace, replies and work. -/
theorem Description.circuit {p : Description}
    {x : List Bool} {h : Snapshot BitOp}
    (ok : p.run x = some h) :
    h.2.trace = List.ofFn (h.2.assigned.trace BitOp.eval) ∧
    h.2.sent = List.ofFn (h.2.assigned.trace BitOp.eval ∘ h.2.circuit.output) ∧
    h.2.work = h.2.assigned.work := by
  unfold Description.run at ok
  split at ok
  · contradiction
  have valid := closed_valid ok
  exact ⟨congrArg List.ofFn (h.2.evaluates _ valid).symm,
    (h.2.execution _ valid).symm, h.2.work_eq⟩

/-- Evaluation never introduces another input, even when a scan reads
    bits between operations or one branch consumes more bits than another. -/
private def Reads (q : Snapshot Op → State Op) :=
  ∀ {n} (h : History Op n) {x u}, (q ⟨_,h⟩).feed x = some u →
    u.2.assigned.inputBits = h.assigned.inputBits ++ x

private theorem assigned_inputs (h : History Op n) :
    h.assigned.inputBits = (List.finRange n).filterMap
      (fun i => if History.isOperation (h.gate i) then none else some (h.value i)) := by
  change (List.finRange n).filterMap (fun i : Fin n =>
    if _ : h.circuit.computed i = false
    then some (h.value i) else none) = _
  apply congrArg (fun f => (List.finRange n).filterMap f)
  funext i
  simp only [History.computed_eq]
  cases History.isOperation (h.gate i) <;> rfl

private theorem reads_step {a} (op : Node Op a) (w : Fin a → Nat) :
    Preserves Reads (perform eval op w) := by
  intro k hk n h x u r
  cases op <;> simp only [perform] at r
  · rename_i source
    cases x <;> cases source <;> simp only [State.feed] at r <;> try contradiction
    rw [hk _ _ r]
    simp [assigned_inputs,List.finRange_succ_last,History.isOperation,History.gate,
        History.value,Function.comp_def] <;> rfl
  · split at r
    · rw [hk _ _ r]
      simp [assigned_inputs,List.finRange_succ_last,History.isOperation,History.gate,
        History.value,Function.comp_def] <;> rfl
    · cases x <;> contradiction
  · split at r
    · rw [State.feed] at r
      rw [hk _ _ r,assigned_inputs,assigned_inputs]; rfl
    · cases x <;> contradiction

private theorem reads_branch {a} (ops : Unit → List (Σ n, Node Op n)) (i : Nat)
    (t f : Unit → Build Op (Fin a → Nat))
    (yes : Preserves Reads (t ())) (no : Preserves Reads (f ())) :
    Preserves Reads (choose ops i t f) := by
  intro k hk n h x u r
  simp only [choose] at r
  split at r
  · split at r
    · rw [yes k hk _ r]; rfl
    · rw [no k hk _ r]; rfl
  · cases x <;> contradiction

theorem Description.inputs {F : Description} {x : Word} {C : Computation BitOp}
    (ran : F.unroll x = some C) : C.inputBits = false :: true :: x := by
  unfold Description.unroll Description.run at ran
  split at ran
  · contradiction
  rename_i p _
  obtain ⟨u,r,rfl⟩ := Option.map_eq_some_iff.mp ran
  have reads := fold_preserves BitOp.eval Reads reads_step
    reads_branch p Fin.val (fun _ => State.done) (by
      intro _ _ _ xs _ done
      cases xs <;> simp [State.feed] at done
      rw [← done,List.append_nil])
    (.start (n := 2) (fun i => (.constant,i == 1))) r
  rw [reads]
  rfl

end Verity.Program
