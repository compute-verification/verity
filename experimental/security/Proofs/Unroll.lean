import security.Proofs.Program

/- A successful prefix may be waiting for its next input or send.
   A channel mismatch or an unexpected action fails immediately. -/
set_option autoImplicit false
namespace Verity.Program
variable {Op : Nat → Type} {n m : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)

namespace History

/-- Earlier gates, their values and the ordered send prefix survive.
    The continuations may execute entirely different code. -/
structure Extends (h : History Op n) (t : History Op m) : Prop where
  size : n ≤ m
  gates : ∀ i, t.gate (i.castLE size) = h.gate i
  values : ∀ i, t.value (i.castLE size) = h.value i
  messages : h.sent <+: t.sent

theorem refl (h : History Op n) : h.Extends h :=
  ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,List.prefix_refl _⟩

theorem Extends.trans {k} {h : History Op n} {t : History Op m} {z : History Op k}
    (a : h.Extends t) (b : t.Extends z) : h.Extends z :=
  ⟨Nat.le_trans a.size b.size,fun i => (b.gates (i.castLE a.size)).trans (a.gates i),
    fun i => (b.values (i.castLE a.size)).trans (a.values i),a.messages.trans b.messages⟩

/-- No executed primitive disappears during unrolling. Branch selection
    and copying are separate from the count of computed gates. -/
def operations : {k : Nat} → History Op k → Nat
  | _, .start _ => 0
  | _, .input h _ _ | _, .emit h _ => h.operations
  | _, .apply h _ _ _ => h.operations + 1

private def isOperation : {i : Nat} → Gate Op i → Bool
  | _, .input => false
  | _, .apply .. => true

theorem count (h : History Op n) :
    ((List.finRange n).filter h.circuit.computed).length = h.operations := by
  have step (k : Nat) (f : Fin (k+1) → Bool) :
      ((List.finRange (k+1)).filter f).length =
      ((List.finRange k).filter (f ∘ Fin.castSucc)).length + if f (Fin.last k) then 1 else 0 := by
    rw [List.finRange_succ_last,List.filter_append,List.length_append,List.filter_map]
    cases e : f (Fin.last k) <;> simp [e]
  have eq : h.circuit.computed = fun i => isOperation (h.gate i) := by
    funext i
    unfold CircuitDescription.computed
    simp only [circuit]
    cases h.gate i <;> rfl
  rw [eq]
  clear eq
  change ((List.finRange n).filter (fun i : Fin n => isOperation (h.gate i))).length = h.operations
  induction h with
  | start => simp [gate,operations,isOperation,List.filter_eq_nil_iff]
  | emit h _ ih => simpa only [gate,operations] using ih
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [step]
    simp only [gate,Function.comp_def,snoc_old,
      snoc_last,operations] at *
    simpa [isOperation] using ih

end History

/-- A suspension is private to P. No other party can read its history. -/
structure State where
  size : Nat
  history : History Op size
  valid : history.Valid eval
  pending : Program Op size

def ready : {k : Nat} → (p : Program Op k) → (h : History Op k) →
    h.Valid eval → State eval
  | _, .compute op args next, h, ok =>
    ready next (h.apply op args (eval op (h.value ∘ args))) (h.calculate eval ok op args)
  | _, .branch i yes no, h, ok =>
    if h.value i then ready yes h ok else ready no h ok
  | _, .halt, h, ok => ⟨_,h,ok,.halt⟩
  | _, .receive s next, h, ok => ⟨_,h,ok,.receive s next⟩
  | _, .send i next, h, ok => ⟨_,h,ok,.send i next⟩

def start (p : Program Op n) (x : Fin n → Initial × Bool) : State eval :=
  ready eval p (.start x) (fun _ => trivial)

variable {eval}

def advance (q : State eval) (e : Event) : Option (State eval) :=
  match q.pending, e with
  | .receive s next, .deliver t b =>
    if s = t then some (ready eval next (q.history.input t b) (q.history.take eval q.valid t b))
    else none
  | .send i next, .transmit => some (ready eval next (q.history.emit i) (by
      intro g
      have v := q.valid g
      simp only [CircuitDescription.correctAt,History.circuit,History.gate,History.value] at v ⊢
      cases e : q.history.gate g <;> rw [e] at v <;> exact v))
  | _, _ => none

def run (q : State eval) (events : List Event) := events.foldlM advance q

def State.finished (q : State eval) :=
  match q.pending with | .halt => true | _ => false

def unroll (q : State eval) := q.history.circuit

theorem execution (q : State eval) :
    List.ofFn ((unroll q).evaluate eval q.history.inputs ∘ (unroll q).output) = q.history.sent :=
  q.history.execution eval q.valid

theorem resume (q : State eval) (xs ys : List Event) :
    run q (xs ++ ys) = (run q xs).bind (fun s => run s ys) :=
  List.foldlM_append

private theorem progress (p : Program Op n) (h : History Op n) (ok : h.Valid eval) :
    h.Extends (ready eval p h ok).history := by
  induction p with
  | halt | receive | send => exact h.refl
  | compute op args next ih =>
    apply History.Extends.trans _ (ih _ (h.calculate eval ok op args))
    exact ⟨Nat.le_succ _,fun i => snoc_old i,
      fun i => by simp only [History.value]; erw [snoc_old (motive := fun _ => Bool) i],List.prefix_refl _⟩
  | branch i _ _ a b =>
    rw [ready]
    by_cases e : h.value i = true
    · rw [ite_eq_left e]; exact a h ok
    · rw [ite_eq_right e]; exact b h ok

private theorem persists {q r : State eval} {e : Event} (ok : advance q e = some r) :
    q.history.Extends r.history := by
  unfold advance at ok
  split at ok
  · split at ok
    · cases Option.some.inj ok
      apply History.Extends.trans _ (progress ..)
      exact ⟨Nat.le_succ _,fun i => snoc_old i,
        fun i => by simp only [History.value]; erw [snoc_old (motive := fun _ => Bool) i],List.prefix_refl _⟩
    · contradiction
  · cases Option.some.inj ok
    apply History.Extends.trans _ (progress ..)
    exact ⟨Nat.le_refl _,fun _ => rfl,fun _ => rfl,⟨_,rfl⟩⟩
  · contradiction

theorem preserves {q r : State eval} {xs : List Event} (ok : run q xs = some r) :
    q.history.Extends r.history := by
  induction xs generalizing q with
  | nil => cases Option.some.inj ok; exact History.refl _
  | cons e xs ih =>
    change (advance q e).bind (fun s => run s xs) = some r at ok
    cases a : advance q e with
    | none => rw [a] at ok; contradiction
    | some next =>
      rw [a] at ok
      exact (persists a).trans (ih (q := next) ok)

/-- A single intermediate state works for any two successful
    continuations. Inputs are delivered at their explicit event. -/
theorem causal_prefix {q l r : State eval} {past left right : List Event}
    (a : run q (past ++ left) = some l) (b : run q (past ++ right) = some r) :
    ∃ mid, run q past = some mid ∧
      mid.history.Extends l.history ∧ mid.history.Extends r.history := by
  rw [resume] at a b
  cases eq : run q past with
  | none => rw [eq] at a; contradiction
  | some mid =>
    rw [eq] at a b
    exact ⟨mid,rfl,preserves (q := mid) (xs := left) a,preserves (q := mid) (xs := right) b⟩

private theorem quiet (p : Program Op n) (h : History Op n) (ok : h.Valid eval) :
    (ready eval p h ok).history.sent = h.sent := by
  induction p with
  | halt | receive | send => rfl
  | compute op args next ih => exact ih _ (h.calculate eval ok op args)
  | branch i _ _ a b =>
    rw [ready]
    by_cases e : h.value i = true
    · rw [ite_eq_left e]; exact a h ok
    · rw [ite_eq_right e]; exact b h ok

def sends : List Event → Nat
  | [] => 0
  | .deliver .. :: es => sends es
  | .transmit :: es => sends es + 1

private theorem sent_length {q r : State eval} {xs : List Event} (ok : run q xs = some r) :
    r.history.sent.length = q.history.sent.length + sends xs := by
  induction xs generalizing q with
  | nil => cases Option.some.inj ok; rfl
  | cons e xs ih =>
    change (advance q e).bind (fun s => run s xs) = some r at ok
    cases a : advance q e with
    | none => rw [a] at ok; contradiction
    | some next =>
      rw [a] at ok
      rw [ih (q := next) ok]
      unfold advance at a
      split at a
      · split at a
        · cases Option.some.inj a
          rw [quiet,History.sent,sends]
        · contradiction
      · cases Option.some.inj a
        erw [quiet (eval := eval),History.sent,List.length_append,show sends (.transmit :: xs) = sends xs + 1 from rfl]
        simp only [List.length_singleton]
        omega
      · contradiction

/-- The first k transmissions are fixed at the cut, even if the
    continuation changes the length or wiring of the final circuit. -/
theorem before {p : Program Op n} {x : Fin n → Initial × Bool}
    {mid last : State eval} {past rest : List Event}
    (earlier : run (start eval p x) past = some mid)
    (full : run (start eval p x) (past ++ rest) = some last) :
    last.history.sent.take (sends past) = mid.history.sent := by
  have length := sent_length earlier
  erw [start,quiet (eval := eval),History.sent,List.length_nil,Nat.zero_add] at length
  rw [resume,earlier] at full
  obtain ⟨tail,eq⟩ := (preserves (q := mid) (xs := rest) full).messages
  rw [← length,← eq,List.take_left]

end Verity.Program

namespace Verity.Program
variable {Op : Nat → Type} {n : Nat} (eval : ∀ {k}, Op k → Bits k → Bool)

private def complete (requireHalt : Bool) (q : State eval) : Option (Σ j, History Op j) :=
  if q.finished || !requireHalt then some ⟨_, q.history⟩ else none

private theorem execute_ready (requireHalt : Bool) (p : Program Op n) (h : History Op n)
    (ok : h.Valid eval) (es : List Event) :
    execute eval requireHalt p h es = (run (ready eval p h ok) es).bind (complete eval requireHalt) := by
  induction p generalizing es with
  | compute op args next ih =>
    rw [execute, ready]
    exact ih _ _ _
  | branch i yes no a b =>
    rw [execute, ready]
    by_cases e : h.value i = true
    · rw [ite_eq_left e,ite_eq_left e]; exact a _ _ _
    · rw [ite_eq_right e,ite_eq_right e]; exact b _ _ _
  | halt =>
    cases es with
    | nil => cases requireHalt <;> rfl
    | cons e es => cases e <;> rfl
  | receive s next ih =>
    cases es with
    | nil => cases requireHalt <;> rfl
    | cons e es =>
      cases e with
      | transmit => rfl
      | deliver t b =>
        rw [execute]
        change _ = ((if s = t then some (ready eval next (h.input t b) (h.take eval ok t b)) else none).bind
          (fun q => run q es)).bind (complete eval requireHalt)
        split
        · exact ih _ _ _
        · rfl
  | send i next ih =>
    cases es with
    | nil => cases requireHalt <;> rfl
    | cons e es =>
      cases e with
      | deliver => rfl
      | transmit =>
        rw [execute]
        apply ih

theorem execute_path {requireHalt : Bool} (p : Program Op n) (x : Fin n → Initial × Bool) (es : List Event)
    {h : Σ k, History Op k} (ok : execute eval requireHalt p (.start x) es = some h) :
    ∃ q : State eval, run (start eval p x) es = some q ∧ (⟨_,q.history⟩ : Σ k, History Op k) = h := by
  rw [execute_ready eval requireHalt p (.start x) (fun _ => trivial)] at ok
  obtain ⟨q,ran,finished⟩ := Option.bind_eq_some_iff.mp ok
  exact ⟨q,ran,by unfold complete at finished; split at finished <;> simp_all⟩

end Verity.Program
