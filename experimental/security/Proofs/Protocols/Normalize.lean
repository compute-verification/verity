module

public import verity.protocols.proof.Recursion
public import security.Proofs.Period
public import security.Proofs.Finite
public import verity.protocols.proof.Normalize
public import security.Proofs.Protocols.Composition

/-! Replay follows only the selected arms. The input records who sent
    each message. Prover replies are arbitrary, including during replay. -/

@[expose] public section
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
set_option autoImplicit false
namespace Rounds.Protocol

theorem unpad_pad (n : Nat) (m : Message) : unpad (pad n m) = some m := by
  unfold pad
  generalize n - m.length = k
  induction k with
  | zero => rfl
  | succ k ih => simpa [List.replicate_succ,unpad] using ih

theorem pad_fits (n : Nat) (m : Message) :
    (pad n m).length = n + 1 ↔ m.length ≤ n := by
  simp [pad]
  omega

end Rounds.Protocol

namespace Rounds.Normalize
open Verity Normalized
instance instLawfulMonadBuild_security {I : Inputs} {p v : Party} : LawfulMonad (Build I p v) :=
  LawfulMonad.mk' _ (by intros; rfl) (by intros; rfl) (by intros; rfl)
variable {I : Inputs} {p v : Party} {n k : Nat} {X Y S α β γ δ : Type}

noncomputable section
open Classical
private abbrev Read (I : Inputs) (v : Party) := StateT (Transcript I v) Option

private def read (tag : Option (I v Message × Nat)) (width : Nat) : Read I v Message := fun ts => do
  let (sender,msg) :: rest := ts | none
  guard (sender = tag ∧ msg.length = width)
  return (msg,rest)

private def replayOp (op : Protocol.Op I (.publicCoin p v) n) (args : Fin n → Message) : Read I v Message :=
  match op with
  | .compute f => pure (f args)
  | .reply w .. => read none w
  | .challenge slot => read (some slot) slot.2

private def select (b : Message) (t e : Unit → Read I v α) : Read I v α :=
  match b with
  | [true] => t ()
  | [false] => e ()
  | _ => fun _ => none

/-- Interpret a source graph directly against an inner transcript, given
    the verifier semantics of one operation. -/
def replayWith.{u} {Op : Nat → Type u}
    (step : ∀ {m}, Op m → (Fin m → Message) → StateT (Transcript I v) Option Message)
    (g : Dataflow (Instruction Op WireFn) X Y) (args : X → Message) :
    StateT (Transcript I v) Option (Y → Message) :=
  g.foldActions step (fun f xs => pure (f xs)) (fun _ => select) args

/-- Source semantics for a complete transcript. Every active reply and
    challenge consumes the next message, with the right sender and width. -/
def replay (g : Protocol I X Y (.publicCoin p v)) (args : X → Message) : StateT (Transcript I v) Option (Y → Message) :=
  g.foldActions replayOp (fun f args => pure (f args)) (fun _ => select) args

/-- One proof per operation suffices. The conclusion includes acceptance,
    useful outputs and the unconsumed suffix for all branches and loops. -/
theorem replay_expand.{u} {Op : Nat → Type u}
    (rule : ∀ {m}, Op m → Protocol I (Fin m) Unit (.publicCoin p v))
    (step : ∀ {m}, Op m → (Fin m → Message) → StateT (Transcript I v) Option Message)
    (implements : ∀ {m} (op : Op m) args, replay (rule op) args =
      (do let value ← step op args; pure fun _ => value))
    (g : Dataflow (Instruction Op WireFn) X Y) (args : X → Message) :
    replay (g.expand (Dataflow.implement rule)) args = replayWith step g args := by
  unfold replay replayWith Dataflow.foldActions
  refine Dataflow.foldM_expand _ _ _ (Dataflow.dispatch step (fun f xs => pure (f xs))) ?_ g args
  intro X Y op a
  cases op with
  | compute f => simp only [Dataflow.implement, Dataflow.foldM_atom, Dataflow.dispatch]
  | action op =>
    simp only [Dataflow.implement, Dataflow.dispatch, bind_assoc, pure_bind, Thunk.pure, Thunk.get]
    exact implements op a

/-- Read only the two expected tags and widths. Check the response
    against the issued challenge before releasing the useful output. -/
def challengedStep (challenge : I v Message × Nat) (width : Nat)
    (f : Message → (Fin n → Message) → Message × Message) (args : Fin n → Message) :
    StateT (Transcript I v) Option Message := do
  let c ← read (some challenge) challenge.2
  let response ← read none width
  let result := f c args
  if result.2 == response then pure result.1 else fun _ => none

theorem replay_challenged_eq (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message)
    (args : Fin n → Message) :
    replay (Protocol.challenged challenge send width f) args =
      (do let value ← challengedStep challenge width f args; pure fun _ => value) := by
  simp only [replay,Protocol.challenged,Verity.Dataflow.foldActions_action,Verity.Dataflow.foldActions_compute,Verity.Dataflow.foldActions_cond,Verity.Dataflow.foldActions_ret,replayOp,pure_bind,
    challengedStep,bind_assoc]
  congr 1
  funext c
  congr 1
  funext m
  split
  · rename_i ok
    change ((f c args).2 == m) = true at ok
    rw [ite_eq_left ok]
    rfl
  · rename_i bad
    change ¬ ((f c args).2 == m) = true at bad
    rw [ite_eq_right bad]
    rfl

/-- The comparison is enforced on arbitrary prover messages. A successful
    replay consumes one issued challenge and the corresponding response,
    then returns the useful result. The tail is untouched. -/
theorem replay_challenged (challenge : I v Message × Nat) (send : I p Unit)
    (width : Nat) (f : Message → (Fin n → Message) → Message × Message)
    (args : Fin n → Message) (c m : Message) (tail : Transcript I v) :
    (replay (Protocol.challenged challenge send width f) args).run
      ((some challenge,c) :: (none,m) :: tail) =
      if c.length = challenge.2 ∧ m.length = width ∧ m = (f c args).2 then
        some ((fun _ => (f c args).1),tail) else none := by
  have take (tag : Option (I v Message × Nat)) (w : Nat) (r : Message) (ts : Transcript I v) :
      (read tag w).run ((tag,r) :: ts) = if r.length = w then some (r,ts) else none := by
    by_cases h : r.length = w <;> simp [read,guard,StateT.run,h] <;> rfl
  rw [replay_challenged_eq]
  simp only [challengedStep,StateT.run_bind]
  by_cases hc : c.length = challenge.2 <;> by_cases hm : m.length = width <;>
    simp [take,hc,hm]
  split <;> rename_i eq
  · rw [ite_eq_left eq.symm]; rfl
  · rw [ite_eq_right (Ne.symm eq)]; rfl

variable (xs : List Message) (start : Nat)

-- Stable at k means that truncating the transcript anywhere after its
-- first k messages cannot change the value.
private def Stable (k : Nat) (f : List Message → α) : Prop :=
  ∀ i, k ≤ i → f (xs.take i) = f xs

private def atInput (args : X → Wire) (ys : List Message) := fun i => args i ys

private def canonicalSlots (l : Layout I p v) : Prop :=
  ((l.slots.reverse.zipIdx start).all fun (s,i) =>
    xs[i]?.any (s.canonical (xs.take i))) = true

-- Each fragment produces wires fixed by the end of that fragment.
-- The validity bit belongs to this fragment alone. A malformed
-- active selector causes replay to fail even with canonical messages.
-- Otherwise the fragment consumes exactly the projected messages it adds.
-- Inactive fragments add nothing, even when they contain challenges.
private def Related (k : Nat) (value : α → List Message → β)
    (f : Build I p v α) (r : Read I v β) : Prop :=
  ∀ active l, l.next = start + l.slots.length → k ≤ l.next → Stable xs l.next active →
    let (out,w) := f active l
    l.next ≤ w.next ∧ w.next = start + w.slots.length ∧ Stable xs w.next (value out) ∧
      (canonicalSlots xs start w → canonicalSlots xs start l ∧
        ∃ ys, ∃ valid : Bool, w.valid xs = (l.valid xs && valid) ∧
          project start w.slots.reverse xs = project start l.slots.reverse xs ++ ys ∧
          if active xs then ∀ tail, r.run (ys ++ tail) = if valid then some (value out xs,tail) else none
          else ys = [] ∧ valid = true)

variable {xs : List Message} {start : Nat}

private theorem Stable.mono {f : List Message → α} (h : Stable xs k f) (le : k ≤ n) :
    Stable xs n f := fun i hi => h i (Nat.le_trans le hi)

private theorem unit {value : α → List Message → β} {x : α} {y : β}
    (fixed : Stable xs k (value x)) (eq : value x xs = y) :
    Related (I := I) (p := p) (v := v) xs start k value (pure x) (pure y) := by
  subst y
  intro active l size le _
  refine ⟨(Nat.le_refl _),size,fixed.mono le,fun ok => ⟨ok,[],true,by simp,by simp,?_⟩⟩
  split <;> first | exact fun _ => rfl | exact ⟨rfl,rfl⟩

private theorem bind {value : α → List Message → β} {result : γ → List Message → δ}
    {f : Build I p v α} {g : α → Build I p v γ} {r : Read I v β} {s : β → Read I v δ}
    (a : Related xs start k value f r)
    (b : ∀ x j, k ≤ j → Stable xs j (value x) → Related xs start j result (g x) (s (value x xs))) :
    Related xs start k result (f >>= g) (r >>= s) := by
  intro active l size le fixed
  obtain ⟨inc,mid,known,first⟩ := a active l size le fixed
  obtain ⟨more,last,done,second⟩ := b _ _ (Nat.le_trans le inc) known active _ mid (Nat.le_refl _) (fixed.mono inc)
  refine ⟨Nat.le_trans inc more,last,done,fun ok => ?_⟩
  obtain ⟨valid,zs,vz,eqZ,subZ,runZ⟩ := second ok
  obtain ⟨init,ys,vy,eqY,subY,runY⟩ := first valid
  refine ⟨init,ys ++ zs,vy && vz,?_,?_,?_⟩
  · rw [eqZ,eqY,Bool.and_assoc]
  · rw [subZ,subY,List.append_assoc]
  · split <;> rename_i on
    · rw [ite_eq_left on] at runY runZ
      intro tail
      rw [List.append_assoc,StateT.run_bind,runY]
      cases vy
      · rfl
      · exact runZ tail
    · rw [ite_eq_right on] at runY runZ
      simp [runY,runZ]

private theorem emit (xs : List Message) (start k : Nat) (slot : (List Message → Bool) → Slot I p v)
    (tag : Option (I v Message × Nat)) (width : Nat)
    (sender : ∀ a, (slot a).challenge? = tag) (enabled : ∀ a, (slot a).active = a)
    (sized : ∀ a ys msg, (slot a).canonical ys msg = true → msg.length = width) :
    Related xs start k id (fun active l =>
      ((fun ms : List Message => ms[l.next]?.getD []),
       {l with slots := slot active :: l.slots,next := l.next+1})) (read tag width) := by
  intro active l size _ fixed
  refine ⟨Nat.le_succ _,by simp [size,Nat.add_assoc],?_,fun ok => ?_⟩
  · intro i hi
    simp [show l.next < i from hi]
  simp only [canonicalSlots,List.reverse_cons,List.zipIdx_append,List.length_reverse,List.zipIdx_singleton,
    List.all_append,Bool.and_eq_true,List.all_cons,List.all_nil,and_true,← size] at ok
  obtain ⟨prior,h⟩ := ok
  obtain ⟨msg,seen,legal⟩ := (Option.any_eq_true ..).mp h
  refine ⟨prior,?_⟩
  by_cases on : active xs = true
  · refine ⟨[(tag,msg)],true,by simp,?_,?_⟩
    · simp [project,List.zipIdx_append,← size,seen,sender,enabled,fixed l.next (Nat.le_refl _),on]
    · rw [ite_eq_left on]
      intro tail
      simp [read,StateT.run,seen,sized _ _ _ legal,guard]
  · refine ⟨[],true,by simp,?_,by simp [on]⟩
    simp [project,List.zipIdx_append,← size,enabled,fixed l.next (Nat.le_refl _),on]

-- Truncate once at the position where a local binding becomes available.
-- Stable inputs give the same value as replay on the complete transcript.
private theorem binding (args : X → Wire) (fixed : Stable xs n (atInput args))
    (value : α → List Message → β) (make : Nat → α) (eval : (X → Message) → β)
    (eq : ∀ limit ys, value (make limit) ys = eval (atInput args (ys.take limit))) :
    Related (I := I) (p := p) (v := v) xs start n value
      (fun _ l => (make l.next,l)) (pure (eval (atInput args xs))) := by
  intro active l size le on
  have known : Stable xs l.next (value (make l.next)) := by
    intro i hi
    simp only [eq,List.take_take,Nat.min_eq_left hi]
  have same := (eq l.next xs).trans (congrArg eval (fixed l.next le))
  exact unit (value := value) (x := make l.next) known same active l size (Nat.le_refl _) on

private theorem move
    (op : Protocol.Op I (.publicCoin p v) k) (args : Fin k → Wire)
    (fixed : Stable xs n (atInput args)) :
    Related xs start n id (perform none op args)
      (replayOp op fun i => args i xs) := by
  cases op with
  | compute f =>
    exact binding args fixed id (fun k ys => f (atInput args (ys.take k))) f (fun _ _ => rfl)
  | reply w req f =>
    apply emit xs start n (fun active => .reply w req active (fun x ys => f x fun i => args i ys))
      none w (fun _ => rfl) (fun _ => rfl)
    simp [Slot.canonical]
    exact fun _ _ _ h _ => h
  | challenge slot =>
    apply emit xs start n (.challenge slot) (some slot) slot.2 (fun _ => rfl) (fun _ => rfl)
    simp [Slot.canonical]

private theorem choice {t e : Unit → Build I p v (Fin k → Wire)}
    {r s : Unit → Read I v (Fin k → Message)} (b : Wire) (known : Stable xs n b)
    (yes : Related xs start n atInput (t ()) (r ()))
    (no : Related xs start n atInput (e ()) (s ())) :
    Related xs start n atInput (choose b t e) (select (b xs) r s) := by
  intro active l size le fixed
  let a := {l with valid := fun w => l.valid w && (!active w || (b w).length == 1)}
  let arm := fun bit w => active w && b w == [bit]
  have ready (bit : Bool) : Stable xs l.next (arm bit) := by
    intro i hi
    simp only [arm,fixed i hi,known i (Nat.le_trans le hi)]
  obtain ⟨inc,mid,y,first⟩ := yes (arm true) a size le (ready true)
  obtain ⟨more,last,z,second⟩ := no (arm false) _ mid (Nat.le_trans le inc) ((ready false).mono inc)
  refine ⟨Nat.le_trans inc more,last,?_,fun ok => ?_⟩
  · intro i hi
    funext j
    have left := congrFun (y i (Nat.le_trans more hi)) j
    have right := congrFun (z i hi) j
    have eq := known i (Nat.le_trans le (Nat.le_trans inc (Nat.le_trans more hi)))
    unfold atInput at left right ⊢
    simp only [eq]
    split <;> assumption
  obtain ⟨valid,zs,vz,eqZ,subZ,runZ⟩ := second ok
  obtain ⟨init,ys,vy,eqY,subY,runY⟩ := first valid
  let okBit := !active xs || (b xs).length == 1
  refine ⟨init,ys ++ zs,okBit && (vy && vz),?_,?_,?_⟩
  · rw [eqZ,eqY]
    change (((l.valid xs && okBit) && vy) && vz) = _
    simp only [Bool.and_assoc]
  · rw [subZ,subY,List.append_assoc]
  by_cases on : active xs = true
  · rw [ite_eq_left on]
    intro tail
    by_cases len : (b xs).length = 1
    · obtain ⟨c,h⟩ := List.length_eq_one_iff.mp len
      cases c with
      | false =>
        simp [arm,on,h] at runY runZ
        unfold atInput at runZ ⊢
        simpa [choose,select,h,arm,a,okBit,on,runY] using runZ tail
      | true =>
        simp [arm,on,h] at runY runZ
        unfold atInput at runY ⊢
        simpa [choose,select,h,arm,a,okBit,on,runZ] using runY tail
    · have invalid : okBit = false := by simp [okBit,on,len]
      rw [invalid]
      unfold select
      split <;> first | rfl | rename_i h; simp [h] at len
  · simp [arm,on] at runY runZ
    simp [okBit,on,runY,runZ]

private theorem sum (a : X → Wire) (b : Y → Wire) :
    atInput (Sum.elim a b) xs = Sum.elim (atInput a xs) (atInput b xs) := by
  funext i
  cases i <;> rfl

private theorem Stable.sum {a : X → Wire} {b : Y → Wire}
    (left : Stable xs k (atInput a)) (right : Stable xs k (atInput b)) :
    Stable xs k (atInput (Sum.elim a b)) := by
  intro i h
  rw [Normalize.sum,Normalize.sum,left i h,right i h]

open Dataflow in
private theorem iterations {f : Fin n → (S ⊕ X → Wire) → Build I p v (S ⊕ Y → Wire)}
    {r : Fin n → (S ⊕ X → Message) → Read I v (S ⊕ Y → Message)}
    (h : ∀ i x k, Stable xs k (atInput x) →
      Related xs start k atInput (f i x) (r i (atInput x xs)))
    (x : Batch S n X → Wire) (fixed : Stable xs k (atInput x)) :
    Related xs start k atInput (iterateM f x) (iterateM r (atInput x xs)) := by
  induction n generalizing k with
  | zero =>
    rw [iterateM,iterateM]
    apply unit
    · intro i hi
      funext j
      cases j with
      | inl s => exact congrFun (fixed i hi) (.inl s)
      | inr z => exact Fin.elim0 z.1
    · funext i
      cases i with
      | inl => rfl
      | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    rw [iterateM,iterateM]
    have first := h 0 (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a))) k (by
      intro i hi
      funext j
      cases j with
      | inl s => exact congrFun (fixed i hi) (.inl s)
      | inr a => exact congrFun (fixed i hi) (.inr (0,a)))
    rw [sum] at first
    refine bind first fun a j le known => ?_
    have tail := ih (f := fun i => f i.succ) (r := fun i => r i.succ)
      (fun i => h i.succ) (Sum.elim (fun s => a (.inl s)) fun (i,u) => x (.inr (i.succ,u)))
      (k := j) (by
        intro i hi
        funext y
        cases y with
        | inl s => exact congrFun (known i hi) (.inl s)
        | inr z => exact congrFun (fixed i (Nat.le_trans le hi)) (.inr (z.1.succ,z.2)))
    rw [sum] at tail
    refine bind tail fun b m later last => ?_
    apply unit
    · intro i hi
      funext y
      cases y with
      | inl s => exact congrFun (last i hi) (.inl s)
      | inr z =>
        obtain ⟨l,z⟩ := z
        cases l using Fin.cases with
        | zero => exact congrFun (known i (Nat.le_trans later hi)) (.inr z)
        | succ l => exact congrFun (last i hi) (.inr (l,z))
    · funext i
      cases i with
      | inl => rfl
      | inr z => obtain ⟨i,y⟩ := z; cases i using Fin.cases <;> rfl

private theorem source (xs : List Message) (start : Nat)
    (g : Protocol I X Y (.publicCoin p v)) (x : X → Wire) (k : Nat) (fixed : Stable xs k (atInput x)) :
    Related xs start k atInput
      (g.foldActions (m := Build I p v) (perform none) (compute none) (fun _ => choose) x)
      (replay g (atInput x xs)) := by
  induction g generalizing k with
  | ret refs =>
    exact unit (fun i hi => funext fun j => congrFun (fixed i hi) (refs j)) rfl
  | @letOp _ K _ _ instr args rest ih =>
    cases instr with
    | action op =>
      simp only [replay,Verity.Dataflow.foldActions_action] at ih ⊢
      have before : Stable xs k (atInput (x ∘ args)) :=
        fun i hi => funext fun j => congrFun (fixed i hi) (args j)
      refine bind (move op (x ∘ args) before) fun a j le known => ?_
      have next := ih (Sum.elim x fun _ => a) j
        ((fixed.mono le).sum (fun i hi => funext fun _ => known i hi))
      rw [sum] at next
      exact next
    | compute f =>
      simp only [replay,Verity.Dataflow.foldActions_compute] at ih ⊢
      have before : Stable xs k (atInput (x ∘ args)) :=
        fun i hi => funext fun j => congrFun (fixed i hi) (args j)
      let value := fun (w : Thunk (K → Wire)) ys => Thunk.pure (atInput w.get ys)
      refine bind (binding (x ∘ args) before value (fun j => share j none f (x ∘ args))
        f (fun _ _ => rfl)) fun a j le known => ?_
      have right : Stable xs j (atInput a.get) := fun i hi => congrArg Thunk.get (known i hi)
      have next := ih (Sum.elim x a.get) j ((fixed.mono le).sum right)
      rw [sum] at next
      exact next
  | cond b t e rest ht he ih =>
    simp only [replay,Verity.Dataflow.foldActions_cond] at ht he ih ⊢
    refine bind (choice (x b) (fun i hi => congrFun (fixed i hi) b)
      (ht x k fixed) (he x k fixed)) fun a j le known => ?_
    simpa only [sum] using ih (Sum.elim x a) j ((fixed.mono le).sum known)
  | loop body args rest it ih =>
    simp only [replay,Verity.Dataflow.foldActions_loop] at it ih ⊢
    have before : Stable xs k (atInput (x ∘ args)) :=
      fun i hi => funext fun j => congrFun (fixed i hi) (args j)
    refine bind (iterations it (x ∘ args) before) fun a j le known => ?_
    simpa only [sum] using ih (Sum.elim x a) j ((fixed.mono le).sum known)

/-- For a complete canonical transcript, the padded decision and
    source replay agree in both directions. Even a malformed active
    selector is rejected by both. The first n messages are public inputs. -/
theorem replay_iff (g : Protocol I (Fin n) Unit (.publicCoin p v)) (xs : List Message)
    (canonical : (Normalize.schedule g).canonical xs = true) :
    (Normalize.schedule g).decide xs = true ↔
    (replay g (fun i => xs[i.val]?.getD [])).run ((Normalize.schedule g).project xs) =
      some ((fun _ => [true]),[]) := by
  let input := fun (i : Fin n) (ms : List Message) => ms[i.val]?.getD []
  have fixed : Stable xs n (atInput input) := by
    intro i hi
    funext j
    simp [atInput,input,Nat.lt_of_lt_of_le j.isLt hi]
  obtain ⟨_,_,_,h⟩ := source xs n g input n fixed (fun _ => true) {next := n}
    rfl (Nat.le_refl _) (fun _ _ => rfl)
  obtain ⟨_,ys,valid,eqV,sub,ok⟩ := h (Bool.and_eq_true_iff.mp canonical).2
  change (Normalize.schedule g).project xs = ys at sub
  simp only [ite_true] at ok
  have eq := ok []
  rw [List.append_nil] at eq
  let build := g.foldActions (m := Build I p v) (perform none) (compute none) (fun _ => choose) input (fun _ => true) {next := n}
  unfold Normalize.schedule
  simp only [perform_eq,compute_eq]
  change (((Normalize.schedule g).canonical xs && (build.2.valid xs && (build.1 () xs == [true]))) = true ↔
    (replay g (atInput input xs)).run ((Normalize.schedule g).project xs) = _)
  rw [canonical,Bool.true_and,sub,eq]
  change build.2.valid xs = valid at eqV
  rw [eqV]
  cases valid <;> simp [build,atInput,funext_iff]
  exact ⟨fun h _ => h, fun h => h ()⟩

theorem erase (g : Protocol I (Fin n) Unit (.publicCoin p v)) (xs : List Message)
    (canonical : (Normalize.schedule g).canonical xs = true)
    (accepted : (Normalize.schedule g).decide xs = true) :
    (replay g (fun i => xs[i.val]?.getD [])).run ((Normalize.schedule g).project xs) =
      some ((fun _ => [true]),[]) :=
  (replay_iff g xs canonical).mp accepted

open Verity.Properties

/-- Recover the statement and the selected transcript from the arguments
    the verifier actually read, including in an interleaved child run. -/
def projected (a : Normalized I p v 1) (log : Log) : Option (Message × Transcript I v) := do
  let some (.turn _ q (some (d :: xs)) _) := log.getLast? | none
  guard (q = v ∧ a.canonical (d :: xs) = true)
  return (d,a.project (d :: xs))

/-- The last action of a normalized graph consumes the original inputs
    followed by the scheduled messages. Missing inputs suppress the verdict. -/
theorem finalCheck {a : Normalized I p v n} {proof : Protocol I (Fin n) Unit} {answers : Execution.Answers I}
    {log : Log} {x : Fin n → Option Message} {out : Unit → Option Message}
    (prepared : a.graph = proof) (diff : v ≠ answers.prover)
    (played : Execution.Played answers proof x log out) :
    ∃ (i : Nat) (values : Fin a.slots.length → Option Message),
      let args := (List.ofFn x ++ List.ofFn values).mapM id
      log.getLast? = some (.turn i v args (out ())) ∧
      out () = args.map fun xs => [a.decide xs] := by
  subst proof
  unfold Normalized.graph at played
  obtain ⟨pre,last,vals,rfl,_,join⟩ := played.comp_withInput
  obtain ⟨i,_,rfl,done⟩ := Execution.Played.step.mp join
  obtain ⟨result,rfl⟩ := Execution.Played.ret.mp done
  have args : List.ofFn (Sum.elim x vals ∘
      (Fin.addCases Sum.inl Sum.inr : Fin (n+a.slots.length) → _)) =
      List.ofFn x ++ List.ofFn vals := by
    rw [List.ofFn_add]
    simp
    apply congrArg List.ofFn
    funext j
    change Sum.elim x vals (Fin.addCases (motive := fun _ => Fin n ⊕ Fin a.slots.length)
      Sum.inl Sum.inr (Fin.castAdd a.slots.length j)) = x j
    rw [Fin.addCases_left]; rfl
  refine ⟨i,vals,?_⟩
  rw [← result]
  simp only [List.getLast?_concat,Function.comp_apply,Sum.elim_inr,args]
  refine ⟨rfl,?_⟩
  cases (List.ofFn x ++ List.ofFn vals).mapM id with
  | none => rfl
  | some xs =>
    simp only [Execution.answer,Protocol.Op.test,Protocol.Op.party_atParty,Option.bind_eq_bind,Option.bind_some,
      beq_eq_false_iff_ne.mpr diff]
    rfl

/-- On an actual run, a positive graph verdict is equivalent to a complete,
    canonical transcript whose active projection the source argument accepts. -/
theorem graph_iff (g : Protocol I (Fin n) Unit (.publicCoin p v))
    {answers : Execution.Answers I} {log : Log}
    {x : Fin n → Option Message} {out : Unit → Option Message}
    (diff : v ≠ answers.prover)
    (played : Execution.Played answers (normalize g) x log out) :
    out () = some [true] ↔
      ∃ i xs, log.getLast? = some (.turn i v (some xs) (out ())) ∧
        (Normalize.schedule g).canonical xs = true ∧
        (replay g (fun j => xs[j.val]?.getD [])).run ((Normalize.schedule g).project xs) =
          some ((fun _ => [true]),[]) := by
  obtain ⟨i,vs,last,eq⟩ := finalCheck (a := Normalize.schedule g) rfl diff played
  constructor
  · intro yes
    obtain ⟨xs,seen,ok⟩ := Option.map_eq_some_iff.mp (eq.symm.trans yes)
    have good := (List.cons.inj ok).1
    have canonical := (Normalize.schedule g).canonical_of_decide _ good
    exact ⟨i,xs,by rw [last,seen],canonical,erase g _ canonical good⟩
  · rintro ⟨j,xs,hit,canonical,ok⟩
    have seen := (Delivery.turn.inj (Option.some.inj (last.symm.trans hit))).2.2.1
    rw [eq,seen,Option.map_some,(replay_iff g xs canonical).mpr ok]

theorem checked {a : Normalized I p v 1} {proof : Protocol I (Fin 1) Unit} {answers : Execution.Answers I}
    {log : Log} {d : Message} (prepared : a.graph = proof)
    (diff : v ≠ answers.prover)
    (played : Execution.Played answers proof (fun _ => some d) log (fun _ => some [true])) :
    ∃ xs, projected a log = some (d,a.project (d :: xs)) ∧ a.decide (d :: xs) = true := by
  obtain ⟨i,vs,last,yes⟩ := finalCheck prepared diff played
  simp only [List.ofFn_succ,List.ofFn_zero,List.singleton_append,List.mapM_cons] at last yes
  cases tail : (List.ofFn vs).mapM id with
  | none => rw [tail] at yes; contradiction
  | some xs =>
    rw [tail] at yes last
    have accepted : a.decide (d :: xs) = true := (List.cons.inj (Option.some.inj yes.symm)).1
    refine ⟨xs,?_,accepted⟩
    simp [projected,last,guard,Normalized.canonical,a.canonical_of_decide _ accepted]

variable {g : Protocol I (Fin 0) Unit} {decl : Protocol I (Fin 0) Unit} {policy : Message → Bool}
    {proof : Protocol I (Fin 1) Unit} {accounts : List (Protocol I (Fin 1) Unit)}
    (src : Protocol I (Fin 1) Unit (.publicCoin p v))
    (prepared : normalize src = proof)
    (built : period v decl policy proof accounts = .ok g)
    {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n)

/-- Select the proof child from this run, even when siblings have
    different control flow. No addresses or reruns enter the claim. -/
def Selected (t : RunInputs I n) (p v : Party) (g decl : Protocol I (Fin 0) Unit)
    (policy : Message → Bool) (proof : Protocol I (Fin 1) Unit) (accounts : List (Protocol I (Fin 1) Unit))
    (d : Message) (log : Log) : Prop :=
  ∃ first rest, Execution.Checked (t.answers p) decl (policyCheck v policy :: proof :: accounts)
    (t.run p g).2 d (first :: ⟨log,some [true]⟩ :: rest)

include prepared built in
theorem period_replay (t : RunInputs I n)
    (yes : (observe eval g p v P t).verdict = some true) :
    ∃ log d ts, Selected t p v g decl policy proof accounts d log ∧ policy d = true ∧
      projected (Normalize.schedule src) log = some (d,ts) ∧
      (replay src (fun _ => d)).run ts = some ((fun _ => [true]),[]) := by
  obtain ⟨diff,pos⟩ := positive eval P t yes
  obtain ⟨d,rs,ok,checkedRun,all⟩ := Execution.accepted built (a := t.answers p) diff
    (Execution.played (t.answers p) g Fin.elim0) pos
  have h := checkedRun
  obtain ⟨_,_,_,_,_,children,_⟩ := h
  match rs with
  | [] => contradiction
  | [_] => exact False.elim children.2.2
  | first :: ⟨log,result⟩ :: rest =>
    have eq : result = some [true] := all ⟨log,result⟩ (by simp)
    subst result
    obtain ⟨xs,found,approved⟩ := checked (a := Normalize.schedule src) prepared (answers := t.answers p) diff children.2.2.2.1
    have done := erase src _ ((Normalize.schedule src).canonical_of_decide _ approved) approved
    refine ⟨log,d,_,⟨first,rest,checkedRun⟩,ok,found,?_⟩
    simpa [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
      funext i; rw [Subsingleton.elim i 0]; rfl] using done

include prepared built in
/-- A uniform bound for each approved, harmful declaration lifts to
    the whole period. Fix the prefix h before releasing the fresh tape.
    The caller has to identify the declaration and projected messages
    in the actual run, including which challenges were used. -/
theorem period_bound
    {H W : Type} (prefixes : List H) (fresh : List W) (input : H × W → RunInputs I n)
    (d : H → Message) (bad : H → Prop) (messages : H → W → Transcript I v)
    (aligned : ∀ h ∈ prefixes, ∀ w ∈ fresh, ∀ x log,
      Selected (input (h,w)) p v g decl policy proof accounts x log →
      consistent (· = (d h,messages h w)) (projected (Normalize.schedule src) log))
    {limit : Nat} (bound : ∀ h ∈ prefixes, bad h → policy (d h) = true →
      hits fresh (fun w => (replay src (fun _ => d h)).run (messages h w) =
        some (fun _ => [true],[])) ≤ limit) :
    hits (prefixes.flatMap fun h => fresh.map (Prod.mk h))
      (fun z => (observe eval g p v P (input z)).verdict = some true ∧ bad z.1) ≤
      prefixes.length * limit := by
  let event := fun z : H × W => (observe eval g p v P (input z)).verdict = some true ∧ bad z.1
  have project (z : H × W) (mem : z ∈ prefixes.flatMap fun h => fresh.map (Prod.mk h))
      (yes : event z) : z.1 ∈ prefixes ∧ bad z.1 ∧ policy (d z.1) = true ∧
      (replay src (fun _ => d z.1)).run (messages z.1 z.2) = some (fun _ => [true],[]) := by
    obtain ⟨h,hh,mem⟩ := List.mem_flatMap.mp mem
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp mem
    obtain ⟨m,x,ts,ran,ok,found,accepted⟩ :=
      period_replay src prepared built eval P (input (h,w)) yes.1
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (aligned h hh w hw x m ran (x,ts) found)
    exact ⟨hh,yes.2,ok,accepted⟩
  rw [hits.restrict]
  refine hits.sequential prefixes fresh (fun h => h ∈ prefixes ∧ bad h ∧ policy (d h) = true)
    _ List.countP_le_length ?_ ?_
  · rintro z ⟨mem,yes⟩
    obtain ⟨hh,lost,ok,_⟩ := project z mem yes
    exact ⟨hh,lost,ok⟩
  · rintro h ⟨hh,lost,ok⟩
    exact Nat.le_trans (hits.mono _ (fun w e => (project (h,w) e.1 e.2).2.2.2)) (bound h hh lost ok)

end
end Rounds.Normalize
