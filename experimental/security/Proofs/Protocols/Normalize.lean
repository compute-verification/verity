import security.Properties.Reference.Recursion
import security.Proofs.Finite
import verity.protocols.proof.Normalize
import security.Proofs.Protocols.Composition

/-! Replay follows only the selected arms. The input records who sent
    each message. Prover replies are arbitrary, including during replay. -/
set_option autoImplicit false
namespace Rounds.Normalize
open Verity Normalized
variable {I : Inputs} {p v : Party} {n k : Nat} {X Y S α β γ δ : Type}

noncomputable section
open Classical
private abbrev Read (I : Inputs) (v : Party) := StateT (Transcript I v) Option

private def read (tag : Option (I v Message × Nat)) (width : Nat) : Read I v Message := fun ts => do
  let (sender,msg) :: rest := ts | none
  guard (sender = tag ∧ msg.length = width)
  return (msg,rest)

private def nextMove (op : Move I p v n) (args : Fin n → Message) : Read I v Message :=
  match op with
  | .compute f => pure (f args)
  | .reply w .. => read none w
  | .challenge slot => read (some slot) slot.2

private def select (b : Message) (t e : Unit → Read I v α) : Read I v α :=
  match b with
  | [true] => t ()
  | [false] => e ()
  | _ => fun _ => none

/-- Source semantics for a complete transcript. Every active reply and
    challenge consumes the next message, with the right sender and width. -/
def replay (g : Interaction I p v X Y) (args : X → Message) : StateT (Transcript I v) Option (Y → Message) :=
  g.foldM nextMove (fun f args => pure (f args)) (fun _ => select) args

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
    (sender : ∀ a, (slot a).coins = tag) (enabled : ∀ a, (slot a).active = a)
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
    (op : Move I p v k) (args : Fin k → Wire)
    (fixed : Stable xs n (atInput args)) :
    Related xs start n id (perform none op args)
      (nextMove op fun i => args i xs) := by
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
    (g : Interaction I p v X Y) (x : X → Wire) (k : Nat) (fixed : Stable xs k (atInput x)) :
    Related xs start k atInput
      (g.foldM (m := Build I p v) (perform none) (compute none) (fun _ => choose) x)
      (replay g (atInput x xs)) := by
  induction g generalizing k with
  | ret refs =>
    exact unit (fun i hi => funext fun j => congrFun (fixed i hi) (refs j)) rfl
  | apply op args rest ih =>
    simp only [replay,Dataflow.foldM] at ih ⊢
    have before : Stable xs k (atInput (x ∘ args)) :=
      fun i hi => funext fun j => congrFun (fixed i hi) (args j)
    refine bind (move op (x ∘ args) before) fun a j le known => ?_
    have next := ih (Sum.elim x fun _ => a) j
      ((fixed.mono le).sum (fun i hi => funext fun _ => known i hi))
    rw [sum] at next
    exact next
  | @letMany _ _ _ K f args rest ih =>
    simp only [replay,Dataflow.foldM] at ih ⊢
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
    simp only [replay,Dataflow.foldM] at ht he ih ⊢
    refine bind (choice (x b) (fun i hi => congrFun (fixed i hi) b)
      (ht x k fixed) (he x k fixed)) fun a j le known => ?_
    simpa only [sum] using ih (Sum.elim x a) j ((fixed.mono le).sum known)
  | loop body args rest it ih =>
    simp only [replay,Dataflow.foldM] at it ih ⊢
    have before : Stable xs k (atInput (x ∘ args)) :=
      fun i hi => funext fun j => congrFun (fixed i hi) (args j)
    refine bind (iterations it (x ∘ args) before) fun a j le known => ?_
    simpa only [sum] using ih (Sum.elim x a) j ((fixed.mono le).sum known)

/-- For a complete canonical transcript, the padded decision and
    source replay agree in both directions. Even a malformed active
    selector is rejected by both. The first n messages are public inputs. -/
theorem replay_iff (g : Interaction I p v (Fin n) Unit) (xs : List Message)
    (canonical : (normalize g).canonical xs = true) :
    (normalize g).decide xs = true ↔
    (replay g (fun i => xs[i.val]?.getD [])).run ((normalize g).project xs) =
      some ((fun _ => [true]),[]) := by
  let input := fun (i : Fin n) (ms : List Message) => ms[i.val]?.getD []
  have fixed : Stable xs n (atInput input) := by
    intro i hi
    funext j
    simp [atInput,input,Nat.lt_of_lt_of_le j.isLt hi]
  obtain ⟨_,_,_,h⟩ := source xs n g input n fixed (fun _ => true) {next := n}
    rfl (Nat.le_refl _) (fun _ _ => rfl)
  obtain ⟨_,ys,valid,eqV,sub,ok⟩ := h (Bool.and_eq_true_iff.mp canonical).2
  change (normalize g).project xs = ys at sub
  simp only [ite_true] at ok
  have eq := ok []
  rw [List.append_nil] at eq
  let build := g.foldM (m := Build I p v) (perform none) (compute none) (fun _ => choose) input (fun _ => true) {next := n}
  unfold normalize
  simp only [perform_eq,compute_eq]
  change (((normalize g).canonical xs && (build.2.valid xs && (build.1 () xs == [true]))) = true ↔
    (replay g (atInput input xs)).run ((normalize g).project xs) = _)
  rw [canonical,Bool.true_and,sub,eq,eqV]
  cases valid <;> simp [build,atInput,funext_iff]
  exact ⟨fun h _ => h, fun h => h ()⟩

theorem erase (g : Interaction I p v (Fin n) Unit) (xs : List Message)
    (canonical : (normalize g).canonical xs = true)
    (accepted : (normalize g).decide xs = true) :
    (replay g (fun i => xs[i.val]?.getD [])).run ((normalize g).project xs) =
      some ((fun _ => [true]),[]) :=
  (replay_iff g xs canonical).mp accepted

private def extend (env : Fin k → Nat) (j : Nat) (i : Fin (k+1)) : Nat :=
  Sum.elim env (fun _ : Unit => j) (if h : i.val < k then .inl ⟨i.val,h⟩ else .inr ())

private theorem extend_eq (env : Fin k → Nat) (j : Nat) :
    List.ofFn (extend env j) = List.ofFn env ++ [j] := by
  rw [List.ofFn_add]
  simp [extend,List.ofFn_succ]

private theorem range_args {args : List (Fin k)}
    (eq : (List.range k).mapM (fun i => if h : i < k then some (⟨i,h⟩ : Fin k) else none)
      = some args) (env : Fin k → Nat) :
    List.ofFn (env ∘ args.toArray.toVector.get) = List.ofFn env := by
  have back : ∀ (is : List Nat) (as : List (Fin k)),
      is.mapM (fun i => if h : i < k then some (⟨i,h⟩ : Fin k) else none) = some as →
      as.map Fin.val = is := by
    intro is
    induction is with
    | nil => simp
    | cons i is ih =>
      intro as h
      simp only [List.mapM_cons,Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at h
      obtain ⟨j,hj,js,hjs,rfl⟩ := h
      split at hj <;> try contradiction
      cases hj
      simp [ih _ hjs]
  have map := back _ _ eq
  have len := congrArg List.length map
  simp at len
  apply List.ext_getElem
  · simp [len]
  · intro i h₁ h₂
    have hi : i < k := by simpa using h₂
    have ha : i < args.length := len.symm ▸ hi
    have pos := congrArg (fun ns => ns[i]?) map
    simp [ha,hi] at pos
    simp
    apply congrArg env
    exact Fin.ext pos

private theorem imported {g : Protocol I} {a : Graph I k} {env : Fin k → Nat}
    {ids : List Nat} {out : Nat} (rs : Protocol I) (v : Party) (f : List Message → Bool)
    (built : readRounds (k := k) (k + rs.length)
      (rs ++ [verdict v (List.range (k + rs.length)) f]) = some a)
    (placed : Placed g a env ids (fun _ => out) []) :
    ∃ js, ids = js ++ [out] ∧
      g.unmark[out]? = some {verdict v (List.ofFn env ++ js) f with output := false} := by
  induction rs generalizing k ids with
  | nil =>
    simp only [List.length_nil,Nat.add_zero,List.nil_append,readRounds] at built
    split at built <;> try contradiction
    rename_i deps args
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at built
    obtain ⟨_,rest,rfl⟩ := built
    simp at rest
    subst_vars
    obtain ⟨j,more,rfl,wire,fin⟩ := Placed.step.mp placed
    obtain ⟨same,rfl⟩ := Placed.ret.mp (Placed.rewire.mp fin)
    have eq : j = out := by simpa using congrFun same ()
    subst j
    refine ⟨[],rfl,?_⟩
    simp only [Action.wire,range_args args,List.append_nil] at wire ⊢
    exact wire
  | cons r rs ih =>
    rw [List.cons_append,List.length_cons,show k + (rs.length+1) = k+1 + rs.length by omega,
      readRounds] at built
    split at built <;> try contradiction
    rename_i deps args
    simp only [Option.bind_eq_bind,Option.bind_eq_some_iff,Option.pure_def,Option.some.injEq] at built
    obtain ⟨_,rest,rfl⟩ := built
    obtain ⟨j,more,rfl,_,fin⟩ := Placed.step.mp placed
    obtain ⟨js,rfl,wire⟩ := ih (env := extend env j) rest (Placed.rewire.mp fin)
    rw [extend_eq,List.append_assoc] at wire
    exact ⟨j :: js,rfl,wire⟩

private theorem finalWire {g : Protocol I} {a : Graph I k} {env : Fin k → Nat}
    {ids : List Nat} {out : Nat} (b : Normalized I p v k)
    (built : Graph.ofRounds k b.protocol = .ok a)
    (placed : Placed g a env ids (fun _ => out) []) :
    ∃ js, ids = js ++ [out] ∧
      g.unmark[out]? = some {verdict v (List.ofFn env ++ js)
        b.decide with output := false} := by
  let pre : Protocol I := (b.slots.zipIdx k).map (fun (s,i) => s.round i)
  have none : pre.outputs = [] := by
    simp only [Protocol.outputs,List.filterMap_eq_nil_iff]
    rintro ⟨r,i⟩ h
    obtain ⟨s,h⟩ := List.mem_iff_getElem?.mp h
    simp only [pre,List.getElem?_zipIdx,List.getElem?_map] at h
    cases eq : b.slots[s]? with
    | none => simp [eq] at h
    | some slot =>
      simp [eq] at h
      obtain ⟨rfl,rfl⟩ := h
      cases slot <;> rfl
  have len : pre.length = b.slots.length := by simp [pre]
  have shape : b.protocol.outputs = [pre.length] := by
    unfold Protocol.outputs at none ⊢
    rw [Normalized.protocol,List.zipIdx_append,List.filterMap_append,none]
    simp [pre,List.zipIdx,verdict]
  unfold Graph.ofRounds at built
  rw [shape] at built
  simp only [Normalized.protocol,← len] at built
  split at built <;> try contradiction
  rename_i body ok
  cases built
  exact imported pre v _ ok placed

open Verity.Properties
variable {g : Protocol I} {decl : Graph I 0} {policy : Message → Bool}
    {proof : Graph I 1} {accounts : List (Graph I 1)}

/-- Read the declaration and the active transcript from one period.
    The argument follows policy. Its last position is the verdict. -/
def projected (a : Normalized I p v 1)
    (l : Rounds.Layout g v decl (policyCheck v policy :: proof :: accounts))
    (m : History) : Option (Message × Transcript I v) := do
  let d ← m[l.d]?.join
  let r ← l.projections[1]?
  let xs ← r.positions.dropLast.mapM (fun i => m[i]?.join)
  guard (policy d && a.canonical (d :: xs))
  return (d,a.project (d :: xs))

variable (src : Interaction I p v (Fin 1) Unit)
    (prepared : Graph.ofRounds 1 (normalize src).protocol = .ok proof)
    (l : Rounds.Layout g v decl (policyCheck v policy :: proof :: accounts))
    {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool) (P : Program Op n)

include prepared in
/-- Use the layout from period_layout. The argument replays at exactly
    the declaration approved by policy, whatever its siblings do. -/
theorem period_replay (t : RunInputs I n)
    (yes : (observe eval g p v 0 P t).verdict = some true) :
    ∃ m d ts, Program.play g p t.input t.reply = .ok m ∧ policy d = true ∧
      projected (normalize src) l m = some (d,ts) ∧
      (replay src (fun _ => d)).run ts = some ((fun _ => [true]),[]) := by
  obtain ⟨m,d,ran,declared,ok,all⟩ := l.accepted eval P t yes
  have diff : v ≠ p := by
    obtain ⟨_,_,selected,_⟩ := positive eval P t yes
    intro eq
    simp [Verity.Properties.decision,eq,guard] at selected
    contradiction
  have h := l.projected
  obtain ⟨first,r,rs,eq⟩ : ∃ a b rest, l.projections = a :: b :: rest := by
    cases hh : l.projections with
    | nil => rw [hh] at h; contradiction
    | cons a rs =>
      cases rs with
      | nil => rw [hh] at h; exact False.elim h.2.2
      | cons b rest => exact ⟨a,b,rest,rfl⟩
  rw [eq] at h
  obtain ⟨js,loc,wire⟩ := finalWire _ prepared h.2.2.2.1
  obtain ⟨_,atR⟩ := Protocol.at_unmark wire
  obtain ⟨msgs,read,approved⟩ := answered t ran atR diff (all r (by simp [eq]))
  change (l.d :: js).mapM (fun i => m[i]?.join) = some msgs at read
  change some [(normalize src).decide msgs] = some [true] at approved
  rw [List.mapM_cons,declared] at read
  cases seen : js.mapM (fun i => m[i]?.join) <;> simp [seen] at read
  rename_i xs
  subst msgs
  have accepted := (List.cons.inj (Option.some.inj approved)).1
  have canonical : (normalize src).canonical (d :: xs) = true := (normalize src).canonical_of_decide _ accepted
  have done := erase src _ canonical accepted
  refine ⟨m,d,(normalize src).project (d :: xs),ran,ok,?_,?_⟩
  · simp [projected,declared,eq,loc,seen,ok,canonical,guard]
  · simpa [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
      funext i; rw [Subsingleton.elim i 0]; rfl] using done

include prepared in
/-- A uniform bound for each approved, harmful declaration lifts to
    the whole period. Fix the prefix h before releasing the fresh tape.
    The caller has to identify the declaration and projected messages
    in the actual run, including which challenges were used. -/
theorem period_bound
    {H W : Type} (prefixes : List H) (fresh : List W) (input : H × W → RunInputs I n)
    (d : H → Message) (bad : H → Prop) (messages : H → W → Transcript I v)
    (aligned : ∀ h ∈ prefixes, ∀ w ∈ fresh, ∀ m,
      Program.play g p (input (h,w)).input (input (h,w)).reply = .ok m →
      consistent (· = (d h,messages h w)) (projected (normalize src) l m))
    {limit : Nat} (bound : ∀ h ∈ prefixes, bad h → policy (d h) = true →
      hits fresh (fun w => (replay src (fun _ => d h)).run (messages h w) =
        some (fun _ => [true],[])) ≤ limit) :
    hits (prefixes.flatMap fun h => fresh.map (Prod.mk h))
      (fun z => (observe eval g p v 0 P (input z)).verdict = some true ∧ bad z.1) ≤
      prefixes.length * limit := by
  let event := fun z : H × W => (observe eval g p v 0 P (input z)).verdict = some true ∧ bad z.1
  have project (z : H × W) (mem : z ∈ prefixes.flatMap fun h => fresh.map (Prod.mk h))
      (yes : event z) : z.1 ∈ prefixes ∧ bad z.1 ∧ policy (d z.1) = true ∧
      (replay src (fun _ => d z.1)).run (messages z.1 z.2) = some (fun _ => [true],[]) := by
    obtain ⟨h,hh,mem⟩ := List.mem_flatMap.mp mem
    obtain ⟨w,hw,rfl⟩ := List.mem_map.mp mem
    obtain ⟨m,x,ts,ran,ok,found,accepted⟩ :=
      period_replay src prepared l eval P (input (h,w)) yes.1
    obtain ⟨rfl,rfl⟩ := Prod.mk.inj (aligned h hh w hw m ran (x,ts) found)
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
