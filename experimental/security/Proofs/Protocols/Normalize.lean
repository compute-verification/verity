import verity.protocols.proof.Normalize
import security.Proofs.Protocols.Composition

/-! Replay follows only the selected arms. The input records who sent
    each message. Prover replies are arbitrary, including during replay. -/
set_option autoImplicit false
namespace Rounds.Normalize
open Verity Normalized
variable {I : Inputs} {p v : Party} {n k : Nat} {X Y S α β γ δ : Type}

/-- A reply carries no coin request. Each verifier message keeps the
    exact request and width from the source, even if requests repeat. -/
abbrev Transcript (I : Inputs) (v : Party) := List (Option (I v Message × Nat) × Message)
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
  g.foldM nextMove (fun _ => select) args

/-- The messages after the public inputs, in slot order. -/
def messages (n : Nat) (slots : List (Slot I p v)) (xs : List Message) : Transcript I v :=
  (slots.zipIdx n).map fun (s,i) => (s.coins,xs[i]?.getD [])

variable (xs : List Message) (start : Nat)
private def good (l : Layout I p v) : Prop :=
  l.valid xs = true ∧ ((l.slots.reverse.zipIdx start).all fun (s,i) =>
    xs[i]?.any (s.canonical (xs.take i))) = true

private def Related (value : α → β) (f : Build I p v α) (r : Read I v β) : Prop :=
  ∀ active l, l.next = start + l.slots.length →
    let (out,w) := f active l
    w.next = start + w.slots.length ∧ (good xs start w → good xs start l ∧
      ∃ ys, (messages start l.slots.reverse xs ++ ys).Sublist (messages start w.slots.reverse xs) ∧
        (active xs = true → ∀ tail, r.run (ys ++ tail) = some (value out,tail)))

private theorem unit (value : α → β) (x : α) :
    Related (I := I) (p := p) (v := v) xs start value (pure x) (pure (value x)) := by
  intro active l size
  exact ⟨size,fun ok => ⟨ok,[],by simp,fun _ _ => rfl⟩⟩

variable {xs : List Message} {start : Nat}
private theorem bind {value : α → β} {result : γ → δ}
    {f : Build I p v α} {g : α → Build I p v γ} {r : Read I v β} {s : β → Read I v δ}
    (a : Related xs start value f r)
    (b : ∀ x, Related xs start result (g x) (s (value x))) :
    Related xs start result (f >>= g) (r >>= s) := by
  intro active l size
  obtain ⟨mid,first⟩ := a active l size
  obtain ⟨last,second⟩ := b (f active l).1 active _ mid
  refine ⟨last,fun ok => ?_⟩
  obtain ⟨valid,zs,subZ,runZ⟩ := second ok
  obtain ⟨init,ys,subY,runY⟩ := first valid
  refine ⟨init,ys ++ zs,?_,?_⟩
  · rw [← List.append_assoc]
    exact (subY.append_right _).trans subZ
  · intro on tail
    rw [List.append_assoc,StateT.run_bind,runY on]
    exact runZ on tail

private theorem emit (xs : List Message) (start : Nat) (slot : (List Message → Bool) → Slot I p v)
    (tag : Option (I v Message × Nat)) (width : Nat)
    (sender : ∀ a, (slot a).coins = tag)
    (sized : ∀ a ys msg, (slot a).canonical ys msg = true → msg.length = width) :
    Related xs start (fun f : Wire => f xs) (fun active l =>
      ((fun ms : List Message => ms[l.next]?.getD []),
       {l with slots := slot active :: l.slots,next := l.next+1})) (read tag width) := by
  intro active l size
  refine ⟨by simp [size,Nat.add_assoc],fun ok => ?_⟩
  simp only [good,List.reverse_cons,List.zipIdx_append,List.length_reverse,List.zipIdx_singleton,
    List.all_append,Bool.and_eq_true,List.all_cons,List.all_nil,and_true,← size] at ok
  obtain ⟨valid,prior,h⟩ := ok
  obtain ⟨msg,seen,legal⟩ := (Option.any_eq_true ..).mp h
  refine ⟨⟨valid,prior⟩,[(tag,msg)],?_,?_⟩
  · simp [messages,List.zipIdx_append,← size,seen,sender]
  · intro _ tail
    simp [read,StateT.run,seen,sized _ _ _ legal,guard]

private theorem move (xs : List Message) (start : Nat)
    (op : Move I p v k) (args : Fin k → Wire) :
    Related xs start (fun f : Wire => f xs) (perform op args)
      (nextMove op fun i => args i xs) := by
  cases op with
  | compute f => exact unit xs start _ _
  | reply w req f =>
    apply emit xs start (fun active => .reply w req active (fun x ys => f x fun i => args i ys))
      none w (fun _ => rfl)
    simp [Slot.canonical]
    exact fun _ _ _ h _ => h
  | challenge slot =>
    apply emit xs start (fun _ => .challenge slot) (some slot) slot.2 (fun _ => rfl)
    simp [Slot.canonical]

private def atInput (xs : List Message) (args : X → Wire) := fun i => args i xs

private theorem choice {t e : Unit → Build I p v (Fin k → Wire)}
    {r s : Unit → Read I v (Fin k → Message)} (b : Wire)
    (yes : Related xs start (atInput xs) (t ()) (r ()))
    (no : Related xs start (atInput xs) (e ()) (s ())) :
    Related xs start (atInput xs) (choose b t e) (select (b xs) r s) := by
  intro active l size
  let a := {l with valid := fun w => l.valid w && (!active w || (b w).length == 1)}
  let arm := fun bit w => active w && b w == [bit]
  obtain ⟨mid,first⟩ := yes (arm true) a size
  obtain ⟨last,second⟩ := no (arm false) _ mid
  refine ⟨last,fun ok => ?_⟩
  obtain ⟨valid,zs,subZ,runZ⟩ := second ok
  obtain ⟨init,ys,subY,runY⟩ := first valid
  obtain ⟨prev,bit⟩ := Bool.and_eq_true_iff.mp init.1
  refine ⟨⟨prev,init.2⟩,?_⟩
  have pre := (List.sublist_append_left ..).trans subY
  have post := (List.sublist_append_left ..).trans subZ
  by_cases on : active xs = true
  · have len : (b xs).length = 1 := by simpa [on] using bit
    obtain ⟨c,h⟩ := List.length_eq_one_iff.mp len
    cases c with
    | false =>
      refine ⟨zs,(pre.append_right _).trans subZ,fun _ tail => ?_⟩
      have eq := runZ (by simp [arm,on,h]) tail
      unfold atInput at eq ⊢
      simpa [choose,select,h,arm,a] using eq
    | true =>
      refine ⟨ys,subY.trans post,fun _ tail => ?_⟩
      have eq := runY (by simp [arm,on,h]) tail
      unfold atInput at eq ⊢
      simpa [choose,select,h,arm,a] using eq
  · exact ⟨[],by simpa using pre.trans post,fun yes => (on yes).elim⟩

private theorem sum (a : X → Wire) (b : Y → Wire) :
    atInput xs (Sum.elim a b) = Sum.elim (atInput xs a) (atInput xs b) := by
  funext i
  cases i <;> rfl

private theorem const (x : X → Wire) (y : X → Message) (eq : atInput xs x = y) :
    Related (I := I) (p := p) (v := v) xs start (atInput xs) (pure x) (pure y) :=
  eq ▸ unit xs start _ x

open Dataflow in
private theorem iterations {f : Fin n → (S ⊕ X → Wire) → Build I p v (S ⊕ Y → Wire)}
    {r : Fin n → (S ⊕ X → Message) → Read I v (S ⊕ Y → Message)}
    (h : ∀ i x, Related xs start (atInput xs) (f i x) (r i (atInput xs x)))
    (x : Batch S n X → Wire) :
    Related xs start (atInput xs) (iterateM f x) (iterateM r (atInput xs x)) := by
  induction n with
  | zero =>
    rw [iterateM,iterateM]
    apply const
    funext i
    cases i with
    | inl => rfl
    | inr z => exact Fin.elim0 z.1
  | succ n ih =>
    rw [iterateM,iterateM]
    have first := h 0 (Sum.elim (fun s => x (.inl s)) fun a => x (.inr (0,a)))
    rw [sum] at first
    refine bind first fun a => ?_
    have tail := ih (f := fun i => f i.succ) (r := fun i => r i.succ)
      (fun i => h i.succ) (Sum.elim (fun s => a (.inl s)) fun (i,u) => x (.inr (i.succ,u)))
    rw [sum] at tail
    refine bind tail fun b => ?_
    apply const
    funext i
    cases i with
    | inl => rfl
    | inr z => obtain ⟨i,y⟩ := z; cases i using Fin.cases <;> rfl

private theorem source (xs : List Message) (start : Nat)
    (g : Interaction I p v X Y) (x : X → Wire) :
    Related xs start (atInput xs)
      (g.foldM (m := Build I p v) perform (fun _ => choose) x)
      (replay g (atInput xs x)) := by
  induction g with
  | ret => exact unit xs start _ _
  | apply op args rest ih =>
    simp only [replay,Dataflow.foldM] at ih ⊢
    refine bind (move xs start op (x ∘ args)) fun a => ?_
    have next := ih (Sum.elim x fun _ => a)
    rw [sum] at next
    exact next
  | cond b t e rest ht he ih =>
    simp only [replay,Dataflow.foldM] at ht he ih ⊢
    refine bind (choice (x b) (ht x) (he x)) fun a => ?_
    simpa only [sum] using ih (Sum.elim x a)
  | loop body args rest it ih =>
    simp only [replay,Dataflow.foldM] at it ih ⊢
    refine bind (iterations it (x ∘ args)) fun a => ?_
    simpa only [sum] using ih (Sum.elim x a)

/-- Erasing unused messages preserves an accepting transcript. Statements
    are the first n inputs. This is a pointwise implication, with no
    assumption about who chose the prover's messages. -/
theorem erase (g : Interaction I p v (Fin n) Unit) (xs : List Message)
    (canonical : (normalize g).canonical xs = true)
    (accepted : (normalize g).decide xs = true) :
    ∃ ys, ys.Sublist (messages n (normalize g).slots xs) ∧
      (replay g (fun i => xs[i.val]?.getD [])).run ys = some ((fun _ => [true]),[]) := by
  let input := fun (i : Fin n) (ms : List Message) => ms[i.val]?.getD []
  obtain ⟨_,h⟩ := source xs n g input (fun _ => true) {next := n} rfl
  obtain ⟨_,ys,sub,ok⟩ := h ⟨(Bool.and_eq_true_iff.mp accepted).1,
    (Bool.and_eq_true_iff.mp canonical).2⟩
  refine ⟨ys,sub,?_⟩
  have eq := ok rfl []
  rw [List.append_nil] at eq
  refine eq.trans ?_
  congr 2
  funext i
  exact eq_of_beq (Bool.and_eq_true_iff.mp accepted).2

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
        (fun xs => b.canonical xs && b.decide xs) with output := false} := by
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

open Verity.Properties in
/-- The normalized child of an accepting period replays at the very
    declaration approved by policy. Accounting children can be arbitrary.
    The selected messages come from that run in their original order. -/
theorem period_replay {g : Protocol I} {decl : Graph I 0} {policy : Message → Bool}
    {proof : Graph I 1} {accounts : List (Graph I 1)}
    (src : Interaction I p v (Fin 1) Unit)
    (prepared : Graph.ofRounds 1 (normalize src).protocol = .ok proof)
    (built : (period v decl policy proof accounts).bind lower = .ok g)
    {Op : Nat → Type} (eval : ∀ {k}, Op k → Bits k → Bool)
    (P : Program Op n) (t : RunInputs I n)
    (yes : (observe eval g p v 0 P t).verdict = some true) :
    ∃ l : Rounds.Layout g v decl (policyCheck v policy :: proof :: accounts),
      ∃ m d r js xs ys, Program.play g p t.input t.reply = .ok m ∧
      m[l.d]?.join = some d ∧ policy d = true ∧
      l.projections[1]? = some r ∧ r.positions = js ++ [r.result] ∧
      js.mapM (fun i => m[i]?.join) = some xs ∧ (normalize src).canonical (d :: xs) = true ∧
      ys.Sublist (messages 1 (normalize src).slots (d :: xs)) ∧
      (replay src (fun _ => d)).run ys = some ((fun _ => [true]),[]) := by
  obtain ⟨l⟩ := period_layout built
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
  change some [(normalize src).canonical msgs && (normalize src).decide msgs] = some [true] at approved
  rw [List.mapM_cons,declared] at read
  cases seen : js.mapM (fun i => m[i]?.join) <;> simp [seen] at read
  rename_i xs
  subst msgs
  obtain ⟨canonical,accepted⟩ := Bool.and_eq_true_iff.mp (List.cons.inj (Option.some.inj approved)).1
  obtain ⟨ys,sub,done⟩ := erase src _ canonical accepted
  exact ⟨l,m,d,r,js,_,ys,ran,declared,ok,by rw [eq]; rfl,loc,seen,canonical,sub,by
    simpa [show (fun i : Fin 1 => (d :: xs)[i.val]?.getD []) = fun _ => d by
      funext i; rw [Subsingleton.elim i 0]; rfl] using done⟩

end
end Rounds.Normalize
