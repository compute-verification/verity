module

public import verity.circuits.Structured

/-! Record calls as their definitions are reached. Both evaluators use this
    traversal. The specification records the entire syntax tree first. -/
@[expose] public section
set_option autoImplicit false
set_option backward.privateInPublic true
set_option backward.privateInPublic.warn false
namespace Verity.Circuit.Program
namespace Visit
open Verity
open Verity.Program (Node Binding Code recordAnnotations)
open Verity.Dataflow (iterateM Numbering)

-- Capture the table, dropping the function (and all the wiring it closes over).
@[noinline, nospecialize] private def withTable {α I β : Type} (o : Numbering I)
    (t : Vector α o.size) (k : (I → α) → β) : β := k fun i => t[o.index i]

private def memo {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : β :=
  if o.size ≤ 65536 then withTable o (Vector.ofFn (f ∘ o.name)) k else k f

private theorem memo_eq {α I β : Type} (o : Numbering I) (f : I → α) (k : (I → α) → β) : memo o f k = k f := by
  unfold memo withTable
  split
  · congr 1; funext i; simp [o.name_index]
  · rfl

variable {Op : Nat → Type} {Tag I O : Type}
  {V : Type} {m : Type → Type} [Monad m]
  (eval : ∀ {X Y}, Instruction (Node Op) Binding X Y → (X → V) → m (Y → V))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

/-- The results of a branch or a named call have a known order, so they can be tabulated. -/
private def results {α β : Type} : {I O : Type} → (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) → p.Orders → (O → α) → ((O → α) → β) → β
  | _, _, .branch .., d, f, k => memo d.1 f k
  | _, _, .annotate .., d, f, k => memo d.2.1 f k
  | _, _, .let _ _ rest, d, f, k => results rest d.2 f k
  | _, _, .prim _, _, f, k | _, _, .ret _, _, f, k | _, _, .scan .., _, f, k => k f

private theorem results_eq {α β I O : Type} (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) (d : p.Orders) (f : O → α) (k : (O → α) → β) :
    results p d f k = k f := by
  induction p with
  | branch | annotate => exact memo_eq _ f k
  | «let» _ _ rest _ ih => exact ih d.2 f k
  | _ => rfl

private def wrap (tag : Option Nat) (ins : Family I) (outs : Family O)
    (body : (I → V) → m (O → V)) (path : Option (List Nat) := none) (x : I → V) :
    m (O → V) := do
  let _ ← eval (.compute (.record (.enter tag path))) (x ∘ ins.get)
  let y ← body x
  let _ ← eval (.compute (.record .leave)) (y ∘ outs.get)
  return y

private def go (tag : Tag → Nat) (path : List Nat) (slot : Option Nat) :
    {I O : Type} → (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) → p.Orders → (I → V) → m (O → V)
  | _, _, .prim (.action op), _, x => eval (.action (.gate op)) x
  | _, _, .prim (.compute f), _, _ => nomatch f
  | _, _, .ret w, _, x => pure (x ∘ w)
  | _, _, .let p args rest, d, x => do
    let i := slot.getD 0
    let y ← go tag (path ++ [i]) none p d.1 (x ∘ args)
    results p d.1 y fun y => go tag path (some (i+1)) rest d.2 (Sum.elim x y)
  | _, _, .branch b y n, d, x =>
    let here := path ++ slot.toList
    choose (x b) (fun _ => go tag (here ++ [0]) none y d.2.1 x)
      (fun _ => go tag (here ++ [1]) none n d.2.2 x)
  | _, _, .scan n body, d, x =>
    let step := wrap eval none .empty .empty (go tag [] none body d)
    wrap eval none .empty .empty (iterateM (n := n) (fun _ => step))
      (some (path ++ slot.toList)) x
  | _, _, .annotate t p, d, x =>
    wrap eval (some (tag t)) ⟨_,d.1.name⟩ ⟨_,d.2.1.name⟩
      (fun x => memo d.1 x (go tag [] (some 0) p d.2.2)) (some (path ++ slot.toList)) x

private def run (p : Code Op I O) (x : I → V) :=
  p.runWith eval (fun _ => choose) x

private theorem wrap_run (tag : Option Nat) (ins : Family I) (outs : Family O)
    (p : Code Op I O) (path : Option (List Nat)) :
    wrap eval tag ins outs (run eval choose p) path =
      run eval choose (Verity.Program.region tag ins outs p path) := by
  funext x
  simp only [wrap,run,Verity.Program.region,Dataflow.Program.letOp,Dataflow.Program.runWith]
  rfl

private theorem run_scan {S X Y : Type} {n : Nat} (p : Code Op (S ⊕ X) (S ⊕ Y)) :
    iterateM (n := n) (fun _ => run eval choose p) = run eval choose (.scan n p) := by
  funext x
  simp only [run,Dataflow.Program.runWith]
  rfl

private theorem correct (tag : Tag → Nat) (path : List Nat) (slot : Option Nat)
    (p : Dataflow.Program (Instruction Op GatesOnly) Tag I O) (d : p.Orders) :
    go eval choose tag path slot p d =
      run eval choose (recordAnnotations.go tag path slot p d) := by
  induction p generalizing path slot with
  | prim op =>
    cases op with
    | compute f => nomatch f
    | action op => funext x; simp only [go,recordAnnotations.go,run,Dataflow.Program.runWith]
  | ret w => funext x; simp only [go,recordAnnotations.go,run,Dataflow.Program.runWith]
  | «let» p args rest hp hr =>
    funext x
    simp only [go,recordAnnotations.go,results_eq,hp,hr,run,Dataflow.Program.runWith]
  | branch b y n hy hn =>
    funext x
    simp only [go,recordAnnotations.go,hy,hn,run,Dataflow.Program.runWith]
  | annotate t p hp =>
    funext x
    simp only [go,recordAnnotations.go,memo_eq,hp,wrap_run]
  | scan n p hp =>
    funext x
    simp only [go,recordAnnotations.go,Verity.Program.scan]
    change p.Orders at d
    simp only [hp [] none d,wrap_run,run_scan]

end Visit

open Verity.Program
open Dataflow.Program (dispatch)
variable {Op : Nat → Type} [GateCodec Op] {I O : Shape}

private def emit (I : Shape) (ports : List O.Pos) : Code Op (Fin I.width ⊕ O.Pos) (Fin 0) :=
  ((ports.map O.order.index).foldr output done).rewire (Sum.inr ∘ O.order.name)

/-- The reference circuit with calls recorded and the specified wires
    emitted in order. Use execute or unroll for path-directed traversal. -/
def close (p : Program Op I O) (ports : List O.Pos) : Verity.Program Op I.width :=
  .let (recordAnnotations id p.graph p.orders) I.order.index (emit (O := O) I ports)

section
variable {V : Type} {m : Type → Type} [Monad m]
  (perform : ∀ {n}, Node Op n → (Fin n → V) → m V)
  (compute : ∀ {n K}, Binding n K → (Fin n → V) → m (Thunk (K → V)))
  (choose : ∀ {Y : Type}, V → (Unit → m (Y → V)) → (Unit → m (Y → V)) → m (Y → V))

/-- Run the chosen handlers on reached gates and call boundaries. -/
def traverse (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    m (Fin 0 → V) := do
  let y ← Visit.go (dispatch perform compute) choose id [] none p.graph p.orders (x ∘ I.order.index)
  Visit.memo O.order y fun y =>
    Visit.run (dispatch perform compute) choose (emit (O := O) I ports) (Sum.elim x y)

/-- Caching and recording calls as they are reached preserve every handler effect. -/
theorem traverse_eq (p : Program Op I O) (ports : List O.Pos) (x : Fin I.width → V) :
    traverse perform compute choose p ports x =
      (p.close ports).foldActions perform compute (fun _ => choose) x := by
  simp only [traverse, Visit.memo_eq, Visit.correct]
  rfl
end

section
open History
variable {V : Type} {n : Nat}

-- Walk back once, assigning final wire numbers directly. Only boundaries
-- need replaying in forward order to recover the call stack.
private abbrev Mark := Nat × Boundary × Family Nat

private def visitMark (s : Stack) (m : Mark) := s.visit m.1 m.2.1 m.2.2

private def collect {n : Nat} : {k : Nat} → History Op V k → k ≤ n →
    List (Fin n) → List (Fin n) → List Mark → List (Fin n) × List (Fin n) × Stack
  | _, .start _, _, os, ts, ms => (os,ts,ms.foldl visitMark ({},[]))
  | _, .input h _ _, le, os, ts, ms | _, .apply h _ _ _, le, os, ts, ms =>
    collect h (Nat.le_of_succ_le le) os ts ms
  | _, .emit h i, le, os, ts, ms => collect h le (i.castLE le :: os) ts ms
  | _, .test h i, le, os, ts, ms => collect h le os (i.castLE le :: ts) ms
  | k, .mark h b w, le, os, ts, ms => collect h le os ts ((k,b,w) :: ms)

omit [GateCodec Op] in
private theorem collect_eq {k : Nat} (h : History Op V k) (le : k ≤ n) (os ts : List (Fin n)) (ms : List Mark) :
    collect h le os ts ms =
      (h.outputs.map (Fin.castLE le) ++ os, h.tests.map (Fin.castLE le) ++ ts,
       ms.foldl visitMark h.scopes) := by
  induction h generalizing os ts ms <;>
    simp only [collect,outputs,tests,scopes, *, List.map_append,List.map_map,List.map_cons,
      List.map_nil,List.append_assoc,List.cons_append,List.nil_append,List.foldl_cons] <;> rfl

-- The gates made since the start, in order, and the number of wires at the start.
private def gates : {k : Nat} → History Op V k → List (Σ i, Gate Op i) → Nat × List (Σ i, Gate Op i)
  | k, .start _, gs => (k,gs)
  | _, .input (n := k) h _ _, gs => gates h (⟨k,.input⟩ :: gs)
  | _, .apply (n := k) h op args _, gs => gates h (⟨k,.apply op args⟩ :: gs)
  | _, .mark h _ _, gs | _, .test h _, gs | _, .emit h _, gs => gates h gs

omit [GateCodec Op] in
private theorem gates_eq (g : (i : Fin n) → Gate Op i.val) {k : Nat} (h : History Op V k) (le : k ≤ n)
    (gs : List (Σ i, Gate Op i)) (made : ∀ x ∈ gs, ∃ lt, g ⟨x.1,lt⟩ = x.2)
    (same : ∀ i : Fin k, g (i.castLE le) = h.gate i) :
    (∀ x ∈ (gates h gs).2, ∃ lt, g ⟨x.1,lt⟩ = x.2) ∧ ∀ i : Fin n, i.val < (gates h gs).1 → g i = .input := by
  induction h generalizing gs with
  | start x => exact ⟨made,fun i lt => same ⟨i.val,lt⟩⟩
  | mark h _ _ ih | test h _ ih | emit h _ ih => exact ih le gs made same
  | input h _ _ ih | apply h _ _ _ ih =>
    refine ih (Nat.le_of_succ_le le) _ ?_ fun i => ?_
    · intro x mem
      rcases List.mem_cons.mp mem with rfl | mem
      · exact ⟨le,(same (Fin.last _)).trans (by simp [History.gate,snoc])⟩
      · exact made x mem
    · exact (same i.castSucc).trans (by simp [History.gate,snoc])

/-- History.gate walks back through every later gate on each read. -/
private def lookup (g : (i : Fin n) → Gate Op i.val) (width : Nat) (made : Array (Σ i, Gate Op i)) (i : Fin n) : Gate Op i.val :=
  if i.val < width then .input else
    match made[i.val - width]? with
    | some ⟨j,x⟩ => if e : j = i.val then e ▸ x else g i
    | none => g i

-- Capture the table when building the circuit.
@[noinline] private def pack (h : History Op V n) (t : Nat × List (Σ i, Gate Op i)) (made : Array (Σ i, Gate Op i))
    (r : List (Fin n) × List (Fin n) × Stack) : CircuitDescription Op :=
  ⟨n,lookup h.gate t.1 made,r.1.length,r.1.get,.empty,r.2.1,r.2.2.1.done.reverse⟩

private def collected (h : History Op V n) : CircuitDescription Op :=
  let t := gates h []
  pack h t t.2.toArray (collect h (Nat.le_refl _) [] [] [])

omit [GateCodec Op] in
private theorem lookup_eq (h : History Op V n) : lookup h.gate (gates h []).1 (gates h []).2.toArray = h.gate := by
  obtain ⟨made,start⟩ := gates_eq h.gate h (Nat.le_refl _) [] (by simp) fun _ => rfl
  funext i
  unfold lookup
  split
  · next lt => exact (start i lt).symm
  · split
    · next j x e =>
      split
      · next eq =>
        obtain ⟨_,ok⟩ := made ⟨j,x⟩ (by simpa using Array.mem_of_getElem? e)
        cases i
        cases eq
        exact ok.symm
      · rfl
    · rfl

omit [GateCodec Op] in
private theorem collected_eq (h : History Op V n) : collected h = h.circuit := by
  unfold collected pack
  have e := collect_eq h (Nat.le_refl _) [] [] []
  have cast : Fin.castLE (Nat.le_refl n) = id := rfl
  simp [cast] at e
  dsimp only
  rw [lookup_eq,e]
  rfl

omit [GateCodec Op] in
private theorem collected_assigned (h : History Op V n) :
    (⟨collected h,h.value⟩ : Computation Op V) = h.assigned := by
  unfold assigned
  congr 1
  exact collected_eq h

end

-- Execution and unrolling return their state after each instruction. The
-- reference fold instead calls a continuation. Show agreement once, for
-- either interpretation, by supplying the rest of the fold at every step.
section
variable {D S R Z : Type} {view : S → Snapshot Op D} {observe : S → R → Option Z}

private def Agree (view : S → Snapshot Op D) (observe : S → R → Option Z)
    {α : Type} (p : StateT S Option α) (q : Fold Op D R α) : Prop :=
  ∀ k s, (p s).bind (fun (x,t) => observe t (k x (view t))) = observe s (q k (view s))

omit [GateCodec Op] in
private theorem Agree.pure {α : Type} (a : α) :
    Agree view observe (Pure.pure a) (Pure.pure a) := fun _ _ => rfl

omit [GateCodec Op] in
private theorem Agree.bind {α β : Type}
    {p : StateT S Option α} {q : Fold Op D R α}
    {f : α → StateT S Option β} {g : α → Fold Op D R β}
    (h : Agree view observe p q) (hf : ∀ a, Agree view observe (f a) (g a)) :
    Agree view observe (p >>= f) (q >>= g) := by
  intro k s
  change ((p s).bind (fun (x,t) => f x t)).bind _ = observe s (q (fun a => g a k) (view s))
  rw [← h]
  cases p s with
  | none => rfl
  | some v => exact hf v.1 k v.2

omit [GateCodec Op] in
private theorem Agree.scan {T X Y : Type} : {n : Nat} →
    (f : Fin n → (T ⊕ X → Nat) → StateT S Option (T ⊕ Y → Nat)) →
    (g : Fin n → (T ⊕ X → Nat) → Fold Op D R (T ⊕ Y → Nat)) →
    (∀ i x, Agree view observe (f i x) (g i x)) → ∀ x,
    Agree view observe (Dataflow.iterateM f x) (Dataflow.iterateM g x)
  | 0, _, _, _, _ => .pure _
  | _+1, _, _, h, _ => (h _ _).bind fun _ => (Agree.scan _ _ (fun i => h i.succ) _).bind fun _ => .pure _

omit [GateCodec Op] in
private theorem Agree.fold {X Y : Type}
    {step : ∀ {a}, Node Op a → (Fin a → Nat) → StateT S Option Nat}
    {step' : ∀ {a}, Node Op a → (Fin a → Nat) → Fold Op D R Nat}
    {note : ∀ {a K}, Binding a K → (Fin a → Nat) → StateT S Option (Thunk (K → Nat))}
    {branch : ∀ {B : Type}, Nat → (Unit → StateT S Option (B → Nat)) →
      (Unit → StateT S Option (B → Nat)) → StateT S Option (B → Nat)}
    {branch' : ∀ {B : Type}, Nat → (Unit → Fold Op D R (B → Nat)) →
      (Unit → Fold Op D R (B → Nat)) → Fold Op D R (B → Nat)}
    (hs : ∀ {a} (g : Node Op a) w, Agree view observe (step g w) (step' g w))
    (hn : ∀ {a K} (b : Binding a K) w, Agree view observe (note b w) (record b w))
    (hb : ∀ {B : Type} (i : Nat) {y n y' n'}, Agree view observe (y ()) (y' ()) →
      Agree view observe (n ()) (n' ()) →
      Agree view observe (branch (B := B) i y n) (branch' i y' n'))
    (p : Code Op X Y) (x : X → Nat) :
    Agree view observe (p.foldActions step note (fun _ => branch) x)
      (p.foldActions step' record (fun _ => branch') x) := by
  unfold Dataflow.Program.foldActions
  induction p with
  | prim op =>
    cases op with
    | action op => exact (hs op x).bind fun _ => .pure _
    | compute f => exact (hn f x).bind fun _ => .pure _
  | ret w => exact .pure _
  | «let» p args rest hp hr => exact (hp _).bind fun _ => hr _
  | branch b y n hy hno =>
    exact hb (y := fun _ => _) (n := fun _ => _) (y' := fun _ => _) (n' := fun _ => _) _ (hy x) (hno x)
  | scan n p hp => exact Agree.scan _ _ (fun _ => hp) x
  | annotate t p hp => exact hp x
end

namespace Replay
private abbrev Input (Op : Nat → Type) := Snapshot Op Unit × Word
private abbrev M (Op : Nat → Type) := StateT (Input Op) Option

private def step {a : Nat} (op : Node Op a) (w : Fin a → Nat) : M Op Nat :=
  fun (⟨n,h⟩, bits) =>
    match op with
    | .input .external => some (n, ⟨_,h.input .external ()⟩, bits)
    | .input _ => none
    | .gate g =>
      if ok : ∀ i, w i < n then some (n, ⟨_,h.apply g (fun i => ⟨_,ok i⟩) ()⟩, bits)
      else none
    | .output =>
      if ok : w 0 < n then some (w 0, ⟨_,h.emit ⟨w 0,ok⟩⟩, bits)
      else none

private def note {K : Type} {n : Nat} (binding : Binding n K) (w : Fin n → Nat) : M Op (Thunk (K → Nat)) :=
  match binding with
  | .record b => fun (s,bits) => some (Thunk.mk fun _ => Empty.elim, ⟨_,s.2.mark b ⟨_,w⟩⟩, bits)

private def branch {Y : Type} (i : Nat) (yes no : Unit → M Op (Y → Nat)) : M Op (Y → Nat) :=
  fun (⟨n,h⟩,bits) => do
    let b :: rest := bits | none
    if ok : i < n then
      (if b then yes () else no ()) (⟨_,h.test ⟨_,ok⟩⟩,rest)
    else none

private def finish (s : Input Op) (r : Unroll.Result Op) := r s.2

omit [GateCodec Op] in
private theorem step_agree {a : Nat} (op : Node Op a) (w : Fin a → Nat) :
    Agree Prod.fst finish (step op w) (Unroll.step op w) := by
  rintro k ⟨⟨n,h⟩,bits⟩
  cases op with
  | input s => cases s <;> rfl
  | gate | output => simp only [step,Unroll.step]; split <;> rfl

omit [GateCodec Op] in
private theorem note_agree {K : Type} {n : Nat} (b : Binding n K) (w : Fin n → Nat) :
    Agree Prod.fst finish (note b w : M Op _) (record b w) := by
  cases b
  intro k c
  rfl

omit [GateCodec Op] in
private theorem branch_agree {Y : Type} (i : Nat) {y n : Unit → M Op (Y → Nat)}
    {y' n' : Unit → Unroll.M Op (Y → Nat)}
    (hy : Agree Prod.fst finish (y ()) (y' ())) (hn : Agree Prod.fst finish (n ()) (n' ())) :
    Agree Prod.fst finish (branch i y n) (Unroll.branch i y' n') := by
  rintro k ⟨⟨m,h⟩,bits⟩
  cases bits with
  | nil => rfl
  | cons b bs =>
    by_cases lt : i < m
    · cases b
      · simpa [branch,Unroll.branch,finish,lt] using hn k (⟨_,h.test ⟨i,lt⟩⟩,bs)
      · simpa [branch,Unroll.branch,finish,lt] using hy k (⟨_,h.test ⟨i,lt⟩⟩,bs)
    · simp [branch,Unroll.branch,finish,lt]

end Replay

private def read (p : Program Op I O) (ports : List O.Pos) : Unroll.Result Op :=
  fun bits => (traverse (m := Replay.M Op) Replay.step Replay.note Replay.branch p ports Fin.val
    (⟨_,.start (fun _ : Fin I.width => (.constant,()))⟩,bits)).bind
    fun (_, h, rest) => some (collected h.2,rest)

private theorem read_eq (p : Program Op I O) (ports : List O.Pos) :
    read p ports = Unroll.read (p.close ports) := by
  funext bits
  unfold read
  rw [traverse_eq]
  simp only [collected_eq]
  exact Agree.fold Replay.step_agree Replay.note_agree Replay.branch_agree
    (p.close ports) Fin.val (fun _ h a => some (h.2.circuit,a))
    (⟨_,.start (fun _ : Fin I.width => (.constant,()))⟩,bits)

/-- Recover the selected circuit and the partial assignment on tested wires. -/
def unroll (p : Program Op I O) (ports : List O.Pos) (advice : Word) :
    Option (Σ d : CircuitDescription Op, d.PartialTrace) := do
  let (c, []) ← read p ports advice | none
  return ⟨c, ← Unroll.assign c.tests advice⟩

theorem unroll_eq (p : Program Op I O) (ports : List O.Pos) (a : Word) :
    p.unroll ports a = (p.close ports).unroll a := by
  unfold unroll
  rw [read_eq]
  simp only [Verity.Program.unroll,Unroll.path]
  cases Unroll.read (p.close ports) a with
  | none => rfl
  | some v =>
    rcases v with ⟨c,s⟩
    cases s with
    | cons => rfl
    | nil => simp

variable {D : Type} [BooleanValue D] (interpret : ∀ {n}, Op n → (Fin n → D) → D)

namespace Cached

/-- Inputs stay a function, since an interface may have billions of wires. -/
private def look {w n : Nat} (inputs : Fin w → D) (values : Array D) (size : w + values.size = n) (i : Fin n) : D :=
  if h : i.val < w then inputs ⟨i.val,h⟩ else values[i.val - w]

/-- A history beside an array of the values made since it started.
    History.value walks back through every later gate on each read. -/
private structure Table (Op : Nat → Type) (D : Type) where
  now : Verity.Program.Snapshot Op D
  width : Nat
  inputs : Fin width → D
  values : Array D
  size_eq : width + values.size = now.1
  value_eq : ∀ i, look inputs values size_eq i = now.2.value i

private def Table.read (c : Table Op D) (i : Fin c.now.1) : D := look c.inputs c.values c.size_eq i

omit [GateCodec Op] [BooleanValue D] in
private theorem Table.read_eq (c : Table Op D) : c.read = c.now.2.value := funext c.value_eq

omit [BooleanValue D] in
private theorem constant {n : Nat} {i j : Fin n} (e : i = j) (v : D) : v = Eq.rec (motive := fun _ _ => D) v e := by
  cases e
  rfl

private def Table.apply {a : Nat} (c : Table Op D) (g : Op a) (args : Fin a → Fin c.now.1) (v : D) : Table Op D where
  now := ⟨_,c.now.2.apply g args v⟩
  width := c.width
  inputs := c.inputs
  values := c.values.push v
  size_eq := by have := c.size_eq; simp only [Array.size_push]; omega
  value_eq i := by
    have h := c.size_eq
    simp only [History.value,snoc,look,Array.getElem_push]
    by_cases hi : i.val < c.now.1
    · rw [dite_eq_left (c := i.val < c.now.1) hi, ← c.value_eq ⟨i.val,hi⟩]
      simp only [look]
      split
      · rfl
      · rw [dite_eq_left (by omega)]
    · rw [dite_eq_right (by omega), dite_eq_right (by omega), dite_eq_right hi]
      exact constant _ v

/-- The same values after an event that makes no wire. -/
private def Table.keep (c : Table Op D) (h : History Op D c.now.1) (e : h.value = c.now.2.value) : Table Op D where
  now := ⟨_,h⟩
  width := c.width
  inputs := c.inputs
  values := c.values
  size_eq := c.size_eq
  value_eq i := by rw [e]; exact c.value_eq i

private abbrev Result (Op : Nat → Type) (D : Type) := Option (Computation Op D)

private abbrev M (Op : Nat → Type) (D : Type) := StateT (Table Op D) Option

private def finish (_ : Table Op D) (q : State Op D) : Result Op D :=
  (q.feed []).map fun h => h.2.assigned

private def step {a : Nat} (op : Node Op a) (w : Fin a → Nat) : M Op D Nat :=
  fun c =>
    match op with
    | .input _ => none
    | .gate g =>
      if ok : ∀ i, w i < c.now.1 then
        let src := fun i => (⟨w i,ok i⟩ : Fin c.now.1)
        let v := interpret g (c.read ∘ src)
        some (c.now.1, c.apply g src v)
      else none
    | .output =>
      if ok : w 0 < c.now.1 then some (w 0, c.keep (c.now.2.emit ⟨w 0,ok⟩) rfl) else none

private def note {K : Type} {n : Nat} (binding : Binding n K) (w : Fin n → Nat) : M Op D (Thunk (K → Nat)) :=
  match binding with
  | .record b => fun c => some (Thunk.mk fun _ => Empty.elim, c.keep (c.now.2.mark b ⟨_,w⟩) rfl)

private def branch {Y : Type} (i : Nat) (yes no : Unit → M Op D (Y → Nat)) : M Op D (Y → Nat) :=
  fun c =>
    if ok : i < c.now.1 then
      match BooleanValue.read? (c.read ⟨i,ok⟩) with
      | some b => (if b then yes () else no ()) (c.keep (c.now.2.test ⟨i,ok⟩) rfl)
      | none => none
    else none

omit [GateCodec Op] [BooleanValue D] in
private theorem step_agree {a : Nat} (op : Node Op a) (w : Fin a → Nat) :
    Agree Table.now finish (step interpret op w) (perform interpret op w) := by
  intro k c
  cases op with
  | input s => cases s <;> rfl
  | gate g =>
    simp only [step,perform]
    split
    · rw [c.read_eq]; rfl
    · rfl
  | output =>
    simp only [step,perform]
    split
    · rfl
    · rfl

omit [GateCodec Op] [BooleanValue D] in
private theorem note_agree {K : Type} {n : Nat} (b : Binding n K) (w : Fin n → Nat) :
    Agree Table.now finish (note b w : M Op D _) (record b w) := by
  intro k c
  cases b
  rfl

omit [GateCodec Op] in
private theorem branch_agree {Y : Type} (i : Nat) {y n : Unit → M Op D (Y → Nat)} {y' n' : Unit → Build Op D (Y → Nat)}
    (hy : Agree Table.now finish (y ()) (y' ())) (hn : Agree Table.now finish (n ()) (n' ())) : Agree Table.now finish (branch i y n) (recordBranch i y' n') := by
  intro k c
  simp only [branch,recordBranch]
  split
  · rename_i ok
    rw [c.read_eq]
    cases BooleanValue.read? (c.now.2.value ⟨i,ok⟩) with
    | none => rfl
    | some b =>
      cases b
      · exact hn k _
      · exact hy k _
  · rfl

end Cached

/-- Execute using the structured input coordinates. Repeated output
    positions reuse their wire. An empty list records calls alone. -/
def execute (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) : Option (Computation Op D) :=
  let inputs := x ∘ I.order.name
  (traverse (m := Cached.M Op D) (Cached.step interpret) Cached.note Cached.branch p ports Fin.val
    ⟨⟨_,.start fun i => (.constant,inputs i)⟩,_,inputs,#[],rfl,fun i => by simp [Cached.look,History.value]⟩).bind
    fun (_, c) => some ⟨collected c.now.2,c.read⟩

theorem execute_eq (p : Program Op I O) (ports : List O.Pos) (x : I.Pos → D) :
    p.execute interpret ports x = (p.close ports).execute interpret (x ∘ I.order.name) := by
  unfold execute
  rw [traverse_eq]
  let inputs := x ∘ I.order.name
  let init : Cached.Table Op D :=
    ⟨⟨_,.start fun i => (.constant,inputs i)⟩,_,inputs,#[],rfl,fun i => by simp [Cached.look,History.value]⟩
  have e := Agree.fold (Cached.step_agree interpret) Cached.note_agree Cached.branch_agree
    (p.close ports) Fin.val (fun _ => .done) init
  refine Eq.trans ?_ e
  simp only [Cached.Table.read_eq, collected_assigned]
  rfl

end Verity.Circuit.Program
