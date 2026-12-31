module

public import evidence.serving.Serve
public import evidence.serving.Decode

/-! Core's `execute` and `unroll` on the serving program, with a table of registers at each step.
    Without it a read walks back through every wire map since the run began.
    `fastExecute_eq` and `fastUnroll_eq` say the results are Core's. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
universe w
open Dataflow Build
variable {c : Config}

def Reg.all (c : Config) : Array (Reg c) :=
  let Q := List.finRange (c.q+1); let L := List.finRange (c.l+1); let N := List.finRange (c.n+1)
  let globals : List Global := [.free, .budget, .running, .stopA, .stopB, .preempted, .freed, .left, .zero, .one, .chunk,
    .need, .short, .reached, .t, .u, .word, .x, .acc, .count, .who, .index, .found, .skip, .hold]
  let fields : List Field := [.seen, .run, .done, .proc, .computed, .known, .limit, .held, .arrival, .todo, .slotted, .old, .stop]
  (globals.map Reg.g ++ Q.flatMap (fun q => fields.map (Reg.r q)) ++ Q.map Reg.full ++ Q.map Reg.holder ++ L.map Reg.cur ++
    Q.flatMap (fun q => L.map (Reg.tok q)) ++ Q.flatMap (fun q => N.flatMap fun n => L.map (Reg.kv q n))).toArray

/-- Where `all` puts a register. Nothing depends on this being right except speed. -/
def Reg.index : Reg c → Nat
  | Reg.g a => a.ctorIdx
  | Reg.r q f => 25 + 13*q + f.ctorIdx
  | .full q => 25 + 13*(c.q+1) + q
  | .holder q => 25 + 14*(c.q+1) + q
  | .cur p => 25 + 15*(c.q+1) + p
  | .tok q p => 25 + 15*(c.q+1) + (c.l+1) + q*(c.l+1) + p
  | .kv q n p => 25 + 15*(c.q+1) + (c.l+1) + (c.q+1)*(c.l+1) + (q*(c.n+1) + n)*(c.l+1) + p

/-- Evaluate f at every register once. Fall back to f for a register that is not where expected. -/
def lookIn {α : Type} (f : Reg c → α) (t : Array (Reg c × α)) (r : Reg c) : α :=
  let i := r.index
  if h : i < t.size then if t[i].1 = r then t[i].2 else f r else f r

@[noinline] def table {α : Type} (f : Reg c → α) : Array (Reg c × α) := (Reg.all c).map fun r => (r, f r)

theorem lookIn_table {α : Type} (f : Reg c → α) : lookIn f (table f) = f := by
  funext r
  unfold lookIn table
  dsimp only
  by_cases h : r.index < ((Reg.all c).map fun r => (r, f r)).size
  · rw [dite_eq_left h]
    by_cases e : ((Reg.all c).map fun r => (r, f r))[r.index].1 = r
    · rw [ite_eq_left e]
      rw [Array.getElem_map] at e ⊢
      exact congrArg f e
    · rw [ite_eq_right e]
  · rw [dite_eq_right h]

/-- Take the table as an argument, so that it is built once and not on every read. -/
@[noinline] def withTable {α : Type} {β : Type w} (f : Reg c → α) (t : Array (Reg c × α)) (k : (Reg c → α) → β) : β := k (lookIn f t)

def body (c : Config) : Code Op String (Reg c ⊕ Fin (c.q+1)) (Reg c) :=
  Build.step.rewire fun | .r q .arrival => .inr q | r => .inl r

section
variable {m : Type → Type w} [Monad m] {V : Type}
  (gate : ∀ {X Y}, Instruction Op GatesOnly X Y → (X → V) → m (Y → V))
  (choose : ∀ {O : Type}, (Unit → List (Dataflow.Program.Operation (Instruction Op GatesOnly))) → V → (Unit → m (O → V)) → (Unit → m (O → V)) → m (O → V))

/-- `serve`, evaluated with a table at the start of each step. The rest is what `runWith` does. -/
def serveWith (c : Config) (x : Input c → V) : m (Fin (c.q+1) × Fin (c.l+1) → V) := do
  let one : Code Op String (Reg c ⊕ Fin (c.q+1)) (Reg c ⊕ Empty) := (body c).seq <| .ret (Sum.elim id Empty.elim)
  let y ← start.runWith gate choose (x ∘ id)
  let env := Sum.elim x y ∘ (Sum.elim (fun r => .inr (.inr r)) fun (t,q) => .inr (.inl (.arrived t q)))
  let z ← (do
    let s ← iterateM (n := c.steps) (fun _ x => 
      withTable (fun r => x (.inl r)) (table fun r => x (.inl r)) fun f =>
        one.runWith gate choose (Sum.elim f fun q => x (.inr q))) (env ∘ id)
    let w ← pure ((Sum.elim env s ∘ Sum.inr) ∘ Sum.inl)
    pure (Sum.elim (Sum.elim env s) w ∘ Sum.inr))
  pure (Sum.elim (Sum.elim x y) z ∘ fun (q,p) => .inr (.tok q p))

theorem serveWith_eq (c : Config) (x : Input c → V) :
    serveWith gate choose c x = (serve c).runWith gate choose x := by
  have e (x : Reg c ⊕ Fin (c.q+1) → V) :
      (Sum.elim (fun r => x (.inl r)) fun q => x (.inr q)) = x := by
    funext i; cases i <;> rfl
  simp only [serveWith, withTable, lookIn_table, e]
  rfl
end

section
variable {A : Nat → Type} {Tag I O V : Type} {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, Program.Node A n → (Fin n → V) → m V)
  (compute : ∀ {n K}, Program.Binding n K → (Fin n → V) → m (Thunk (K → V)))
  (branch : ∀ {k : Type}, V → (Unit → m (k → V)) → (Unit → m (k → V)) → m (k → V))

def viaLift : ∀ {X Y}, Instruction A GatesOnly X Y → (X → V) → m (Y → V)
  | _, _, .action op, x => do
    let v ← perform (.gate op) x
    pure fun _ => v
  | _, _, .compute f, _ => nomatch f

/-- Dropping annotations and closing the gate set does not change a traversal. -/
theorem runWith_lift (p : Code A Tag I O) (x : I → V) :
    ((p.filterMapAnnotations fun _ => (none : Option Empty)).expand lift).runWith
      (Dataflow.Program.dispatch perform compute) (fun _ => branch) x =
    p.runWith (viaLift perform) (fun _ => branch) x := by
  induction p with
  | prim g => cases g with
    | action op => rfl
    | compute f => exact nomatch f
  | ret out => rfl
  | «let» p args rest ihp ihr =>
    simp only [Dataflow.Program.filterMapAnnotations, Dataflow.Program.expand, Dataflow.Program.runWith, ihp, ihr]
  | branch b y n ihy ihn =>
    simp only [Dataflow.Program.filterMapAnnotations, Dataflow.Program.expand, Dataflow.Program.runWith, ihy, ihn]
  | scan n p ih =>
    simp only [Dataflow.Program.filterMapAnnotations, Dataflow.Program.expand, Dataflow.Program.runWith]
    congr 1; funext _ y; exact ih y
  | annotate t p ih =>
    simp only [Dataflow.Program.filterMapAnnotations, Dataflow.Program.runWith, ih]

end

section
variable {V : Type} {m : Type → Type w} [Monad m]
  (perform : ∀ {n}, Program.Node Op n → (Fin n → V) → m V)
  (compute : ∀ {n K}, Program.Binding n K → (Fin n → V) → m (Thunk (K → V)))
  (branch : ∀ {k : Type}, V → (Unit → m (k → V)) → (Unit → m (k → V)) → m (k → V))

def fastFold (c : Config) (x : Fin (Numbering.size (Input c)) → V) : m (Fin 0 → V) := do
  let y ← serveWith (viaLift perform) (fun _ => branch) c (x ∘ Numbering.index)
  ((emit (A := Op) (List.ofFn (Numbering.name (O := Fin (c.q+1) × Fin (c.l+1))))).rewire Sum.inr).runWith
    (Dataflow.Program.dispatch perform compute) (fun _ => branch) (Sum.elim x y)

theorem fastFold_eq (c : Config) (x : Fin (Numbering.size (Input c)) → V) :
    fastFold perform compute branch c x = (served c).foldActions perform compute (fun _ => branch) x := by
  simp only [fastFold, serveWith_eq, ← runWith_lift perform compute branch]
  rfl
end

section
open Verity.Program
variable {V σ : Type} [BooleanValue V]

def fastExecute (eval : ∀ {k}, Op k → (Fin k → V) → V) (c : Config) (x : Fin (Numbering.size (Input c)) → V) :
    Option (Computation Op V) :=
  ((fastFold (perform eval) record recordBranch c Fin.val (fun _ => State.done)
    ⟨_, .start fun i => (.constant, x i)⟩).feed []).map fun h => h.2.assigned

theorem fastExecute_eq (eval : ∀ {k}, Op k → (Fin k → V) → V) (c : Config) (x : Fin (Numbering.size (Input c)) → V) :
    fastExecute eval c x = execute eval (served c) x := by
  simp only [fastExecute, fastFold_eq]; rfl

def fastUnroll (c : Config) (a : Word) : Option (Σ d : CircuitDescription Op, d.PartialTrace) :=
  let path := match fastFold (m := Unroll.M Op) Unroll.step record Unroll.branch c Fin.val
      (fun _ h a => some (h.2.circuit, a)) ⟨_, .start fun _ : Fin (Numbering.size (Input c)) => (.constant, ())⟩ a with
    | some (d, []) => some d
    | _ => none
  path.bind fun d => (Unroll.assign d.tests a).bind fun f => some ⟨d, f⟩

theorem fastUnroll_eq (c : Config) (a : Word) : fastUnroll c a = Program.unroll (served c) a := by
  simp only [fastUnroll, fastFold_eq, Program.unroll, Unroll.path, Unroll.read]
  generalize Dataflow.Program.foldActions (m := Unroll.M Op) _ _ _ (served c) _ _ _ _ = r
  rcases r with _ | ⟨d, _ | _⟩ <;> rfl

def fastWalk (known : ∀ {k}, Op k → (Fin k → Option V) → Option V) (next : Source Op V σ) (c : Config)
    (pub : Fin (Numbering.size (Input c)) → Option V) (s : σ) : Option (Word × σ) :=
  Seen.word (fastFold (walkGate known) walkRecord (walkBranch next) c Fin.val (Seen.start pub, s))

theorem fastWalk_eq (known : ∀ {k}, Op k → (Fin k → Option V) → Option V) (next : Source Op V σ) (c : Config)
    (pub : Fin (Numbering.size (Input c)) → Option V) (s : σ) :
    fastWalk known next c pub s = walk known next (served c) pub s := by
  simp only [fastWalk, fastFold_eq]; rfl
end
end Verity.Serving
