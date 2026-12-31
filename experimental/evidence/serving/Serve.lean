module

public import evidence.serving.Close

/-! vLLM's scheduling loop as one program, fixed before any request arrives.

    Follows `Scheduler.schedule` at d9105ea8: first-come first-served, chunked prefill, a token
    budget, a cap on running requests, a pool of KV blocks, preemption by recomputation,
    admission only when the full sequence fits, and stops on EOS or length. Rows then run in
    the model runner's order, which the program derives from its own schedule.
    Not expressed here: prefix caching, asynchronous scheduling, speculation, priorities. -/
@[expose] public section
set_option autoImplicit false
namespace Verity.Serving
open Dataflow Dataflow.Program

structure Config where
  /-- One less than the number of request slots. -/
  q : Nat
  /-- One less than the number of positions per request. -/
  l : Nat
  /-- One less than the number of layers. -/
  n : Nat
  steps : Nat
  budget : Nat
  maxRunning : Nat
  blocks : Nat
  blockSize : Nat
  /-- The longest prefill chunk. Zero means unlimited. -/
  threshold : Nat

/-- Bits needed for a count of at most l+1. -/
def Config.width (c : Config) : Nat := Nat.log2 (c.l + 1) + 1

/-- Word-level gates. The model's kernels are opaque. Expanding them is a separate question. -/
inductive Op : Nat → Type where
  | flag (b : Bool) : Op 0
  | const (k : Nat) : Op 0
  | and : Op 2
  | add : Op 2 | sub : Op 2 | min : Op 2 | lt : Op 2 | eq : Op 2
  | ceilDiv (k : Nat) : Op 1
  | bit (j : Nat) : Op 1
  | eos : Op 1
  | embed : Op 1 | kv : Op 2 | attn0 : Op 1 | attn : Op 3 | mlp : Op 2 | sample : Op 1
  deriving DecidableEq, Repr

def Op.control {n : Nat} : Op n → Bool
  | .eos | .embed | .kv | .attn0 | .attn | .mlp | .sample => false
  | _ => true

inductive Global where
  | free | budget | running | stopA | stopB | preempted | freed | left
  | zero | one | chunk | need | short | reached | t | u | word | x | acc | count | who | index | found | skip | hold
  deriving DecidableEq, Repr

inductive Field where
  | seen | run | done | proc | computed | known | limit | held | arrival | todo | slotted | old
  deriving DecidableEq, Repr

/-- Named wires carried through the loop. Head request and head slot have index zero. -/
inductive Reg (c : Config) where
  | g (r : Global)
  | r (q : Fin (c.q+1)) (f : Field)
  | tok (q : Fin (c.q+1)) (p : Fin (c.l+1))
  | kv (q : Fin (c.q+1)) (n : Fin (c.n+1)) (p : Fin (c.l+1))
  | cur (p : Fin (c.l+1))
  /-- A row of the runner's batch: whether it is full, and which request holds it. -/
  | full (j : Fin (c.q+1))
  | holder (j : Fin (c.q+1))
  deriving DecidableEq

variable {c : Config}
abbrev Proc (c : Config) := Code Op String (Reg c) (Reg c)

namespace Build
def skip : Proc c := .ret id
def wire (f : Reg c → Reg c) : Proc c := .ret f
def set (w : Reg c) {n : Nat} (op : Op n) (args : Fin n → Reg c) : Proc c :=
  .let (.prim (.action op)) args (.ret fun s => if s = w then .inr () else .inl s)
def copy (w s : Reg c) : Proc c := .ret fun r => if r = w then s else r
def ite (b : Reg c) (p q : Proc c) : Proc c := .branch b p q
def when (b : Reg c) (p : Proc c) : Proc c := ite b p skip
def unlessSet (b : Reg c) (p : Proc c) : Proc c := ite b skip p
def seqs : List (Proc c) → Proc c
  | [] => skip
  | [p] => p
  | p :: ps => p ≫ seqs ps
def loop (n : Nat) (p : Proc c) : Proc c :=
  (Program.fold n (p.rewire Sum.inl)).rewire (Sum.elim id (Empty.elim ∘ Prod.snd))
def named (s : String) (p : Proc c) : Proc c := .annotate s p

def two (a b : Reg c) : Fin 2 → Reg c := fun i => if i = 0 then a else b
def G (r : Global) : Reg c := .g r
def H (f : Field) : Reg c := .r 0 f
def const (w : Reg c) (k : Nat) : Proc c := set w (.const k) Fin.elim0
def bin (w : Reg c) (op : Op 2) (a b : Reg c) : Proc c := set w op (two a b)
def un (w : Reg c) (op : Op 1) (a : Reg c) : Proc c := set w op fun _ => a

/-- Turn an unknown bit into a constant on each arm. This is the only place a decision enters. -/
def learn (w : Reg c) : Proc c := ite w (set w (.flag true) Fin.elim0) (set w (.flag false) Fin.elim0)

/-- Learn a word from its bits, most significant first. -/
def learnWord (w : Reg c) : Nat → Proc c
  | 0 => copy w (G .word)
  | j+1 => seqs [un (G .t) (.bit j) w,
      when (G .t) (seqs [const (G .u) (2^j), bin (G .word) .add (G .word) (G .u)]), learnWord w j]

/-- Run p exactly n times for a word n of j bits. Uses j tests. -/
def times (n : Reg c) (p : Proc c) : Nat → Proc c
  | 0 => skip
  | j+1 => seqs [un (G .t) (.bit j) n, when (G .t) (loop (2^j) p), times n p j]

def rotate {n : Nat} (k : Nat) (i : Fin (n+1)) : Fin (n+1) :=
  ⟨(i.val + k) % (n+1), Nat.mod_lt _ (Nat.succ_pos _)⟩
/-- Bring request k to the head. This moves no values. -/
def turn (k : Nat) : Proc c := wire fun
  | .r q f => .r (rotate k q) f
  | .tok q p => .tok (rotate k q) p
  | .kv q n p => .kv (rotate k q) n p
  | r => r
/-- Visit every request in order, then restore the order. -/
def requests (p : Proc c) : Proc c := loop (c.q+1) (p ≫ turn 1)
def turnRow (k : Nat) : Proc c := wire fun
  | .full j => .full (rotate k j)
  | .holder j => .holder (rotate k j)
  | r => r
def turnToken (k : Nat) : Proc c := wire fun
  | .tok q p => if q = 0 then .tok q (rotate k p) else .tok q p
  | r => r

/-- Attention over the cached positions, newest first. -/
def attend : Proc c := named "attention" <| seqs [
  wire fun | .cur p => .kv 0 0 p | r => r,
  un (G .acc) .attn0 (G .x),
  times (G .count) (seqs [
    set (G .acc) .attn (fun i => if i = 0 then G .acc else if i = 1 then G .x else .cur 0),
    wire fun | .cur p => .cur (rotate 1 p) | r => r]) c.width]

/-- One position of the head request through every layer. -/
def token : Proc c := named "token" <| seqs [
  un (G .x) .embed (.tok 0 0),
  bin (G .count) .add (H .computed) (G .one),
  loop (c.n+1) (named "layer" <| seqs [
    bin (G .u) .kv (G .x) (H .computed),
    -- The newest entry goes to slot zero.
    wire fun | .kv q n p => if q = 0 ∧ n = 0 then (if p = 0 then G .u else .kv q n (rotate c.l p)) else .kv q n p
             | r => r,
    attend,
    bin (G .x) .mlp (G .acc) (G .x),
    wire fun | .kv q n p => if q = 0 then .kv q (rotate 1 n) p else .kv q n p | r => r]),
  copy (H .computed) (G .count),
  turnToken 1]

/-- Compute the granted chunk, then sample if it reaches the last known token. -/
def compute : Proc c := named "row" <| seqs [
  times (H .todo) token c.width,
  bin (G .reached) .eq (H .computed) (H .known),
  when (G .reached) (seqs [
    un (.tok 0 0) .sample (G .x),
    bin (H .known) .add (H .known) (G .one),
    un (G .t) .eos (.tok 0 0),
    learn (G .t),
    bin (G .u) .eq (H .known) (H .limit),
    bin (G .t) .add (G .t) (G .u),
    bin (G .t) .lt (G .zero) (G .t),
    when (G .t) (seqs [
      copy (H .done) (G .one), copy (H .run) (G .zero),
      bin (G .freed) .add (G .freed) (H .held), copy (H .held) (G .zero),
      bin (G .left) .add (G .left) (G .one)])])]

/-- Bring the request in the head row to the head, run p, then restore the order. -/
def withHolder (p : Proc c) : Proc c :=
  let j := Nat.log2 c.q + 1
  seqs [copy (G .who) (.holder 0), times (G .who) (turn 1) j, p, times (G .who) (turn c.q) j]
def rows (p : Proc c) : Proc c := loop (c.q+1) (p ≫ turnRow 1)

/-- Put the head request in the lowest free row. -/
def seat : Proc c := seqs [
  copy (G .found) (G .zero),
  rows (unlessSet (G .found) (unlessSet (.full 0) (seqs [
    copy (.full 0) (G .one), copy (.holder 0) (G .index), copy (G .found) (G .one)]))),
  copy (H .slotted) (G .one), copy (H .old) (G .one)]

def seatIf (p : Proc c → Proc c) : Proc c := seqs [
  copy (G .index) (G .zero),
  requests (seqs [when (H .proc) (unlessSet (H .slotted) (p seat)), bin (G .index) .add (G .index) (G .one)])]

/-- The head row is free. Fill it with the last full row after it, if any.
    `index` counts the rows before it, which the backward scan meets first. -/
def fill : Proc c := seqs [
  copy (G .found) (G .zero), copy (G .skip) (G .index),
  loop c.q (seqs [turnRow c.q, bin (G .u) .lt (G .zero) (G .skip),
    ite (G .u) (bin (G .skip) .sub (G .skip) (G .one)) <|
    unlessSet (G .found) <| when (.full 0) <| seqs [
      copy (G .hold) (.holder 0), copy (.full 0) (G .zero), copy (G .found) (G .one)]]),
  turnRow c.q,
  when (G .found) (seqs [copy (.holder 0) (G .hold), copy (.full 0) (G .one)])]

/-- The model runner's row order, from `GPUModelRunner._update_states` and `InputBatch.condense`.
    Drop requests that are not scheduled. Seat new requests, then returning ones. Close the gaps. -/
def place : Proc c := named "place" <| seqs [
  rows (when (.full 0) (withHolder (unlessSet (H .proc) (seqs [
    copy (.full 0) (G .zero), copy (H .slotted) (G .zero)])))),
  seatIf (unlessSet (H .old)), seatIf id,
  copy (G .index) (G .zero),
  rows (seqs [unlessSet (.full 0) fill, bin (G .index) .add (G .index) (G .one)])]

/-- Drop the head request's KV and return it to the queue. Its tokens stay. -/
def preempt : Proc c := named "preempt" <| seqs [
  bin (G .free) .add (G .free) (H .held), copy (H .held) (G .zero),
  times (H .computed) (turnToken c.l) c.width, copy (H .computed) (G .zero),
  copy (H .run) (G .zero), bin (G .running) .sub (G .running) (G .one), copy (G .preempted) (G .one),
  bin (G .short) .lt (G .free) (G .need)]

def grant : Proc c := seqs [
  bin (G .free) .sub (G .free) (G .need), bin (H .held) .add (H .held) (G .need),
  bin (G .budget) .sub (G .budget) (G .chunk), copy (H .proc) (G .one), copy (H .todo) (G .chunk)]

/-- min(known - computed, budget, threshold), and the blocks it needs. -/
def plan : Proc c := seqs [
  bin (G .chunk) .sub (H .known) (H .computed),
  bin (G .chunk) .min (G .chunk) (G .budget),
  if c.threshold = 0 then skip else seqs [const (G .u) c.threshold, bin (G .chunk) .min (G .chunk) (G .u)],
  bin (G .need) .add (H .computed) (G .chunk),
  un (G .need) (.ceilDiv c.blockSize) (G .need),
  bin (G .need) .sub (G .need) (H .held),
  bin (G .short) .lt (G .free) (G .need)]

def continueRunning : Proc c := named "running" <| requests <|
  when (H .run) <| unlessSet (G .stopA) <| bin (G .u) .lt (G .zero) (G .budget) ≫ when (G .u) (seqs [
    plan,
    -- Preempt the last running request until this one fits.
    when (G .short) (seqs [
      loop c.q (turn c.q ≫ when (G .short) (when (H .run) (unlessSet (H .proc) preempt))),
      turn c.q,
      when (G .short) (preempt ≫ copy (G .stopA) (G .one) ≫ copy (G .short) (G .one))]),
    unlessSet (G .short) grant])

def admitWaiting : Proc c := named "waiting" <| unlessSet (G .preempted) <| requests <|
  when (H .seen) <| unlessSet (H .done) <| unlessSet (H .run) <| unlessSet (G .stopB) <| seqs [
    const (G .u) c.maxRunning,
    bin (G .t) .lt (G .running) (G .u),
    bin (G .u) .lt (G .zero) (G .budget),
    bin (G .t) .and (G .t) (G .u),
    un (G .u) (.ceilDiv c.blockSize) (H .known),
    bin (G .short) .lt (G .free) (G .u),
    ite (G .t)
      (ite (G .short) (copy (G .stopB) (G .one)) (seqs [
        copy (H .run) (G .one), bin (G .running) .add (G .running) (G .one), plan, grant]))
      (copy (G .stopB) (G .one))]

/-- Requests become visible between steps. Their lengths are learned on arrival. -/
def arrivals : Proc c := named "arrivals" <| requests <| unlessSet (H .seen) <| seqs [
  learn (H .arrival), copy (H .seen) (H .arrival),
  when (H .seen) (seqs [
    copy (G .word) (G .zero), learnWord (H .known) c.width,
    copy (G .word) (G .zero), learnWord (H .limit) c.width])]

def step : Proc c := named "step" <| seqs [
  const (G .budget) c.budget,
  wire fun | .g .stopA | .g .stopB | .g .preempted | .g .freed | .g .left => .g .zero
           | .r _ .proc => .g .zero | r => r,
  arrivals, continueRunning, admitWaiting, place, rows (when (.full 0) (withHolder compute)),
  bin (G .free) .add (G .free) (G .freed), bin (G .running) .sub (G .running) (G .left)]
end Build
open Build

/-- What the outside world supplies: prompts and lengths, and who has arrived by each step. -/
inductive Input (c : Config) where
  | prompt (q : Fin (c.q+1)) (p : Fin (c.l+1))
  | length (q : Fin (c.q+1))
  | limit (q : Fin (c.q+1))
  | arrived (t : Fin c.steps) (q : Fin (c.q+1))
  deriving DecidableEq

def start : Code Op String (Input c) (Input c ⊕ Reg c) :=
  .let (.prim (.action (.flag false))) Fin.elim0 <|
  .let (.prim (.action (.flag true))) Fin.elim0 <|
  .let (.prim (.action (.const c.blocks))) Fin.elim0 <|
  .ret fun
    | .inl i => .inl (.inl (.inl i))
    | .inr (.g .one) => .inl (.inr ())
    | .inr (.g .free) => .inr ()
    | .inr (.tok q p) => .inl (.inl (.inl (.prompt q p)))
    | .inr (.r q .known) => .inl (.inl (.inl (.length q)))
    | .inr (.r q .limit) => .inl (.inl (.inl (.limit q)))
    | .inr _ => .inl (.inl (.inr ()))

/-- Serve every request that fits in the given number of steps. Return the token rings. -/
def serve (c : Config) : Code Op String (Input c) (Fin (c.q+1) × Fin (c.l+1)) :=
  let body : Code Op String (Reg c ⊕ Fin (c.q+1)) (Reg c) :=
    step.rewire fun | .r q .arrival => .inr q | r => .inl r
  .let start id <|
  .let (Program.fold c.steps body) (Sum.elim (fun r => .inr (.inr r)) fun (t,q) => .inr (.inl (.arrived t q))) <|
  .ret fun (q,p) => .inr (.tok q p)

/-- Port order, by way of a standard bundle. -/
abbrev Ports (c : Config) :=
  (Fin (c.q+1) × Fin (c.l+1)) ⊕ Fin (c.q+1) ⊕ Fin (c.q+1) ⊕ (Fin c.steps × Fin (c.q+1))
def Input.port : Input c → Ports c
  | .prompt q p => .inl (q, p)
  | .length q => .inr (.inl q)
  | .limit q => .inr (.inr (.inl q))
  | .arrived t q => .inr (.inr (.inr (t, q)))
def Input.ofPort : Ports c → Input c
  | .inl (q, p) => .prompt q p
  | .inr (.inl q) => .length q
  | .inr (.inr (.inl q)) => .limit q
  | .inr (.inr (.inr (t, q))) => .arrived t q
instance : Numbering (Input c) where
  size := Numbering.size (Ports c)
  index i := Numbering.index i.port
  name i := .ofPort (Numbering.name i)
  name_index i := by rw [Numbering.name_index]; cases i <;> rfl
  index_name i := by
    have e (p : Ports c) : (Input.ofPort p).port = p := by rcases p with _ | _ | _ | _ <;> rfl
    rw [e, Numbering.index_name]

/-- `serve` with numbered inputs and explicit outputs, as Core executes and unrolls it. -/
def served (c : Config) : Program Op (Numbering.size (Input c)) := close (serve c)

/-! An exact stand-in for the model. An opaque value carries the tokens it was computed from,
    so a sample is a function of its request's prefix, as greedy decoding requires. -/
inductive Val where
  | flag (b : Bool)
  | data (n : Nat) (tok : Nat := 0) (prior : List Nat := [])
  deriving DecidableEq, Repr

instance : BooleanValue Val where
  flag := .flag
  read? | .flag b => some b | .data .. => none
  read_iff v b := by cases v <;> simp

/-- Arithmetic reads a flag as zero or one. A branch never reads a number. -/
def Val.n : Val → Nat | .flag b => b.toNat | .data n .. => n
def Val.tok : Val → Nat | .flag _ => 0 | .data _ t _ => t
def Val.prior : Val → List Nat | .flag _ => [] | .data _ _ p => p

variable (oracle : List Nat → Nat) (stop : Nat)
def Op.eval : {n : Nat} → Op n → (Fin n → Val) → Val
  | _, .flag b, _ => .flag b
  | _, .const k, _ => .data k
  | _, .and, x => .flag (x 0 == .flag true && x 1 == .flag true)
  | _, .add, x => .data ((x 0).n + (x 1).n)
  | _, .sub, x => .data ((x 0).n - (x 1).n)
  | _, .min, x => .data (Nat.min (x 0).n (x 1).n)
  | _, .lt, x => .flag ((x 0).n < (x 1).n)
  | _, .eq, x => .flag ((x 0).n = (x 1).n)
  | _, .ceilDiv k, x => .data (((x 0).n + k - 1) / k)
  | _, .bit j, x => .flag ((x 0).n.testBit j)
  | _, .eos, x => .flag ((x 0).n = stop)
  | _, .embed, x => .data 0 (x 0).n
  | _, .kv, x => .data 0 (x 0).tok
  | _, .attn0, x => .data 0 (x 0).tok
  | _, .attn, x => .data 0 (x 1).tok ((x 2).tok :: (x 0).prior)
  | _, .mlp, x => x 0
  | _, .sample, x => .data (oracle (x 0).prior)

/-- Evaluate a permitted gate once every operand is known. -/
def Op.known (allow : ∀ {n}, Op n → Bool) {n : Nat} (op : Op n) (x : Fin n → Option Val) : Option Val :=
  if h : allow op ∧ ∀ i, (x i).isSome then some (op.eval oracle stop fun i => (x i).get (h.2 i)) else none

/-- Constructors in the program tree, without sharing equal definitions. -/
def nodes {G : Type → Type → Type 1} {Tag I O : Type} : Dataflow.Program G Tag I O → Nat
  | .prim _ | .ret _ => 1
  | .let p _ q | .branch _ p q => nodes p + nodes q + 1
  | .scan _ p | .annotate _ p => nodes p + 1

end Verity.Serving
