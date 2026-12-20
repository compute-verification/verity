import Circuit
import Protocol

/- Finite, interactive prover programs. n is the number of gates already
   available. A branch chooses code using an existing bit. The program
   has no access to a future delivery, the verifier tape or the schedule. -/
set_option autoImplicit false
namespace Verity

namespace Program

/-- Inputs present before the first round. Registration is provenance,
    with agreement to be checked separately. -/
inductive Initial where
  | publicInput | registered | prior | privateInput | randomness
  deriving DecidableEq, Repr

/-- Additional bits enter one at a time. A normal message records its
    sender. A challenge is the public randomness action of Schedule. -/
inductive Source where
  | external | randomness | message (fromParty : Party) | challenge
  deriving DecidableEq

inductive Event where
  | deliver (source : Source) (bit : Bool)
  | transmit

end Program

inductive Program (Op : Nat → Type) : Nat → Type where
  | halt {n} : Program Op n
  | receive {n} (source : Program.Source) (next : Program Op (n+1)) : Program Op n
  | compute {n a} (op : Op a) (args : Fin a → Fin n) (next : Program Op (n+1)) : Program Op n
  | send {n} (i : Fin n) (next : Program Op n) : Program Op n
  | branch {n} (i : Fin n) (yes no : Program Op n) : Program Op n

namespace Program
variable {Op : Nat → Type} {n a : Nat}

/-- The actual program path. Each executed primitive adds one gate,
    including gates never used in a message. Keep repeated sends. -/
inductive History (Op : Nat → Type) : Nat → Type where
  | start {n : Nat} (inputs : Fin n → Initial × Bool) : History Op n
  | input {n : Nat} (h : History Op n) (source : Source) (bit : Bool) : History Op (n+1)
  | apply {n a : Nat} (h : History Op n) (op : Op a) (args : Fin a → Fin n) (bit : Bool) :
      History Op (n+1)
  | emit {n : Nat} (h : History Op n) (i : Fin n) : History Op n

/-- Extend a table by one entry. Test the index directly. At runtime
    Fin.lastCases uses reverse induction and visits every intermediate
    entry, which repeats lookups exponentially on nested tables. -/
def snoc {motive : Fin (n+1) → Type} (last : motive (Fin.last n))
    (old : ∀ i : Fin n, motive i.castSucc) (i : Fin (n+1)) : motive i :=
  if h : i.val < n then old ⟨i.val,h⟩
  else (show Fin.last n = i by apply Fin.ext; simp; omega) ▸ last

@[simp] theorem snoc_old {motive : Fin (n+1) → Type} {last old} (i : Fin n) :
    snoc (motive := motive) last old i.castSucc = old i := by
  simp [snoc]

@[simp] theorem snoc_last {motive : Fin (n+1) → Type} {last old} :
    snoc (motive := motive) last old (Fin.last n) = last := by
  simp [snoc]

namespace History

def value : {k : Nat} → History Op k → Bits k
  | _, .start x => fun i => (x i).2
  | _, .emit h _ => h.value
  | _, .input h _ b | _, .apply h _ _ b => snoc b h.value

def gate : {k : Nat} → History Op k → (i : Fin k) → Gate Op i.val
  | _, .start _ => fun _ => .input
  | _, .emit h _ => h.gate
  | _, .input h _ _ => snoc (motive := fun i => Gate Op i.val) .input h.gate
  | _, .apply h op args _ =>
    snoc (motive := fun i => Gate Op i.val) (.apply op args) h.gate

def outputs : {k : Nat} → History Op k → List (Fin k)
  | _, .start _ => []
  | _, .emit h i => h.outputs ++ [i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.outputs.map Fin.castSucc

def sent : {k : Nat} → History Op k → List Bool
  | _, .start _ => []
  | _, .emit h i => h.sent ++ [h.value i]
  | _, .input h _ _ | _, .apply h _ _ _ => h.sent

def circuit (h : History Op n) : CircuitDescription Op where
  size := n
  gate := h.gate
  outputCount := h.outputs.length
  output := h.outputs.get
  locate _ := none

def inputs (h : History Op n) : Bits n :=
  fun i => if h.circuit.computed i then false else h.value i

def Valid (eval : ∀ {k}, Op k → Bits k → Bool) (h : History Op n) :=
  ∀ i, h.circuit.correctAt eval h.value i

theorem sends (h : History Op n) : h.outputs.map h.value = h.sent := by
  induction h with
  | start => rfl
  | emit h i ih => simp [outputs,value,sent,ih]
  | input h _ _ ih | apply h _ _ _ ih =>
    rw [outputs,List.map_map,value,sent]
    simpa only [Function.comp_def,snoc_old] using ih

variable (eval : ∀ {k}, Op k → Bits k → Bool)

private theorem earlier {h : History Op n} {next : History Op (n+1)}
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

theorem take (h : History Op n) (ok : Valid eval h) (s : Source) (b : Bool) :
    Valid eval (h.input s b) := by
  intro i
  cases i using Fin.lastCases with
  | last => simp [CircuitDescription.correctAt,circuit,gate]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem calculate (h : History Op n) (ok : Valid eval h) (op : Op a) (args : Fin a → Fin n) :
    Valid eval (h.apply op args (eval op (h.value ∘ args))) := by
  intro i
  cases i using Fin.lastCases with
  | last =>
    simp only [CircuitDescription.correctAt,circuit,gate,snoc_last,value]
    apply congrArg (eval op)
    funext j
    change h.value (args j) = snoc (motive := fun _ => Bool) (eval op (h.value ∘ args)) h.value (args j).castSucc
    rw [snoc_old]
  | cast i => exact earlier eval ok (by simp [gate]) (by simp [value]) i

theorem evaluates (h : History Op n) (ok : Valid eval h) :
    h.circuit.evaluate eval h.inputs = h.value :=
  h.circuit.evaluate_eq eval h.inputs h.value ok fun i hi => by simp [inputs,hi]

/-- Ordered output bits of the unrolling reproduce the actual sends. -/
theorem execution (h : History Op n) (ok : Valid eval h) :
    List.ofFn (h.circuit.evaluate eval h.inputs ∘ h.circuit.output) = h.sent := by
  rw [evaluates eval h ok]
  change List.ofFn (h.value ∘ h.outputs.get) = h.sent
  rw [← List.map_ofFn]
  rw [show List.ofFn h.outputs.get = h.outputs from List.ofFn_getElem, sends]

end History
end Program
end Verity
